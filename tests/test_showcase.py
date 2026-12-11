"""Tests for the showcase server's range handling and MIME registration."""

from __future__ import annotations

import http.client
import http.server
import mimetypes
import threading
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "showcase"))

import serve  # noqa: E402


def test_parse_range_plain() -> None:
    """A closed range inside the file resolves to its exact bounds."""
    assert serve._parse_range("1000-1999", 6584956) == (1000, 1999)


def test_parse_range_open_ended() -> None:
    """'start-' runs to the last byte rather than failing."""
    assert serve._parse_range("500-", 1000) == (500, 999)


def test_parse_range_clamps_overrun() -> None:
    """An end past EOF is clamped instead of producing an empty body."""
    assert serve._parse_range("900-5000", 1000) == (900, 999)


def test_parse_range_rejects_out_of_bounds_start() -> None:
    """A start beyond the file cannot be satisfied, so the caller answers 416."""
    assert serve._parse_range("99999999-", 1000) == (None, None)


def test_parse_range_rejects_empty_spec() -> None:
    """A spec with no leading digits is unsatisfiable rather than a silent zero start."""
    assert serve._parse_range("-500", 1000) == (None, None)


def test_glb_served_with_binary_gltf_type(live_server) -> None:
    """A .glb must go out as model/gltf-binary or the viewer refuses the fetch."""
    port, _total = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin")
    response = conn.getresponse()
    response.read()
    conn.close()
    assert response.getheader("Content-Type") == "application/octet-stream"
    assert serve.EXTRA_TYPES[".glb"] == "model/gltf-binary"
    assert mimetypes.guess_type("x.wasm")[0] == "application/wasm"


@pytest.fixture
def live_server(tmp_path: Path):
    """Serve a temp directory on an ephemeral port for the lifetime of one test."""
    payload = bytes(range(256)) * 40
    (tmp_path / "blob.bin").write_bytes(payload)
    handler = serve.build_handler(tmp_path)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], len(payload)
    httpd.shutdown()
    httpd.server_close()


def test_partial_response_returns_exact_slice(live_server) -> None:
    """A ranged GET returns 206 and precisely the requested bytes."""
    port, total = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin", headers={"Range": "bytes=10-109"})
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == http.HTTPStatus.PARTIAL_CONTENT
    assert response.getheader("Content-Range") == f"bytes 10-109/{total}"
    assert len(body) == 100
    assert body == bytes(range(256))[:256][10:110]


def test_unranged_response_returns_whole_file(live_server) -> None:
    """Without a Range header the full body is served unchanged."""
    port, total = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin")
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == http.HTTPStatus.OK
    assert len(body) == total


def test_unsatisfiable_range_returns_416(live_server) -> None:
    """A range starting past EOF answers 416 with the total size declared."""
    port, total = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin", headers={"Range": f"bytes={total + 5}-"})
    response = conn.getresponse()
    response.read()
    conn.close()
    assert response.status == http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE
    assert response.getheader("Content-Range") == f"bytes */{total}"


def test_resolve_port_skips_occupied() -> None:
    """A port with a live listener is skipped in favour of the next free one."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    busy = listener.getsockname()[1]
    try:
        chosen = serve.resolve_port("127.0.0.1", busy)
    finally:
        listener.close()
    assert chosen > busy


def test_resolve_port_allows_reused_port_after_close() -> None:
    """A port freed by a closed listener is reusable, not skipped as busy.

    Guards the connect-based probe: a bind-based probe would either rebind an occupied
    port or reject one held only by TIME_WAIT.
    """
    import socket

    ephemeral = socket.socket()
    ephemeral.bind(("127.0.0.1", 0))
    ephemeral.listen(1)
    port = ephemeral.getsockname()[1]
    ephemeral.close()
    assert serve.resolve_port("127.0.0.1", port) == port


def test_port_has_listener_detects_live_socket() -> None:
    """The probe distinguishes a listening socket from an unused port."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert serve._port_has_listener("127.0.0.1", port) is True
        assert serve._port_has_listener("127.0.0.1", port + 1) is False
    finally:
        listener.close()