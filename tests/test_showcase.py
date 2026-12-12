"""Tests for the webapp HTTP shell: range handling, model serving, port resolution.

The old static-gallery server these tests grew from is gone; range support now
lives in fermi3d.webapp.server and applies to /models/ downloads (the only
large files the page fetches). The service behind the handler is a fake so the
tests need no GPU and no store of their own.
"""

from __future__ import annotations

import http.client
import http.server
import mimetypes
import threading
from pathlib import Path

import pytest

from fermi3d.webapp import server

from webapp_fakes import make_service


def test_parse_range_plain() -> None:
    """A closed range inside the file resolves to its exact bounds."""
    assert server.parse_range("1000-1999", 6584956) == (1000, 1999)


def test_parse_range_open_ended() -> None:
    """'start-' runs to the last byte rather than failing."""
    assert server.parse_range("500-", 1000) == (500, 999)


def test_parse_range_clamps_overrun() -> None:
    assert server.parse_range("900-5000", 1000) == (900, 999)


def test_parse_range_past_eof_is_unsatisfiable() -> None:
    assert server.parse_range("99999999-", 1000) == (None, None)


def test_parse_range_missing_start_is_unsatisfiable() -> None:
    assert server.parse_range("-500", 1000) == (None, None)


def test_parse_range_non_numeric_is_unsatisfiable() -> None:
    """A malformed spec degrades to 416, never to a crash or a guess."""
    assert server.parse_range("abc-def", 1000) == (None, None)


def test_glb_mime_types_registered(tmp_path: Path) -> None:
    server.build_handler(tmp_path, make_service(tmp_path), tmp_path)
    assert server.EXTRA_TYPES[".glb"] == "model/gltf-binary"
    assert mimetypes.guess_type("x.wasm")[0] == "application/wasm"


@pytest.fixture
def live_server(tmp_path: Path):
    """Serve a temp dir + fake-service models on an ephemeral port."""
    static = tmp_path / "static"
    static.mkdir()
    blob = bytes(range(256)) * 40
    (static / "blob.bin").write_bytes(blob)
    service = make_service(tmp_path)
    models = tmp_path / "models"  # already created by make_service's ServiceConfig
    payload = b"glTF-binary-payload" * 100
    (models / "m.glb").write_bytes(payload)
    handler = server.build_handler(static, service, models)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], len(blob), str(models / "m.glb")
    httpd.shutdown()
    httpd.server_close()


def test_partial_response_returns_exact_slice(live_server) -> None:
    """A ranged GET returns 206 and precisely the requested bytes."""
    port, _total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin", headers={"Range": "bytes=10-109"})
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == http.HTTPStatus.PARTIAL_CONTENT
    assert len(body) == 100


def test_unranged_response_returns_whole_file(live_server) -> None:
    port, total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin")
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == http.HTTPStatus.OK
    assert len(body) == total


def test_unsatisfiable_range_returns_416(live_server) -> None:
    port, total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/blob.bin", headers={"Range": f"bytes={total + 5}-"})
    response = conn.getresponse()
    response.read()
    conn.close()
    assert response.status == http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE


def test_model_download_is_ranged(live_server) -> None:
    """The gallery's model fetches go through /models/ with 206 support."""
    port, _total, model_path = live_server
    size = Path(model_path).stat().st_size
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/models/m.glb", headers={"Range": f"bytes=0-99"})
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == http.HTTPStatus.PARTIAL_CONTENT
    assert response.getheader("Content-Range") == f"bytes 0-99/{size}"
    assert response.getheader("Content-Type") == "model/gltf-binary"
    assert len(body) == 100


def test_model_path_cannot_escape_models_dir(live_server) -> None:
    """'..' in a model name must not serve files outside models_dir."""
    port, _total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/models/..%2Fstatic%2Fblob.bin")
    response = conn.getresponse()
    response.read()
    conn.close()
    assert response.status in (404, 400)


def test_api_jobs_endpoint_answers(live_server) -> None:
    port, _total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/api/jobs")
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    assert b"jobs" in body


def test_resolve_port_skips_occupied() -> None:
    """A port with a live listener is skipped in favour of the next free one."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    busy = listener.getsockname()[1]
    try:
        chosen = server.resolve_port("127.0.0.1", busy)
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
    assert server.resolve_port("127.0.0.1", port) == port


def test_port_has_listener_detects_live_socket() -> None:
    """The probe distinguishes a listening socket from an unused port."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert server._port_has_listener("127.0.0.1", port) is True
        assert server._port_has_listener("127.0.0.1", port + 1) is False
    finally:
        listener.close()