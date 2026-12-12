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
    assert server.parse_range("99999999-", 1000) is None


def test_parse_range_missing_start_is_unsatisfiable() -> None:
    assert server.parse_range("-500", 1000) is None


def test_parse_range_non_numeric_is_unsatisfiable() -> None:
    """A malformed spec degrades to 416, never to a crash or a guess."""
    assert server.parse_range("abc-def", 1000) is None


def test_parse_range_multi_range_is_unsatisfiable() -> None:
    """'bytes=0-1,4-5' is a legal multi-range; this server implements single.

    It must be refused, not parsed: the tail was converted outside the try, so
    the ValueError escaped the handler and the client saw the socket close with
    no status line at all.
    """
    assert server.parse_range("0-1,4-5", 1000) is None


def test_parse_range_unparseable_tail_is_unsatisfiable() -> None:
    """A good head with a bad tail is caught by the same guard as the head."""
    assert server.parse_range("10-abc", 1000) is None


def test_glb_mime_types_registered(tmp_path: Path) -> None:
    server.build_handler(tmp_path, make_service(tmp_path), tmp_path)
    assert server.EXTRA_TYPES[".glb"] == "model/gltf-binary"
    assert mimetypes.guess_type("x.wasm")[0] == "application/wasm"


def _start(handler: object) -> tuple[int, http.server.ThreadingHTTPServer]:
    """Bind an ephemeral-port server for ``handler`` and start serving it."""
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)  # type: ignore[arg-type]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd.server_address[1], httpd


def _fetch(port: int, path: str,
           headers: dict[str, str] | None = None) -> tuple[int, list[tuple[str, str]], bytes]:
    """One GET. Returns status, the RAW header list (duplicates preserved), body."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path, headers=headers or {})
    response = conn.getresponse()
    body = response.read()
    status, raw_headers = response.status, list(response.getheaders())
    conn.close()
    return status, raw_headers, body


def _cache_control(headers: list[tuple[str, str]]) -> list[str]:
    return [value for key, value in headers if key.lower() == "cache-control"]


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
    port, httpd = _start(server.build_handler(static, service, models))
    yield port, len(blob), str(models / "m.glb")
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def live_with_sibling(tmp_path: Path):
    """Serve tmp_path plus a sibling dir whose name shares models_dir's prefix.

    Containment must reject this. A string-prefix check accepts it, because
    "…/models_secret" literally begins with the string "…/models".
    """
    static = tmp_path / "static"
    static.mkdir()
    (static / "blob.bin").write_bytes(bytes(range(256)) * 40)
    service = make_service(tmp_path)
    models = tmp_path / "models"
    (models / "m.glb").write_bytes(b"glTF-binary-payload" * 100)
    sibling = tmp_path / "models_secret"
    sibling.mkdir()
    secret = sibling / "credentials.txt"
    # Deliberately not shaped like a real credential: this exists only to prove
    # the containment guard works, and the fixture must never read as a leak.
    secret.write_text("CANARY-CONTENT-THIS-IS-A-FAKE-FILE-FOR-THE-PATH-GUARD-TEST")
    port, httpd = _start(server.build_handler(static, service, models))
    yield port, str(secret)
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
    conn.request("GET", "/models/m.glb", headers={"Range": "bytes=0-99"})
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
    status, _headers, body = _fetch(port, "/models/..%2Fstatic%2Fblob.bin")
    assert status in (404, 400)
    assert b"\x00\x01\x02" not in body


def test_model_path_cannot_escape_to_a_shared_prefix_sibling(live_with_sibling) -> None:
    """A sibling whose name merely STARTS WITH models_dir's name must be refused.

    Regression for the string-prefix containment check: it compared
    str(resolved).startswith(str(models_dir)), which "…/models_secret" satisfies,
    so /models/../models_secret/credentials.txt returned 200 with the file's
    contents. The sibling-prefix case is what the plain '..' test above misses.
    """
    port, secret_path = live_with_sibling
    status, _headers, body = _fetch(port, "/models/../models_secret/credentials.txt")
    assert status == 404
    assert b"CANARY-CONTENT" not in body
    # The file really is there and readable, so a 404 means the GUARD stopped it,
    # not that the fixture was never written.
    assert "CANARY-CONTENT" in Path(secret_path).read_text()


def test_multi_range_answers_416_instead_of_dropping_the_connection(live_server) -> None:
    """A multi-range spec must produce a status line, not a dead socket.

    The unguarded int(tail) raised inside the handler thread; the client got
    RemoteDisconnected with no response at all.
    """
    port, _total, _ = live_server
    status, _headers, _body = _fetch(port, "/blob.bin", {"Range": "bytes=0-1,4-5"})
    assert status == http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE


def test_model_response_carries_exactly_one_cache_control(live_server) -> None:
    """One Cache-Control per response, not two.

    end_headers() re-added the static-asset header on top of the one _send_model
    had already set, putting a duplicated 'public, max-age=3600' on the wire.
    """
    port, _total, _ = live_server
    status, headers, _body = _fetch(port, "/models/m.glb")
    assert status == 200
    assert _cache_control(headers) == ["public, max-age=3600"]


def test_api_error_does_not_inherit_the_static_cache_header(live_server) -> None:
    """An /api/ path must never receive the cacheable static header.

    '/api/nope.glb' 404s, and the old extension test on self.path matched the
    .glb suffix, emitting 'public, max-age=3600' beside the API's 'no-store'.
    """
    port, _total, _ = live_server
    status, headers, _body = _fetch(port, "/api/nope.glb")
    assert status == 404
    assert _cache_control(headers) == ["no-store"]


def test_static_assets_still_get_the_cache_header(live_server) -> None:
    """The dedupe must not strip caching from the assets that were meant to have it."""
    port, _total, _ = live_server
    status, headers, _body = _fetch(port, "/blob.bin")
    assert status == 200
    assert _cache_control(headers) == []  # .bin is not a cacheable suffix


def test_oversize_post_body_is_413_not_a_dead_connection(live_server) -> None:
    """A body over MAX_REQUEST_BYTES must answer 413.

    The guard called ``self._json(...)``, a method that did not exist anywhere in
    the package, so the handler thread raised AttributeError and the client saw
    the socket close with no status line at all. Found by mypy (attr-defined);
    nothing exercised the path before.
    """
    port, _total, _ = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    # Announce the oversize length without sending a body: the guard rejects on
    # Content-Length before reading, so the server answers immediately.
    conn.putrequest("POST", "/api/jobs")
    conn.putheader("Content-Length", str(server.MAX_REQUEST_BYTES + 1))
    conn.endheaders()
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert response.status == 413
    assert b"body exceeds" in body


def test_directory_listing_is_refused(tmp_path: Path) -> None:
    """A directory with no index.html answers 404, never a listing.

    The stdlib fallback lists the tree, so a --static-dir pointing at the data
    directory would have exposed the journal and every uploaded photo.
    """
    static = tmp_path / "static"
    private = static / "private"
    private.mkdir(parents=True)
    (private / "journal.jsonl").write_text("secret event")
    port, httpd = _start(server.build_handler(static, make_service(tmp_path), tmp_path / "models"))
    try:
        status, _headers, body = _fetch(port, "/private/")
        assert status == 404
        assert b"Directory listing" not in body
        assert b"secret event" not in body
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_is_still_served(tmp_path: Path) -> None:
    """Refusing listings must not break the page: index.html still resolves.

    send_head() rewrites a directory to its index.html before ever reaching
    list_directory, so this is the guard that the listing fix stayed surgical.
    """
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<h1>fermi3d</h1>")
    port, httpd = _start(server.build_handler(static, make_service(tmp_path), tmp_path / "models"))
    try:
        status, _headers, body = _fetch(port, "/")
        assert status == 200
        assert b"fermi3d" in body
    finally:
        httpd.shutdown()
        httpd.server_close()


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
