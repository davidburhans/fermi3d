#!/usr/bin/env python3
"""Serve the Fermi showcase over HTTP.

Registers MIME types the stdlib does not know (glb, wasm) and adds single-range
responses, because SimpleHTTPRequestHandler ignores the Range header and would make
the viewer download every byte of a model even when it only needs part of it.

Usage:
    showcase/serve.py [--host 0.0.0.0] [--port 8899]
"""

from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
import os
import socket
from pathlib import Path
from urllib.parse import unquote

SHOWCASE_DIR = Path(__file__).resolve().parent

EXTRA_TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".wasm": "application/wasm",
    ".webmanifest": "application/manifest+json",
}


def build_handler(directory: Path) -> type[http.server.SimpleHTTPRequestHandler]:
    """Return a request handler bound to directory, with glb/wasm MIME types added."""
    for extension, mime in EXTRA_TYPES.items():
        mimetypes.add_type(mime, extension)

    class ShowcaseHandler(http.server.SimpleHTTPRequestHandler):
        def send_head(self) -> object:
            """Answer a single-byte-range request with 206 instead of the whole file.

            Example: Range: bytes=1000-1999 on a 6.5 MB glb returns 206 with
            Content-Range: bytes 1000-1999/<total> and exactly 1000 bytes.
            """
            path = self.translate_path(self.path)
            if not os.path.isfile(path):
                return super().send_head()
            total = os.path.getsize(path)
            spec = self.headers.get("Range")
            if spec is None or not spec.startswith("bytes="):
                return super().send_head()
            start, end = _parse_range(spec[len("bytes="):], total)
            if start is None:
                self.send_response(http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            self.send_response(http.HTTPStatus.PARTIAL_CONTENT)
            ctype = self.guess_type(path)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            return _RangedFile(self, path, start, end - start + 1)

        def end_headers(self) -> None:
            # Models are re-fetched on every reopen; caching them keeps re-open instant.
            if self.path.endswith((".glb", ".wasm", ".jpg", ".js")):
                self.send_header("Cache-Control", "public, max-age=3600")
            super().end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return functools.partial(ShowcaseHandler, directory=str(directory))


class _RangedFile:
    """Minimal file-like object exposing one byte range, for copyfile to drain."""

    def __init__(self, handler: http.server.SimpleHTTPRequestHandler,
                 path: str, start: int, length: int) -> None:
        self._handler = handler
        self._file = open(path, "rb")
        self._file.seek(start)
        self._remaining = length

    def read(self, size: int = -1) -> bytes:
        take = min(size if size and size > 0 else self._remaining, self._remaining)
        chunk = self._file.read(take)
        self._remaining -= len(chunk)
        return chunk

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "_RangedFile":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _parse_range(spec: str, total: int) -> tuple[int | None, int | None]:
    """Resolve a 'start-end' range spec against a file size.

    Supports both 'start-end' and open-ended 'start-'. Returns (None, None) when the
    range cannot be satisfied, so the caller can answer 416 rather than guessing.
    """
    head, _, tail = spec.partition("-")
    if head == "":
        return None, None
    start = int(head)
    end = int(tail) if tail else total - 1
    if start >= total or start < 0:
        return None, None
    return start, min(end, total - 1)


def resolve_port(host: str, preferred: int) -> int:
    """Return the preferred port, or the next free one above it if it is taken."""
    for candidate in range(preferred, preferred + 20):
        if not _port_has_listener(host, candidate):
            return candidate
    raise SystemExit(f"no free port in {preferred}..{preferred + 19}")


def _port_has_listener(host: str, port: int, timeout: float = 0.25) -> bool:
    """Report whether something is actively listening on host:port.

    Probing by connect rather than bind matters twice over: a bind probe with
    SO_REUSEADDR happily rebinds an occupied port, and without it a lingering TIME_WAIT
    socket blocks a port that is genuinely free. Connecting sees only real listeners.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        try:
            probe.connect((probe_host, port))
        except OSError:
            return False
        return True


def main() -> int:
    """Parse arguments and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    port = resolve_port(args.host, args.port)
    handler = build_handler(SHOWCASE_DIR)
    httpd = http.server.ThreadingHTTPServer((args.host, port), handler)
    print(f"Fermi showcase serving {SHOWCASE_DIR}", flush=True)
    print(f"  http://0.0.0.0:{port}/  (bound to {args.host})", flush=True)
    print("  Ctrl-C to stop", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())