"""HTTP shell: static gallery + job API + model downloads over one server.

Three responsibilities in one handler, because they share the same durability
and range-request machinery:

- ``/api/*``   -> :func:`fermi3d.webapp.http_api.dispatch` (pure, tested)
- ``/models/*`` -> finished GLBs from the data directory, with byte-range
  support so model-viewer can stream instead of downloading whole files
- everything else -> static files from the showcase directory

Range parsing lives here (moved from the old showcase/serve.py) so there is
exactly one implementation; serve.py is a thin entry point over :func:`main`.

Example:
    >>> from fermi3d.webapp.server import main; raise SystemExit(main())  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import os
import shutil
import socket
from pathlib import Path
from urllib.parse import unquote

from .http_api import dispatch
from .service import ConversionService, ServiceConfig
from .store import JobStore

EXTRA_TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".wasm": "application/wasm",
    ".webmanifest": "application/manifest+json",
}

#: Request-body cap for uploads. The service enforces the real per-file limit;
#: this stops a malicious or broken client from buffering unbounded bytes.
MAX_REQUEST_BYTES = 48 * 1024 * 1024


def parse_range(spec: str, total: int) -> tuple[int | None, int | None]:
    """Resolve a 'start-end' range spec against a file size.

    Supports 'start-end' and open-ended 'start-'. Returns (None, None) when the
    range cannot be satisfied, so the caller answers 416 rather than guessing.
    """
    head, _, tail = spec.partition("-")
    if head == "":
        return None, None
    try:
        start = int(head)
    except ValueError:
        return None, None
    end = int(tail) if tail else total - 1
    if start >= total or start < 0:
        return None, None
    return start, min(end, total - 1)


class _RangedFile:
    """Minimal file-like object exposing one byte range, for copyfile to drain."""

    def __init__(self, path: str, start: int, length: int) -> None:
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


class _WebappHandler(http.server.SimpleHTTPRequestHandler):
    """Static files + /api dispatch + ranged /models files."""

    service: ConversionService  # injected via build_handler's closure class
    models_dir: Path
    doctor_results: list = []   # boot-time doctor verdicts, served at /api/health

    def do_GET(self) -> None:  # noqa: N802 — stdlib naming
        path = unquote(self.path.split("?", 1)[0])
        if path.startswith("/api/"):
            self._send_api("GET", path)
            return
        if path.startswith("/models/"):
            self._send_model(path[len("/models/"):])
            return
        # Static files keep byte-range support too: the old gallery server had it,
        # and model-viewer issues ranged requests for large assets it streams.
        self._send_static_ranged()

    def _send_static_ranged(self) -> None:
        """Serve a static file, honouring a single Range header when present."""
        fs_path = self.translate_path(self.path)
        if not os.path.isfile(fs_path):
            super().do_GET()  # 404 / directory listing via the stdlib path
            return
        total = os.path.getsize(fs_path)
        spec = self.headers.get("Range")
        if spec is None or not spec.startswith("bytes="):
            super().do_GET()
            return
        start, end = parse_range(spec[len("bytes="):], total)
        ctype = self.guess_type(fs_path)
        if start is None:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with _RangedFile(fs_path, start, end - start + 1) as ranged:
            shutil.copyfileobj(ranged, self.wfile)

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?", 1)[0])
        if not path.startswith("/api/"):
            self.send_error(404, "not found")
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_REQUEST_BYTES:
            self._json(413, {"error": f"body exceeds {MAX_REQUEST_BYTES} bytes"})
            return
        body = self.rfile.read(length) if length else b""
        headers = {k: v for k, v in self.headers.items()}
        self._send_api("POST", path, body, headers)

    def _send_api(self, method: str, path: str, body: bytes = b"",
                  headers: dict[str, str] | None = None) -> None:
        result = dispatch(method, path, self.service, body, headers,
                          context={"doctor": self.doctor_results})
        payload = json.dumps(result.body).encode("utf-8")
        self.send_response(result.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for key, value in result.headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _send_model(self, name: str) -> None:
        """Serve one file from models_dir, honouring a single byte range."""
        # Resolve inside models_dir only: a name with .. must not escape.
        target = (self.models_dir / name).resolve()
        if not str(target).startswith(str(self.models_dir.resolve())) or not target.is_file():
            self.send_error(404, "no such model")
            return
        total = target.stat().st_size
        spec = self.headers.get("Range")
        path_str = str(target)
        if spec is None or not spec.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Type", self.guess_type(path_str))
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            with open(path_str, "rb") as handle:
                shutil.copyfileobj(handle, self.wfile)
            return
        start, end = parse_range(spec[len("bytes="):], total)
        if start is None:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path_str))
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        with _RangedFile(path_str, start, end - start + 1) as ranged:
            shutil.copyfileobj(ranged, self.wfile)

    def end_headers(self) -> None:
        if self.path.endswith((".glb", ".wasm", ".jpg", ".png", ".js")):
            self.send_header("Cache-Control", "public, max-age=3600")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)


def build_handler(static_dir: Path, service: ConversionService,
                  models_dir: Path, doctor_results: list | None = None) -> type[http.server.BaseHTTPRequestHandler]:
    """Return a handler class bound to the static dir, service and models dir."""
    for extension, mime in EXTRA_TYPES.items():
        mimetypes.add_type(mime, extension)

    class Bound(_WebappHandler):
        pass

    Bound.service = service  # type: ignore[attr-defined]
    Bound.models_dir = models_dir  # type: ignore[attr-defined]
    Bound.doctor_results = doctor_results or []  # type: ignore[attr-defined]
    return functools.partial(Bound, directory=str(static_dir))  # type: ignore[return-value]


def resolve_port(host: str, preferred: int) -> int:
    """Return the preferred port, or the next free one above it if taken."""
    for candidate in range(preferred, preferred + 20):
        if not _port_has_listener(host, candidate):
            return candidate
    raise SystemExit(f"no free port in {preferred}..{preferred + 19}")


def _port_has_listener(host: str, port: int, timeout: float = 0.25) -> bool:
    """Report whether something is actively listening on host:port.

    Probing by connect rather than bind matters twice over: a bind probe with
    SO_REUSEADDR happily rebinds an occupied port, and a lingering TIME_WAIT
    socket blocks a port that is genuinely free. Connecting sees real listeners.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        try:
            probe.connect((probe_host, port))
        except OSError:
            return False
        return True


def make_service(repo_root: Path, data_dir: Path | None = None) -> ConversionService:
    """Wire the real service: nvidia-smi probe, Pixal3D runner, durable store."""
    from .gpu import NvidiaSmiProbe
    from .runner import Pixal3DRunner

    root = data_dir or repo_root / "data"
    config = ServiceConfig(
        data_dir=root,
        models_dir=root / "models",
        repo_root=repo_root,
    )
    store = JobStore(config.data_dir)
    service = ConversionService(config, store, NvidiaSmiProbe(), Pixal3DRunner(repo_root))
    healed = service.heal_interrupted()
    if healed:
        print(f"healed {healed} job(s) left RUNNING by a previous server", flush=True)
    service.start_worker()
    return service


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--static-dir", type=Path,
                        default=Path(__file__).resolve().parents[3] / "showcase")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    service = make_service(repo_root, args.data_dir)

    # Environment preflight: log every verdict at boot so a broken machine is
    # obvious before anyone clicks Convert, and serve them at /api/health.
    from .doctor import run_doctor

    doctor_results = run_doctor(repo_root)
    for check in doctor_results:
        marker = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[check.level]
        print(f"  [{marker}] {check.name}: {check.message}", flush=True)
        if check.fix:
            print(f"         fix: {check.fix}", flush=True)

    models_dir = (args.data_dir or repo_root / "data") / "models"
    port = resolve_port(args.host, args.port)
    handler = build_handler(args.static_dir.resolve(), service, models_dir, doctor_results)
    httpd = http.server.ThreadingHTTPServer((args.host, port), handler)
    print(f"fermi3d webapp serving {args.static_dir}", flush=True)
    print(f"  http://0.0.0.0:{port}/  (bound to {args.host})", flush=True)
    print("  Ctrl-C to stop", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        service.stop_worker()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())