"""Shared named fakes for the webapp tests (project rule: named fake classes)."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from fermi3d.webapp.gpu import GpuVramProbe
from fermi3d.webapp.runner import RunResult, is_oom
from fermi3d.webapp.service import ConversionService, ServiceConfig
from fermi3d.webapp.store import JobStore


class FakeProbe:
    """GPU probe with a settable free-VRAM reading."""

    def __init__(self, free_mib: int = 30_000) -> None:
        self.free = free_mib

    def free_mib(self) -> int:
        return self.free


class ExplodingProbe:
    """Probe that always fails, standing in for a missing/broken nvidia-smi."""

    def free_mib(self) -> int:
        raise RuntimeError("nvidia-smi not found")


class FakeRunner:
    """Inference runner that records calls and returns canned results.

    ``log`` sets the captured output, so a test can hand the worker a realistic
    CUDA traceback and exercise the OOM retry without a GPU.
    """

    def __init__(self, ok: bool = True, log: str = "fake log", fail_times: int = 0) -> None:
        self.ok = ok
        self.log = log
        #: How many leading calls fail. Lets a test exercise "OOM once, then
        #: succeed at the smaller cascade" without racing the worker thread.
        self.fail_times = fail_times
        self.attempts = 0
        self.calls: list[tuple[str, dict]] = []
        #: Every resolution the service asked for, in order — this is how the
        #: retry tests assert "exactly one retry at 1024".
        self.resolutions: list[int | None] = []

    def _record(self, kind: str, target: Path, kwargs: dict) -> None:
        self.calls.append((kind, {"target": target, **kwargs}))
        self.resolutions.append(kwargs.get("resolution"))

    def run_single(self, *, photo: Path, output: Path, low_vram: bool,
                   resolution: int | None = None) -> RunResult:
        self._record("single", photo, {"output": output, "low_vram": low_vram,
                                       "resolution": resolution})
        return self._finish(output)

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool,
                   resolution: int | None = None) -> RunResult:
        self._record("fusion", views_dir, {"output": output, "low_vram": low_vram,
                                           "resolution": resolution})
        transforms = json.loads((views_dir / "transforms.json").read_text())
        assert len(transforms["frames"]) >= 2
        return self._finish(output)

    def _finish(self, output: Path) -> RunResult:
        self.attempts += 1
        failed = not self.ok or self.attempts <= self.fail_times
        if not failed:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"glTF-fake")
            return RunResult(True, output, self.log, 1.0, 0)
        # Use the REAL detector rather than a canned flag, so the retry tests
        # exercise the same is_oom() the production path uses.
        return RunResult(False, None, self.log, 1.0, 1, oom=is_oom(self.log))


def _cuda_oom_log() -> str:
    """A realistic CUDA OOM: banners first, a long traceback, exception LAST.

    The shape matters. Python prints the exception after every frame, so the
    informative line is the final one — and with enough frames it lands inside the
    40-line tail while the stage banners fall out of it. That is exactly the
    2026-12-11 failure: 41 stored lines, 40 of them traceback, none saying which
    stage died.
    """
    frames = "\n".join(
        f'  File "vendor/Pixal3D/pixal3d/models/sc_vaes/sparse_unet_vae.py", line {n}, in forward\n'
        f"    h = block(h)"
        for n in range(1, 30)
    )
    return "\n".join([
        "[Pipeline] Loading from /weights/Pixal3D...",
        "[ImageCond] Building DinoV3ProjFeatureExtractor models...",
        "[Inference] Processing image: /data/uploads/abc.png",
        "[Inference] Running 3D generation pipeline...",
        "Traceback (most recent call last):",
        frames,
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.70 GiB. "
        "GPU 0 has a total capacity of 31.41 GiB of which 3.75 GiB is free.",
    ])


CUDA_OOM_LOG = _cuda_oom_log()


def tiny_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 90, 60)).save(buf, "PNG")
    return buf.getvalue()


class BrokenEnvironment:
    """Readiness port standing in for a checkout missing part of its stack.

    Mirrors doctor.blocking_gaps: returns the names of the pieces that are not
    installed. Callables (not a list) because that is the port's shape.
    """

    def __init__(self, gaps: list[str]) -> None:
        self.gaps = gaps

    def __call__(self) -> list[str]:
        return list(self.gaps)


def make_service(tmp_path: Path, probe: GpuVramProbe | None = None,
                 runner: FakeRunner | None = None,
                 readiness: Callable[[], list[str]] | None = None) -> ConversionService:
    config = ServiceConfig(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        repo_root=tmp_path,
    )
    store = JobStore(config.data_dir)
    return ConversionService(
        config, store, probe or FakeProbe(), runner or FakeRunner(),
        readiness=readiness,
    )
