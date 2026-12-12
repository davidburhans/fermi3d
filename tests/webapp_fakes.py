"""Shared named fakes for the webapp tests (project rule: named fake classes)."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from fermi3d.webapp.gpu import GpuVramProbe
from fermi3d.webapp.runner import RunResult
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
    """Inference runner that records calls and returns canned results."""

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.calls: list[tuple[str, dict]] = []

    def run_single(self, *, photo: Path, output: Path, low_vram: bool) -> RunResult:
        self.calls.append(("single", {"photo": photo, "output": output, "low_vram": low_vram}))
        if self.ok:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"glTF-fake")
        return RunResult(self.ok, output if self.ok else None, "fake log", 1.0, 0 if self.ok else 1)

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool) -> RunResult:
        self.calls.append(("fusion", {"views_dir": views_dir, "output": output, "low_vram": low_vram}))
        transforms = json.loads((views_dir / "transforms.json").read_text())
        assert len(transforms["frames"]) >= 2
        if self.ok:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"glTF-fake")
        return RunResult(self.ok, output if self.ok else None, "fake log", 1.0, 0 if self.ok else 1)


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
