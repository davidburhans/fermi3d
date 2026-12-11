"""Idol image-to-3D-Gaussian-splat adapter, run as a subprocess behind the SurfaceBuilder port.

Idol is invoked as ``python -m idol.sample`` rather than in-process on purpose: it applies
``torch.compile`` and owns its CUDA context, so a failure or OOM there should degrade one photo
rather than abort the whole batch.

NOTE ON ACCESS: idol needs two Hugging Face encoders that are gated —
``facebook/dinov3-vith16plus-pretrain-lvd1689m`` (manual) and ``black-forest-labs/FLUX.2-dev``
(auto). Until the account accepts both, idol exits with a 403 and this adapter reports it as a
skipped arm instead of a crash.

Example:
    >>> generator = IdolGenerator(weights_dir=Path("weights"))
    >>> model = generator.build(photo, foreground, depth, out_dir=Path("out"))
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..imaging import Photo, save_rgb
from ..ports import DepthEstimate, SurfaceModel

BoolArray = npt.NDArray[np.bool_]
#: Peak VRAM idol documents for 262,144 Gaussians at 50 steps.
IDOL_PEAK_VRAM_GB = 7.2


class IdolGenerator:
    """Runs the idol SDK over a photo and describes the resulting Gaussian splat.

    Attributes:
        weights_dir: Root holding the locally cached ``idol`` weights.
        device: Torch device passed to the idol CLI.
        num_gaussians: Splat budget, 32,768 to 1,048,576.
        steps: Sampling steps; fewer is faster and loses detail.
        seed: Fixed for reproducibility.
        timeout_s: Hard ceiling per photo, so a hung compile cannot stall the batch.
    """

    arm = "idol"

    def __init__(
        self,
        weights_dir: Path,
        device: str = "cuda",
        num_gaussians: int = 262_144,
        steps: int = 50,
        seed: int = 42,
        timeout_s: int = 900,
    ) -> None:
        self.weights_dir = weights_dir
        self.device = device
        self.num_gaussians = num_gaussians
        self.steps = steps
        self.seed = seed
        self.timeout_s = timeout_s

    def _command(self, image: Path, out_dir: Path) -> list[str]:
        """Build the idol CLI invocation for one photo."""
        return [
            sys.executable, "-m", "idol.sample",
            "--image", str(image),
            "--out", str(out_dir),
            # "real" leaves more headroom around a photographed subject than "synthetic".
            "--mode", "real",
            "--weights", str(self.weights_dir / "idol"),
            "--device", self.device,
            "--num_gaussians", str(self.num_gaussians),
            "--steps", str(self.steps),
            "--seed", str(self.seed),
        ]

    def build(
        self, photo: Photo, foreground: BoolArray, depth: DepthEstimate, out_dir: Path
    ) -> SurfaceModel:
        """Generate a Gaussian splat for ``photo``.

        Idol performs its own BiRefNet background removal and framing, so it is fed the
        original photograph rather than the BEN3 cut-out; see the class note for why.

        Example:
            >>> IdolGenerator(Path("weights")).build(photo, fg, est, Path("out")).arm
            'idol'
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("nvidia-smi") is None and self.device == "cuda":
            return self._skipped(out_dir, photo.name, "no NVIDIA driver visible; set device='cpu'")

        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            self._command(photo.source, out_dir),
            capture_output=True, text=True, timeout=self.timeout_s, check=False,
        )
        if result.returncode != 0:
            return self._skipped(out_dir, photo.name, _explain_failure(result))

        splat = out_dir / f"{photo.name}.ply"
        if not splat.exists():
            return self._skipped(out_dir, photo.name, "idol exited 0 but wrote no .ply")

        save_rgb(out_dir / f"{photo.name}_idol_input.png", photo.array)
        return SurfaceModel(
            arm=self.arm,
            mesh_path=splat,
            point_cloud_path=None,
            vertex_count=self.num_gaussians,
            metric=False,
            notes=(
                f"{self.num_gaussians:,} Gaussians, {self.steps} steps, seed {self.seed}",
                f"documented peak VRAM {IDOL_PEAK_VRAM_GB} GB",
                "spline scale is unnormalised; idol predicts its own camera",
                "infers occluded sides the camera never saw",
                "idol removed its own background with BiRefNet",
            ),
        )

    def _skipped(self, out_dir: Path, name: str, reason: str) -> SurfaceModel:
        """Record a skipped arm so the report explains the gap instead of hiding it."""
        (out_dir / f"{name}_idol_skipped.txt").write_text(reason + "\n", encoding="utf-8")
        return SurfaceModel(
            arm=self.arm, mesh_path=None, point_cloud_path=None,
            vertex_count=0, metric=False, notes=(reason,),
        )


def _explain_failure(result: subprocess.CompletedProcess[str]) -> str:
    """Turn idol's stderr into one line a human can act on."""
    combined = f"{result.stderr}\n{result.stdout}"
    if "403" in combined or "restricted" in combined or "gated" in combined.lower():
        return (
            "idol is blocked: accept the gated encoders it needs — "
            "facebook/dinov3-vith16plus-pretrain-lvd1689m and black-forest-labs/FLUX.2-dev"
        )
    if "out of memory" in combined.lower():
        return f"idol ran out of VRAM (needs ~{IDOL_PEAK_VRAM_GB} GB peak); free the GPU and retry"

    tail = [line for line in combined.strip().splitlines() if line.strip()][-3:]
    return "idol failed: " + (" | ".join(tail) or f"exit code {result.returncode}")


def describe_camera(camera_json: Path) -> dict[str, Any]:
    """Read idol's predicted-camera sidecar, for the report.

    Example:
        >>> describe_camera(Path("photo_camera.json")) if Path("photo_camera.json").exists() else {}
        {}
    """
    if not camera_json.exists():
        return {}
    try:
        return json.loads(camera_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}