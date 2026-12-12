"""Typed configuration for the Fermi photo-to-3D pipeline.

Every knob the CLI exposes lands here, so adapters never read ``argv`` themselves and
every run is fully described by one value object (and therefore reproducible).

Example:
    >>> cfg = PipelineConfig()
    >>> cfg.depth_preset, cfg.max_side
    ('depthpro2-b', 1536)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SegmenterName = Literal["ben3"]
DepthPreset = Literal["depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"]
DepthModel = Literal["da3", "depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"]
SurfaceBackend = Literal["unproject", "idol", "both"]


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable settings for one pipeline run.

    Attributes:
        source_dir: Directory of input photographs.
        output_dir: Where per-photo artefacts and the report are written.
        max_side: Longest edge, in pixels, that depth inference runs at. Depth Pro 2 works
            at native resolution, which is affordable but slow; capping keeps a 4032px phone
            photo inside a sane VRAM and time budget.
        depth_preset: Depth Pro 2 model size. B is the memory-safe default on a shared GPU.
        depth_model: Which depth stage to run. "da3" is Apache-2.0 and safe for commercial use;
            a "depthpro2-*" value selects a Depth Pro 2 preset, which is research-only.
        da3_python: Interpreter for the DA3 virtualenv, which pins numpy<2.
        max_points: Upper bound on point-cloud vertices before PLY writing.
        surface_backend: Which reconstruction arm(s) to run for the comparison.
        seed: Fixed RNG seed so subsampling and splat generation are reproducible.
        weights_dir: Root holding pre-downloaded model weights.
    """

    source_dir: Path
    output_dir: Path
    max_side: int = 1536
    depth_preset: DepthPreset = "depthpro2-b"
    depth_model: DepthModel = "da3"
    da3_python: Path = Path(".venv-da3/bin/python")
    max_points: int = 1_500_000
    surface_backend: SurfaceBackend = "both"
    seed: int = 0
    weights_dir: Path = Path("weights")

    def __post_init__(self) -> None:
        if self.max_side < 256:
            raise ValueError(f"max_side must be >= 256 to keep depth edges usable, got {self.max_side}")
        if self.max_points < 1000:
            raise ValueError(f"max_points must be >= 1000, got {self.max_points}")
        if self.surface_backend not in ("unproject", "idol", "both"):
            raise ValueError(
                f"surface_backend must be one of unproject/idol/both, got {self.surface_backend!r}"
            )

    @property
    def ben3_weights(self) -> Path:
        """Path to the BEN3 safetensors checkpoint."""
        return self.weights_dir / "BEN3" / "ben3.safetensors"

    @property
    def depth_weights(self) -> Path:
        """Path to the Depth Pro 2 checkpoint directory for the configured preset."""
        size = self.depth_preset.removeprefix("depthpro2-").upper().replace("H", "H")
        return self.weights_dir / f"DepthPro2-{size}"

    @property
    def focal_weights(self) -> Path:
        """Path to the shared focal-length estimator checkpoint file."""
        return self.weights_dir / "DepthPro2-focal" / "model.safetensors"

    @property
    def da3_weights(self) -> Path:
        """Path to the DA3METRIC-LARGE checkpoint directory."""
        return self.weights_dir / "DA3METRIC-LARGE"

    @property
    def idol_weights(self) -> Path:
        """Path to the locally cached idol weights directory."""
        return self.weights_dir / "idol"
