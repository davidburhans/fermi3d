"""Ports: the interfaces the domain depends on, and nothing else.

Following the hexagonal layout, ``pipeline`` talks only to these protocols. Concrete models
(BEN3, Depth Pro 2, idol) live in ``adapters`` and are injected, so a stage can be swapped or
faked in tests without touching orchestration.

Example:
    >>> def run(segmenter: ForegroundSegmenter, estimator: DepthEstimator) -> None: ...
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from .imaging import Photo

Uint8Array = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.floating]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Segmentation:
    """Foreground isolation result for one photo.

    Attributes:
        rgba: ``(H, W, 4)`` uint8, original colours with the background made transparent.
        mask: ``(H, W)`` uint8 in {0, 255}, the raw alpha matte.
        foreground: ``(H, W)`` bool, the binarised matte at 50% alpha.
    """

    rgba: Uint8Array
    mask: Uint8Array
    foreground: BoolArray


@dataclass(frozen=True)
class DepthEstimate:
    """Metric depth for one photo.

    Attributes:
        depth: ``(H, W)`` float32 Z depth in metres along the optical axis. Infinite where the
            scene is infinitely far (sky).
        focal_px: Focal length actually used, in pixels — either from EXIF or estimated.
        focal_source: Where that focal length came from, for the report.
        confidence: Optional ``(H, W)`` per-pixel confidence. Only Depth Anything 3 provides it;
            Depth Pro 2 leaves this None.
        sky: Optional ``(H, W)`` boolean sky mask, also Depth Anything 3 only.
    """

    depth: FloatArray
    focal_px: float
    focal_source: str
    confidence: FloatArray | None = None
    sky: BoolArray | None = None


@dataclass(frozen=True)
class SurfaceModel:
    """A reconstructed 3D model written to disk.

    Attributes:
        arm: Which method produced it ("unproject" or "idol").
        mesh_path: The primary .ply/.glb artefact, if any.
        point_cloud_path: Coloured point cloud, if any.
        vertex_count: Number of points or vertices in the primary artefact.
        metric: Whether the result is in real-world metres.
        notes: Caveats surfaced in the comparison report.
    """

    arm: str
    mesh_path: Path | None
    point_cloud_path: Path | None
    vertex_count: int
    metric: bool
    notes: tuple[str, ...] = ()


@runtime_checkable
class ForegroundSegmenter(Protocol):
    """Removes the background from a photo."""

    def segment(self, photo: Photo) -> Segmentation:
        """Return the foreground cut-out for ``photo``.

        Example:
            >>> segmenter.segment(photo).foreground.sum() > 0
            True
        """
        ...


@runtime_checkable
class DepthEstimator(Protocol):
    """Estimates metric depth from a single photo."""

    def estimate(self, photo: Photo) -> DepthEstimate:
        """Return metric depth for ``photo``.

        Example:
            >>> np.isfinite(estimator.estimate(photo).depth).any()
            True
        """
        ...


@runtime_checkable
class SurfaceBuilder(Protocol):
    """Turns a photo plus its depth/foreground into a 3D model on disk."""

    arm: str

    def build(
        self, photo: Photo, foreground: BoolArray, depth: DepthEstimate, out_dir: Path
    ) -> SurfaceModel:
        """Write the 3D artefacts for ``photo`` into ``out_dir`` and describe them."""
        ...
