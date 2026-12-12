"""Orchestration: run segmentation, depth and surface construction over a folder of photos.

The pipeline owns no model code. It is handed adapters through its constructor and writes one
directory of artefacts per photo plus a machine-readable manifest, so a run can be re-reported
without re-running inference.

Example:
    >>> Pipeline(config, segmenter, estimator, [builder]).run()
    [PhotoResult(name='PXL_20211019_220025404', ...), ...]
"""

from __future__ import annotations

import dataclasses
import json
import time
import traceback
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adapters.unproject_builder import UnprojectSurfaceBuilder
from .config import PipelineConfig
from .geometry import depth_stats
from .imaging import collect_photos, load_photo, save_rgba
from .ports import DepthEstimate, DepthEstimator, ForegroundSegmenter, SurfaceBuilder, SurfaceModel


@dataclass(frozen=True)
class PhotoResult:
    """Everything one photo produced, good or bad.

    Attributes:
        name: Photo stem.
        seconds: Wall-clock seconds spent on this photo.
        depth: The depth estimate, or None if that stage failed.
        depth_summary: Depth range/median/valid-fraction, computed while the foreground mask
            is still in hand. Carried on the result so reporting never needs the mask again.
        surfaces: One entry per reconstruction arm that ran.
        error: Set when the photo could not be processed at all.
    """

    name: str
    seconds: float
    depth: DepthEstimate | None
    surfaces: tuple[SurfaceModel, ...]
    depth_summary: dict[str, float] = field(default_factory=dict)
    error: str | None = None


class Pipeline:
    """Drives the three stages across every photo, isolating failures per photo.

    Attributes:
        config: Run settings.
        segmenter: Background-removal adapter.
        estimator: Depth adapter.
        builders: Surface-construction adapters, one per arm to compare.
    """

    def __init__(
        self,
        config: PipelineConfig,
        segmenter: ForegroundSegmenter,
        estimator: DepthEstimator,
        builders: Iterable[SurfaceBuilder],
    ) -> None:
        self.config = config
        self.segmenter = segmenter
        self.estimator = estimator
        self.builders = list(builders)
        self.results: list[PhotoResult] = []

    def run(self) -> list[PhotoResult]:
        """Process every photo in ``config.source_dir`` and write artefacts.

        A failure in one photo is recorded and skipped; it never aborts the batch.
        """
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        photos = collect_photos(self.config.source_dir)
        if not photos:
            raise ValueError(f"no images found in {self.config.source_dir}")

        for source in photos:
            result = self._run_one(source)
            self.results.append(result)
            self._write_manifest()

        self._write_manifest()
        return self.results

    def _run_one(self, source: Path) -> PhotoResult:
        """Run all stages for a single photo, converting exceptions into a result."""
        started = time.monotonic()
        try:
            photo = load_photo(source, max_side=self.config.max_side)
            print(
                f"[fermi3d] {photo.name}: {photo.width}x{photo.height} "
                f"focal={f'{photo.focal_px:.0f}px' if photo.focal_px else 'none (will estimate)'}",
                flush=True,
            )

            segmentation = self.segmenter.segment(photo)
            rgba_dir = self.config.output_dir / photo.name
            save_rgba(rgba_dir / f"{photo.name}_foreground.png", segmentation.rgba)

            depth = self.estimator.estimate(photo)
            print(
                f"[fermi3d]   depth ok: focal {depth.focal_px:.0f}px ({depth.focal_source})",
                flush=True,
            )
            summary = depth_stats(depth.depth, segmentation.foreground)
            surfaces = tuple(
                builder.build(photo, segmentation.foreground, depth, rgba_dir)
                for builder in self.builders
            )
            return PhotoResult(photo.name, time.monotonic() - started, depth, surfaces, summary)
        except Exception as exc:  # noqa: BLE001 — one bad photo must not kill the whole batch
            traceback.print_exc()
            return PhotoResult(
                source.stem,
                time.monotonic() - started,
                None,
                (),
                error=f"{type(exc).__name__}: {exc}",
            )

    def _write_manifest(self) -> None:
        """Persist results as JSON after every photo, so an interrupted run still reports."""
        payload = {
            "config": {k: str(v) for k, v in dataclasses.asdict(self.config).items()},
            "photos": [_serialise(result) for result in self.results],
        }
        path = self.config.output_dir / "manifest.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _serialise(result: PhotoResult) -> dict[str, Any]:
    """Flatten a :class:`PhotoResult` into JSON-safe primitives."""
    depth = None
    if result.depth is not None:
        depth = {"focal_px": result.depth.focal_px, "focal_source": result.depth.focal_source}

    return {
        "name": result.name,
        "seconds": round(result.seconds, 2),
        "error": result.error,
        "depth": depth,
        "depth_summary": result.depth_summary,
        "surfaces": [
            {
                "arm": surface.arm,
                "mesh_path": str(surface.mesh_path) if surface.mesh_path else None,
                "point_cloud_path": str(surface.point_cloud_path) if surface.point_cloud_path else None,
                "vertex_count": surface.vertex_count,
                "metric": surface.metric,
                "notes": list(surface.notes),
            }
            for surface in result.surfaces
        ],
    }


def default_builders(config: PipelineConfig) -> list[SurfaceBuilder]:
    """Assemble the reconstruction arms the config asks for.

    Example:
        >>> [b.arm for b in default_builders(PipelineConfig(Path('.'), Path('out')))]
        ['unproject']
    """
    builders: list[SurfaceBuilder] = []
    if config.surface_backend in ("unproject", "both"):
        builders.append(UnprojectSurfaceBuilder(max_points=config.max_points, seed=config.seed))
    if config.surface_backend in ("idol", "both"):
        from .adapters.idol_generator import IdolGenerator

        builders.append(IdolGenerator(weights_dir=config.weights_dir, seed=config.seed))
    return builders
