"""Command-line entry point for the photo-to-3D pipeline.

Wires adapters to the pipeline, runs it, and writes a comparison report. Nothing here knows how
a model works; it only assembles and reports.

Example:
    python -m fermi3d.cli --source in --out out --backend both
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline import Pipeline, default_builders
from .ports import DepthEstimator
from .report import write_report

DEFAULT_SOURCE = Path("in")
DEFAULT_OUTPUT = Path("out")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI, mirroring every field of :class:`PipelineConfig`."""
    parser = argparse.ArgumentParser(prog="fermi3d", description="Turn photos into 3D models.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="folder of input photos")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="where artefacts are written")
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="root of downloaded weights")
    parser.add_argument("--max-side", type=int, default=1536, help="longest edge for depth inference")
    parser.add_argument("--preset", default="depthpro2-b",
                        choices=["da3", "depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"],
                        help="depth model; 'da3' is Apache-2.0 (commercial), the rest are Apple "
                             "research-only")
    parser.add_argument("--max-points", type=int, default=1_500_000, help="point cloud vertex budget")
    parser.add_argument("--backend", default="both", choices=["unproject", "idol", "both"],
                        help="which reconstruction arm(s) to run")
    parser.add_argument("--device", default="cuda", help="torch device for the in-process models")
    parser.add_argument("--da3-python", type=Path, default=Path(".venv-da3/bin/python"),
                        help="interpreter for the DA3 virtualenv (DA3 pins numpy<2)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducible subsampling")
    parser.add_argument("--no-report", action="store_true", help="skip writing report.md")
    return parser


def assemble(config: PipelineConfig, device: str) -> Pipeline:
    """Build the adapters named by ``config`` and return a ready-to-run pipeline."""
    from .adapters.ben3_segmenter import Ben3Segmenter

    segmenter = Ben3Segmenter(config.ben3_weights, device=device, use_fp16=device == "cuda")
    estimator = build_estimator(config, device)
    return Pipeline(config, segmenter, estimator, default_builders(config))


def build_estimator(config: PipelineConfig, device: str) -> DepthEstimator:
    """Pick the depth adapter the config asks for.

    ``da3`` is the commercial-safe default; the Depth Pro 2 presets remain available for
    non-commercial runs because Apple's licence excludes commercial product use.
    """
    if config.depth_model == "da3":
        from .adapters.da3_estimator import DA3MetricEstimator

        return DA3MetricEstimator(
            weights_dir=config.weights_dir, python=config.da3_python, device=device
        )

    from .adapters.depthpro2_estimator import DepthPro2Estimator

    return DepthPro2Estimator(config.weights_dir, preset=config.depth_preset, device=device)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and report. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    config = PipelineConfig(
        source_dir=args.source,
        output_dir=args.out,
        max_side=args.max_side,
        depth_preset=args.preset if args.preset != "da3" else "depthpro2-b",
        depth_model=args.preset,
        da3_python=args.da3_python,
        max_points=args.max_points,
        surface_backend=args.backend,
        seed=args.seed,
        weights_dir=args.weights,
    )

    try:
        results = assemble(config, args.device).run()
    except Exception as exc:  # noqa: BLE001 — a CLI reports any stage failure as a clean exit, not a traceback
        print(f"[fermi3d] fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    succeeded = sum(1 for result in results if result.error is None)
    if not args.no_report:
        path = write_report(results, config.output_dir / "report.md")
        print(f"[fermi3d] report: {path}")

    print(f"[fermi3d] {succeeded}/{len(results)} photos processed")
    return 0 if succeeded == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
