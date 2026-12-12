#!/usr/bin/env python
"""Depth Anything 3 worker: runs inside ``.venv-da3`` and writes depth artefacts to an .npz.

This exists as a separate program, not a function, because DA3 pins ``numpy<2`` while the main
fermi3d environment runs numpy 2.x under torch 2.11. The two cannot share an interpreter, so the
parent process shells out and reads back a plain .npz — no shared memory, no version conflict.

Invoked by :mod:`fermi3d.adapters.da3_estimator`; not intended to be run by hand.

Example:
    .venv-da3/bin/python -m fermi3d.adapters.da3_worker \\
        --image photo.jpg --out depth.npz --weights weights/DA3METRIC-LARGE
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def build_intrinsics(width: int, height: int, focal_px: float | None) -> object | None:
    """Assemble DA3's ``(1, 3, 3)`` intrinsics from a focal length, if we know one.

    Passing known intrinsics keeps DA3 from re-estimating a focal length we already have from
    EXIF. Note this does NOT rescale the metric model's output: DA3METRIC-LARGE was measured to
    return identical depth for focal lengths from 175 to 1000 px, so it estimates its own scale.
    Kept because it is harmless and because other DA3 variants may honour it.

    Example:
        >>> build_intrinsics(64, 48, 100.0).shape  # doctest: +SKIP
        (1, 3, 3)
    """
    import numpy as np

    if focal_px is None:
        return None
    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = float(focal_px)
    intrinsics[1, 1] = float(focal_px)
    intrinsics[0, 2] = (width - 1) / 2.0
    intrinsics[1, 2] = (height - 1) / 2.0
    return intrinsics[None, ...]


def run(image: Path, out: Path, weights: Path, device: str, process_res: int,
        focal_px: float | None) -> None:
    """Estimate metric depth for one image and persist it."""
    import numpy as np
    from depth_anything_3.api import DepthAnything3
    from PIL import Image, ImageOps

    with Image.open(image) as opened:
        ImageOps.exif_transpose(opened, in_place=True)
        pil = opened.convert("RGB")

    model = DepthAnything3.from_pretrained(str(weights))
    model = model.to(device=device).eval()

    prediction = model.inference(
        [np.asarray(pil)],
        intrinsics=build_intrinsics(pil.width, pil.height, focal_px),
        process_res=process_res,
    )

    depth = np.asarray(prediction.depth[0], dtype=np.float32)
    # Do NOT branch on Prediction.is_metric: the dataclass annotates it as int but the runtime
    # value is an empty dict, so a truthiness check fails even for the metric model. Validate the
    # output instead — a relative-depth model returns scale-free values that fail this.
    finite = np.isfinite(depth) & (depth > 0)
    if not finite.any():
        raise RuntimeError(f"{weights.name} produced no finite depth for {image.name}")

    median = float(np.median(depth[finite]))
    if not (0.05 <= median <= 500.0):
        raise RuntimeError(
            f"{weights.name} returned a median depth of {median:.3f} m for {image.name}, which is "
            "outside 0.05-500 m; this adapter expects a metric model, not a relative one."
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    # Any, not object: savez_compressed(**payload) needs values mypy can see are
    # array-like, and the members are numpy scalars/arrays of differing types.
    payload: dict[str, Any] = {"depth": depth}
    for name in ("conf", "sky"):
        value = getattr(prediction, name, None)
        if value is not None:
            payload[name] = np.asarray(value[0])

    intrinsics = getattr(prediction, "intrinsics", None)
    if intrinsics is not None:
        matrix = np.asarray(intrinsics[0])
        payload["fx"] = np.float32(matrix[0, 0])
        payload["fy"] = np.float32(matrix[1, 1])

    np.savez_compressed(out, **payload)


def main() -> int:
    """Parse arguments and run one estimation."""
    parser = argparse.ArgumentParser(description="DA3 metric depth worker")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--process-res", type=int, default=504,
                        help="DA3 processes at this resolution; higher costs VRAM and time")
    parser.add_argument("--focal-px", type=float, default=None,
                        help="Known focal length in pixels; omitted lets DA3 estimate it")
    args = parser.parse_args()

    if not args.weights.is_dir():
        raise SystemExit(f"DA3 weights not found at {args.weights}")

    run(args.image, args.out, args.weights, args.device, args.process_res, args.focal_px)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
