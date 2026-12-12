"""Depth Anything 3 metric depth, behind the :class:`~fermi3d.ports.DepthEstimator` port.

This is the commercially usable depth stage: DA3METRIC-LARGE is Apache-2.0, where Depth Pro 2 is
Apple's research-only licence that explicitly excludes "product development or use in any
commercial product or service".

DA3 pins ``numpy<2`` while the main environment runs numpy 2.x, so estimation happens in a
subprocess (:mod:`fermi3d.adapters.da3_worker`) inside ``.venv-da3`` and comes back as an .npz.

Example:
    >>> estimator = DA3MetricEstimator(weights_dir=Path("weights"))
    >>> estimate = estimator.estimate(photo)
    >>> estimate.depth.shape == (photo.height, photo.width)
    True
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from ..imaging import Photo
from ..ports import DepthEstimate

FloatArray = npt.NDArray[np.floating]

#: Root of the ``fermi3d`` source tree (…/src), so the worker can be run by ``-m`` from an
#: interpreter that does not have the package installed.
SOURCE_ROOT = Path(__file__).resolve().parents[2]


def resize_depth(depth: FloatArray, height: int, width: int) -> FloatArray:
    """Resample a depth map to the target pixel grid, preserving metric units.

    Depth is a per-pixel distance, so bilinear interpolation is correct here — unlike an image,
    there are no edges to sharpen, and non-finite pixels must not bleed into finite ones.

    Example:
        >>> resize_depth(np.ones((10, 20), np.float32), 5, 5).shape
        (5, 5)
    """
    if depth.shape == (height, width):
        return depth

    # Replace non-finite values before interpolating, or NaN sky spreads across neighbours.
    finite = np.isfinite(depth) & (depth > 0)
    if not finite.any():
        raise ValueError("depth map has no finite values to interpolate")
    filled = np.where(finite, depth, float(np.median(depth[finite])))

    resized = np.asarray(
        Image.fromarray(filled.astype(np.float32), mode="F").resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    # Re-apply the mask at the target resolution so sky stays excluded.
    mask = np.asarray(
        Image.fromarray(finite.astype(np.uint8) * 255, mode="L").resize(
            (width, height), Image.Resampling.NEAREST
        )
    )
    return np.where(mask > 127, resized, np.inf).astype(np.float32)


#: Horizontal field of view assumed when neither EXIF nor the model supplies a focal length.
#: 60° is a typical phone/compact main camera; it is a guess, and is labelled as one downstream.
ASSUMED_FOV_DEG = 60.0


def assume_focal_px(width: int, fov_deg: float = ASSUMED_FOV_DEG) -> float:
    """Derive a focal length in pixels from an assumed horizontal field of view.

    A zero focal length would make every unprojected coordinate infinite, so something must be
    supplied whenever the photo has no EXIF focal length.

    Example:
        >>> round(assume_focal_px(640), 1)
        554.3
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    if not 1.0 < fov_deg < 179.0:
        raise ValueError(f"fov_deg must be between 1 and 179 degrees, got {fov_deg}")
    return (width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)


def resize_mask(mask: npt.NDArray[np.bool_], height: int, width: int) -> npt.NDArray[np.bool_]:
    """Resample a boolean mask to the target grid with nearest-neighbour interpolation.

    DA3 returns ``sky`` at its own processed resolution (504-class) while ``depth`` may come back
    at the input resolution, so the two disagree unless the mask is resized too. Nearest, never
    bilinear: averaging a boolean mask invents boundary pixels that were never sky.

    Example:
        >>> resize_mask(np.ones((10, 20), bool), 5, 5).shape
        (5, 5)
    """
    if mask.shape == (height, width):
        return mask
    resized = np.asarray(
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
            (width, height), Image.Resampling.NEAREST
        )
    )
    return resized > 127


class DA3MetricEstimator:
    """Adapts Depth Anything 3's metric variant to the depth port.

    Attributes:
        weights_dir: Root holding ``DA3METRIC-LARGE``.
        python: Interpreter for the DA3 virtualenv.
        device: Torch device for the worker.
        process_res: Resolution DA3 internally processes at.
        timeout_s: Per-photo ceiling, so a hung load cannot stall the batch.
    """

    def __init__(
        self,
        weights_dir: Path,
        python: Path | None = None,
        device: str = "cuda",
        process_res: int = 504,
        timeout_s: int = 900,
    ) -> None:
        self.weights_dir = weights_dir
        self.python = python or Path(sys.executable)
        self.device = device
        self.process_res = process_res
        self.timeout_s = timeout_s

    @property
    def weights(self) -> Path:
        """Path to the DA3METRIC-LARGE checkpoint directory."""
        return self.weights_dir / "DA3METRIC-LARGE"

    def _command(self, photo: Photo, out: Path) -> list[str]:
        """Build the worker invocation for one photo."""
        command = [
            str(self.python), "-m", "fermi3d.adapters.da3_worker",
            "--image", str(photo.source),
            "--out", str(out),
            "--weights", str(self.weights),
            "--device", self.device,
            "--process-res", str(self.process_res),
        ]
        if photo.focal_px is not None:
            command += ["--focal-px", str(photo.focal_px)]
        return command

    def estimate(self, photo: Photo) -> DepthEstimate:
        """Estimate metric depth for ``photo``.

        Example:
            >>> DA3MetricEstimator(Path("weights")).estimate(photo).depth.ndim
            2
        """
        if not self.weights.is_dir():
            raise FileNotFoundError(
                f"DA3 weights missing at {self.weights}; run "
                f"`hf download depth-anything/DA3METRIC-LARGE --local-dir {self.weights}`"
            )

        out = photo.source.parent / f".{photo.name}_da3.npz"
        # The DA3 virtualenv has no fermi3d installed, so hand it the source tree explicitly.
        env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
        result = subprocess.run(  # fixed argv, no shell
            self._command(photo, out),
            capture_output=True, text=True, timeout=self.timeout_s, check=False, env=env,
        )
        if result.returncode != 0 or not out.exists():
            raise RuntimeError(_explain_failure(result, photo.name))

        with np.load(out) as data:
            depth = resize_depth(data["depth"], photo.height, photo.width)
            # NpzFile.get() returns None for an absent key, which is exactly the
            # "DA3 did not emit this array" case both fields model.
            conf = data.get("conf")
            sky = data.get("sky")

        # Resolution order: what EXIF gave us, then whatever DA3 echoed back, then an assumption.
        # DA3METRIC-LARGE returns intrinsics=None in practice, so without this chain the focal
        # length lands on 0 and every unprojected coordinate becomes infinite.
        if photo.focal_px:
            focal_px, focal_source = float(photo.focal_px), "EXIF"
        elif "fx" in data and float(data["fx"]) > 0:
            focal_px, focal_source = float(data["fx"]), "returned by DA3"
        else:
            focal_px = assume_focal_px(photo.width)
            focal_source = f"assumed {ASSUMED_FOV_DEG:.0f}° horizontal FOV (no EXIF, DA3 returned none)"

        return DepthEstimate(
            depth=depth.astype(np.float32),
            focal_px=focal_px,
            focal_source=focal_source,
            confidence=None if conf is None else resize_depth(
                np.asarray(conf, np.float32), photo.height, photo.width
            ),
            sky=None if sky is None else resize_mask(
                np.asarray(sky).astype(bool), photo.height, photo.width
            ),
        )


def _explain_failure(result: subprocess.CompletedProcess[str], name: str) -> str:
    """Turn the worker's stderr into one actionable line."""
    combined = f"{result.stderr}\n{result.stdout}"
    if "out of memory" in combined.lower():
        return f"DA3 ran out of VRAM on {name}; lower --process-res or free the GPU"
    if "median depth" in combined or "outside 0.05-500" in combined:
        return (f"DA3 returned implausible depth for {name}; this adapter requires "
                "depth-anything/DA3METRIC-LARGE, not a relative-depth model")
    tail = [line for line in combined.strip().splitlines() if line.strip()][-3:]
    return f"DA3 failed on {name}: " + (" | ".join(tail) or f"exit code {result.returncode}")
