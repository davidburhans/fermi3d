"""Pure NumPy geometry for turning a metric depth map into a coloured point cloud.

Nothing in here touches torch or a GPU, so the whole module is unit-testable on CPU.

Depth Pro 2 returns *Z depth*: distance along the optical axis, in metres, not radial
distance from the camera. That distinction drives the pinhole inversion below, which is
therefore a division by fx rather than a normalisation of a direction vector.

Example:
    >>> points, colours = unproject_to_points(depth, rgb, focal_px=1000.0, mask=mask)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Uint8Array = npt.NDArray[np.uint8]
BoolArray = npt.NDArray[np.bool_]

#: Depth at or beyond this is treated as "infinitely far" and dropped. Depth Pro 2 emits
#: literal infinity for sky; anything past this is a numerical artifact, not a surface.
MAX_PLAUSIBLE_DEPTH_M = 1000.0


@dataclass(frozen=True)
class PinholeCamera:
    """Intrinsics for one image, in that image's pixel coordinates.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        focal_px: Focal length in pixels (fx == fy; consumer sensors are square-pixel).
    """

    width: int
    height: int
    focal_px: float

    @property
    def cx(self) -> float:
        """Principal point x, assumed centred."""
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        """Principal point y, assumed centred."""
        return (self.height - 1) / 2.0


def scale_focal(focal_px: float, source_width: int, target_width: int) -> float:
    """Rescale a focal length when an image is resized.

    Focal length is in pixels, so it scales with the image, not with the sensor.

    Example:
        >>> scale_focal(2000.0, 4032, 1536)
        761.9047619047619
    """
    if source_width <= 0 or target_width <= 0:
        raise ValueError(f"widths must be positive, got source={source_width} target={target_width}")
    return focal_px * target_width / source_width


def valid_surface_mask(depth: npt.NDArray[np.floating], foreground: BoolArray | None) -> BoolArray:
    """Select pixels that represent a real, finite, in-range surface.

    Drops background (per the segmentation mask), non-finite depth (sky is infinite in
    Depth Pro 2) and anything beyond MAX_PLAUSIBLE_DEPTH_M.

    Example:
        >>> valid_surface_mask(np.array([1.0, np.inf]), None).tolist()
        [True, False]
    """
    finite = np.isfinite(depth) & (depth > 0) & (depth <= MAX_PLAUSIBLE_DEPTH_M)
    return finite if foreground is None else (finite & foreground)


def unproject_to_points(
    depth: npt.NDArray[np.floating],
    rgb: Uint8Array,
    camera: PinholeCamera,
    foreground: BoolArray | None = None,
) -> tuple[FloatArray, Uint8Array]:
    """Invert the pinhole model to lift a depth map into 3D camera-space points.

    Args:
        depth: ``(H, W)`` Z depth in metres, along the optical axis.
        rgb: ``(H, W, 3)`` uint8 colours, sampled at the same resolution as ``depth``.
        camera: Intrinsics matching ``depth``'s resolution.
        foreground: Optional ``(H, W)`` boolean mask; False pixels are dropped.

    Returns:
        ``(points, colours)`` where ``points`` is ``(N, 3)`` float64 in metres under the
        OpenCV camera convention (+x right, +y down, +z forward) and ``colours`` is
        ``(N, 3)`` uint8.

    Raises:
        ValueError: If shapes disagree or the camera does not match the depth map.

    Example:
        >>> d = np.ones((2, 2)); c = PinholeCamera(2, 2, 1.0)
        >>> pts, _ = unproject_to_points(d, np.zeros((2, 2, 3), np.uint8), c)
        >>> pts.shape
        (4, 3)
    """
    if depth.ndim != 2:
        raise ValueError(f"depth must be (H, W), got shape {depth.shape}")
    if rgb.shape[:2] != depth.shape:
        raise ValueError(f"rgb {rgb.shape[:2]} does not match depth {depth.shape}")
    if (camera.width, camera.height) != (depth.shape[1], depth.shape[0]):
        raise ValueError(
            f"camera is {camera.width}x{camera.height} but depth is {depth.shape[1]}x{depth.shape[0]}"
        )

    keep = valid_surface_mask(depth, foreground)
    z = depth.astype(np.float64)[keep]
    rows, cols = np.nonzero(keep)

    x = (cols.astype(np.float64) - camera.cx) * z / camera.focal_px
    y = (rows.astype(np.float64) - camera.cy) * z / camera.focal_px
    points = np.stack([x, y, z], axis=1)
    colours = rgb[keep].astype(np.uint8, copy=False)
    return points, colours


def subsample_points(
    points: FloatArray, colours: Uint8Array, max_points: int, seed: int = 0
) -> tuple[FloatArray, Uint8Array]:
    """Randomly thin a point cloud down to ``max_points``.

    Deterministic for a given seed so reruns produce byte-identical PLY files.

    Example:
        >>> p = np.zeros((100, 3)); c = np.zeros((100, 3), np.uint8)
        >>> subsample_points(p, c, 10)[0].shape
        (10, 3)
    """
    if max_points <= 0:
        raise ValueError(f"max_points must be positive, got {max_points}")
    if len(points) <= max_points:
        return points, colours

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(points), size=max_points, replace=False)
    chosen.sort()
    return points[chosen], colours[chosen]


def normalise_depth_for_display(
    depth: npt.NDArray[np.floating],
    foreground: BoolArray | None = None,
    *,
    low_percentile: float = 0.5,
    percentile: float = 99.5,
) -> Uint8Array:
    """Map a depth map to an RGB "near = red, far = blue" image for eyeballing.

    Background and infinite pixels are painted black, so sky does not stretch the colour ramp
    and the subject reads clearly against the matte.

    Contrast is stretched between the low and high percentiles rather than from zero. A subject
    photographed at 1-2 m has a narrow depth span; normalising against 0 would squash the whole
    subject into near-black and make an otherwise correct map look broken.

    ``percentile`` is keyword-only on purpose: an earlier call site passed the foreground mask
    positionally into it, and ``np.percentile`` then returned an array instead of a scalar.

    Example:
        >>> normalise_depth_for_display(np.ones((2, 2))).shape
        (2, 2, 3)
    """
    finite = valid_surface_mask(depth, foreground)
    if not finite.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    values = depth[finite]
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, percentile))
    span = max(high - low, 1e-6)

    # Clamp then invert: near surfaces become bright/red, far surfaces dark/blue.
    # The (H, W, 1) * (3,) broadcast already yields three channels; no repeat needed.
    normalised = np.clip((depth - low) / span, 0.0, 1.0)
    ramp = (1.0 - normalised)[..., None] * np.array([255.0, 90.0, 40.0])
    out = ramp.astype(np.uint8)
    out[~finite] = 0
    return out


def depth_stats(depth: npt.NDArray[np.floating], foreground: BoolArray | None) -> dict[str, float]:
    """Summarise a depth map's usable range, for the run report.

    Example:
        >>> round(depth_stats(np.array([[2.0, 4.0]]), None)["min_m"], 2)
        2.0
    """
    keep = valid_surface_mask(depth, foreground)
    total = int(depth.size)
    if not keep.any():
        return {"min_m": 0.0, "max_m": 0.0, "median_m": 0.0, "valid_fraction": 0.0}

    values = depth[keep].astype(np.float64)
    # np.min/np.max, NOT values.min()/values.max(): numpy 2.5's stubs give
    # ndarray.min three overloads, none of which match a bare no-argument call,
    # so the method form fails type checking on a fresh clone while working
    # fine at runtime. The module function has no such overload trap.
    return {
        "min_m": float(np.min(values)),
        "max_m": float(np.max(values)),
        "median_m": float(np.median(values)),
        "valid_fraction": float(keep.sum()) / total,
    }
