"""Image loading, resizing and EXIF focal-length extraction.

Kept separate from the adapters so the same uprighting and EXIF logic serves every stage,
and so a wrong orientation can never silently differ between segmentation and depth.

Example:
    >>> photo = load_photo(Path("in/dog.jpg"), max_side=1536)
    >>> photo.array.shape[0] <= 1536
    True
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

Uint8Array = npt.NDArray[np.uint8]

#: 35mm film diagonal in millimetres, computed rather than written as 43.267 so the conversion
#: matches Depth Pro 2's ``fpx_from_f35`` bit for bit. A rounded constant drifted the focal
#: length by ~9e-6 relative, which is enough to fail an equivalence test against upstream.
_FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)


@dataclass(frozen=True)
class Photo:
    """An uprighted, optionally downscaled photograph plus its focal length in pixels.

    Attributes:
        name: Stem of the source filename, used to name every derived artefact.
        source: Path the photo was read from.
        array: ``(H, W, 3)`` uint8 RGB.
        focal_px: Focal length in pixels of ``array``, or None when EXIF did not carry one.
    """

    name: str
    source: Path
    array: Uint8Array
    focal_px: float | None

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.array.shape[1])


def focal_px_from_35mm(width: int, height: int, focal_35mm: float) -> float:
    """Convert a 35mm-equivalent focal length to pixels for an image of this size.

    Mirrors Depth Pro 2's own conversion so our intrinsics match its training assumption.

    Example:
        >>> round(focal_px_from_35mm(4032, 3024, 26.0), 1)
        1738.6
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if focal_35mm <= 0:
        raise ValueError(f"35mm-equivalent focal length must be positive, got {focal_35mm}")

    sensor_width_mm = _FULL_FRAME_DIAGONAL_MM * width / float(np.hypot(width, height))
    return focal_35mm * width / sensor_width_mm


def read_exif_focal_35mm(image: Image.Image) -> float | None:
    """Pull the 35mm-equivalent focal length out of EXIF, if present."""
    try:
        exif = image.getexif()
        value = exif.get_ifd(0x8769).get(0xA405)  # Exif IFD -> FocalLengthIn35mmFilm
    except Exception:  # noqa: BLE001 — absent or malformed EXIF is the common case, not an error
        return None
    return float(value) if isinstance(value, (int, float)) and value > 0 else None


def downscale(array: Uint8Array, max_side: int) -> tuple[Uint8Array, float]:
    """Resize so the longest edge is at most ``max_side``, returning the width scale factor.

    Example:
        >>> out, scale = downscale(np.zeros((3024, 4032, 3), np.uint8), 1536)
        >>> out.shape, round(scale, 4)
        ((1152, 1536, 3), 0.381)
    """
    height, width = array.shape[:2]
    if max(width, height) <= max_side:
        return array, 1.0

    factor = max_side / float(max(width, height))
    resized = Image.fromarray(array).resize(
        (max(1, round(width * factor)), max(1, round(height * factor))), Image.Resampling.LANCZOS
    )
    return np.asarray(resized), resized.width / float(width)


def load_photo(source: Path, max_side: int = 0) -> Photo:
    """Load a photograph upright per EXIF, optionally capped to ``max_side``.

    Args:
        source: Path to a JPEG/PNG/HEIC file.
        max_side: Longest edge to resize to, or 0 to keep native resolution.

    Returns:
        A :class:`Photo` whose ``focal_px`` already accounts for any resizing.

    Raises:
        FileNotFoundError: If ``source`` does not exist.

    Example:
        >>> load_photo(Path("a.jpg"), max_side=1024).width <= 1024
        True
    """
    if not source.exists():
        raise FileNotFoundError(f"no such photo: {source}")

    with Image.open(source) as opened:
        ImageOps.exif_transpose(opened, in_place=True)
        focal_35mm = read_exif_focal_35mm(opened)
        array = np.asarray(opened.convert("RGB"))

    if max_side > 0:
        # The scale factor is deliberately discarded — see the note below: the
        # resize is already accounted for by passing the resized dimensions.
        array, _ = downscale(array, max_side)

    # focal_px_from_35mm scales with the image diagonal in *pixels*, so passing the resized
    # dimensions already yields focal length in resized pixels. Do NOT multiply by the
    # downscale factor again -- that double-counts the resize and shrinks the point cloud.
    focal_px = (
        focal_px_from_35mm(array.shape[1], array.shape[0], focal_35mm) if focal_35mm else None
    )
    return Photo(name=source.stem, source=source, array=array, focal_px=focal_px)


def collect_photos(source_dir: Path) -> list[Path]:
    """List the images in ``source_dir`` in a stable, reproducible order."""
    if not source_dir.is_dir():
        raise NotADirectoryError(f"source_dir is not a directory: {source_dir}")

    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
    return sorted(p for p in source_dir.iterdir() if p.suffix.lower() in suffixes)


def save_rgb(path: Path, array: Uint8Array) -> None:
    """Write an RGB array to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)


def save_rgba(path: Path, array: npt.NDArray[np.uint8]) -> None:
    """Write an RGBA array to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGBA").save(path)
