"""Synthesize the posed multi-view dataset that ``inference_mv.py`` requires.

The multi-view path needs a ``transforms.json`` describing each view's camera
(4x4 camera-to-world, Z-up world, camera looks -Z with +Y up; frame 0 must be the
canonical front view at (0, -d, 0)). Users upload photos, not poses, so we place
the views on a circle: frame 0 at azimuth 0 (front), each subsequent view evenly
spaced around the object, all at a fixed distance. The photos are expected to be
shots *around* the subject; the UI says so.

Distances follow the upstream example (assets/mv_images/example/transforms.json):
d = 3.1192 for a unit-scale object, FOV 0.349 rad (~20 deg). Frame 0's matrix is
copied verbatim from that example so the main view degenerates exactly to the
single-view path, which upstream guarantees via calc_mat_0 == F.

Example:
    >>> frames = orbit_frames(["a.png", "b.png", "c.png"])
    >>> len(frames), frames[1]["name"]
    (3, 'azim120')
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

#: From the upstream example dataset; keeps scale consistent with single-view runs.
CAMERA_DISTANCE = 3.1192049980163574
CAMERA_ANGLE_X = 0.3490658503988659  # ~20 degrees horizontal

#: Camera-to-world for the canonical front view (azimuth 0), verbatim from
#: assets/mv_images/example/transforms.json. Camera at (0, -d, 0), looking +Y
#: toward the origin, Z-up world.
_FRONT_MATRIX: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, -CAMERA_DISTANCE],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def _rotation_about_z(azimuth_deg: float) -> list[list[float]]:
    """3x3 rotation about the world Z axis, as the top-left of a 4x4."""
    angle = math.radians(azimuth_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    return [
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ]


def _camera_to_world(azimuth_deg: float) -> list[list[float]]:
    """Full 4x4 camera-to-world for a view at ``azimuth_deg`` around the object.

    The orbit is built by rotating the front view's full matrix about Z, which
    keeps the camera looking at the origin and the up-axis canonical at every
    azimuth (including 0, where it must equal _FRONT_MATRIX exactly).
    """
    rotation = _rotation_about_z(azimuth_deg)
    matrix = [[0.0] * 4 for _ in range(4)]
    # Rotate the front view's 3x3 block AND its translation column the same way:
    # the translation is a point, so it transforms as a vector here (the orbit is
    # about the world origin, which is the object centre).
    for row in range(3):
        for col in range(4):
            matrix[row][col] = sum(
                rotation[row][k] * _FRONT_MATRIX[k][col] for k in range(3)
            )
    matrix[3] = [0.0, 0.0, 0.0, 1.0]
    return matrix


def orbit_frames(photo_names: list[str]) -> list[dict[str, Any]]:
    """Build transforms.json frames for N photos evenly spaced on an orbit.

    Frame 0 is the canonical front view (required by inference_mv.py); the rest
    follow at 360/N degrees. With one photo the result is exactly the example's
    front view, so fusion of a single photo is well-defined (and equals the
    single-view path).
    """
    if not photo_names:
        raise ValueError(f"photo_names must not be empty; expected >=1 view, got {photo_names!r}")
    count = len(photo_names)
    step = 360.0 / count
    frames: list[dict[str, Any]] = []
    for index, name in enumerate(photo_names):
        azimuth = index * step
        frames.append(
            {
                "file_path": name,
                "name": f"azim{azimuth:03.0f}",
                "transform_matrix": _camera_to_world(azimuth),
            }
        )
    return frames


def write_transforms(views_dir: Path, photo_names: list[str]) -> Path:
    """Write transforms.json into ``views_dir`` and return its path."""
    views_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "camera_angle_x": CAMERA_ANGLE_X,
        "mesh_scale": 1.0,
        "frames": orbit_frames(photo_names),
    }
    path = views_dir / "transforms.json"
    path.write_text(json.dumps(payload, indent=2))
    return path
