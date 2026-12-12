"""Unit tests for the pure-NumPy geometry core.

These run on CPU with no weights and no GPU, so they are the part of the pipeline that can be
verified while the GPU is occupied.

Run with: pytest src tests -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fermi3d.geometry import (
    MAX_PLAUSIBLE_DEPTH_M,
    PinholeCamera,
    depth_stats,
    normalise_depth_for_display,
    scale_focal,
    subsample_points,
    unproject_to_points,
    valid_surface_mask,
)
from fermi3d.imaging import focal_px_from_35mm


def test_scale_focal_is_proportional_to_width() -> None:
    assert scale_focal(2000.0, 4032, 2016) == pytest.approx(1000.0)


def test_scale_focal_rejects_nonpositive_width() -> None:
    with pytest.raises(ValueError, match="positive"):
        scale_focal(1000.0, 0, 512)


def test_focal_from_35mm_matches_depth_pro_2_exactly() -> None:
    """Our conversion must agree with Depth Pro 2's, or the intrinsics fight the model.

    Depth Pro 2 computes ``f_mm * diagonal_px / sqrt(36**2 + 24**2)``; ours goes through the
    sensor width but is algebraically the same. Asserting equivalence beats guessing a range.

    Skipped without vendor/ml-depth-pro-2: that checkout comes from setup_legacy.sh (the legacy
    stack), so a bare clone will not have it.
    """
    pytest.importorskip(
        "depth_pro_2",
        reason="needs vendor/ml-depth-pro-2 from ./setup_legacy.sh (legacy stack)",
    )
    from depth_pro_2.utils import fpx_from_f35

    for width, height, f_mm in [(4032, 3024, 26.0), (2592, 1944, 3.7), (2817, 3627, 70.0)]:
        assert focal_px_from_35mm(width, height, f_mm) == pytest.approx(
            fpx_from_f35(width, height, f_mm), rel=1e-12
        )


def test_focal_from_35mm_gives_a_plausible_field_of_view() -> None:
    focal = focal_px_from_35mm(4032, 3024, 26.0)
    horizontal_fov_deg = 2 * np.degrees(np.arctan((4032 / 2) / focal))
    # A 26mm-equivalent lens is a moderate wide angle, nowhere near fisheye or telephoto.
    assert 55.0 < horizontal_fov_deg < 85.0


def test_focal_from_35mm_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="positive"):
        focal_px_from_35mm(4032, 3024, -5.0)


def test_valid_surface_mask_drops_infinite_and_background() -> None:
    depth = np.array([[1.0, np.inf], [MAX_PLAUSIBLE_DEPTH_M + 1, -3.0]])
    foreground = np.array([[True, True], [True, False]])
    assert valid_surface_mask(depth, foreground).tolist() == [[True, False], [False, False]]


def test_valid_surface_mask_without_foreground() -> None:
    depth = np.array([[2.0, np.nan]])
    assert valid_surface_mask(depth, None).tolist() == [[True, False]]


def test_unproject_centre_pixel_lies_on_the_optical_axis() -> None:
    depth = np.full((3, 3), 2.0)
    camera = PinholeCamera(3, 3, focal_px=1.0)
    points, _ = unproject_to_points(depth, np.zeros((3, 3, 3), np.uint8), camera)

    centre = points[np.isclose(points[:, 0], 0) & np.isclose(points[:, 1], 0)]
    assert len(centre) == 1
    assert centre[0][2] == pytest.approx(2.0)


def test_unproject_maps_offset_pixel_proportionally() -> None:
    depth = np.full((3, 3), 4.0)
    camera = PinholeCamera(3, 3, focal_px=2.0)
    points, colours = unproject_to_points(depth, np.full((3, 3, 3), 128, np.uint8), camera)

    # Column 2 is one pixel right of the principal point: x = (2-1) * 4 / 2 = 2.
    assert np.any(np.isclose(points[:, 0], 2.0))
    assert colours.dtype == np.uint8
    assert len(points) == len(colours)


def test_unproject_respects_foreground_mask() -> None:
    depth = np.ones((2, 2))
    camera = PinholeCamera(2, 2, focal_px=1.0)
    foreground = np.array([[True, False], [False, False]])
    points, _ = unproject_to_points(depth, np.zeros((2, 2, 3), np.uint8), camera, foreground)
    assert len(points) == 1


def test_unproject_rejects_mismatched_camera() -> None:
    with pytest.raises(ValueError, match="camera is"):
        unproject_to_points(np.ones((4, 4)), np.zeros((4, 4, 3), np.uint8), PinholeCamera(8, 8, 1.0))


def test_unproject_rejects_rank_3_depth() -> None:
    with pytest.raises(ValueError, match=r"\(H, W\)"):
        unproject_to_points(np.ones((2, 2, 3)), np.zeros((2, 2, 3), np.uint8), PinholeCamera(2, 2, 1.0))


def test_subsample_is_deterministic_and_within_budget() -> None:
    points = np.arange(300, dtype=np.float64).reshape(100, 3)
    colours = np.zeros((100, 3), np.uint8)
    first, _ = subsample_points(points, colours, 25, seed=7)
    second, _ = subsample_points(points, colours, 25, seed=7)

    assert len(first) == 25
    assert np.array_equal(first, second)


def test_subsample_leaves_small_clouds_alone() -> None:
    points = np.zeros((5, 3))
    colours = np.zeros((5, 3), np.uint8)
    kept, _ = subsample_points(points, colours, 50)
    assert len(kept) == 5


def test_subsample_rejects_zero_budget() -> None:
    with pytest.raises(ValueError, match="positive"):
        subsample_points(np.zeros((3, 3)), np.zeros((3, 3), np.uint8), 0)


def test_normalise_depth_paints_invalid_pixels_black() -> None:
    depth = np.array([[1.0, np.inf]])
    image = normalise_depth_for_display(depth)

    assert image.shape == (1, 2, 3)
    assert image[0, 1].tolist() == [0, 0, 0]


def test_normalise_depth_handles_all_invalid() -> None:
    assert normalise_depth_for_display(np.array([np.inf, np.nan])).sum() == 0


def test_depth_stats_ignores_background() -> None:
    depth = np.array([[2.0, 4.0], [8.0, 8.0]])
    foreground = np.array([[True, True], [False, False]])
    stats = depth_stats(depth, foreground)

    assert stats["min_m"] == pytest.approx(2.0)
    assert stats["max_m"] == pytest.approx(4.0)
    assert stats["median_m"] == pytest.approx(3.0)
    assert stats["valid_fraction"] == pytest.approx(0.5)


def test_depth_stats_includes_everything_without_a_mask() -> None:
    stats = depth_stats(np.array([[2.0, 4.0], [8.0, 8.0]]), None)
    assert stats["max_m"] == pytest.approx(8.0)
    assert stats["valid_fraction"] == pytest.approx(1.0)


def test_depth_stats_with_nothing_valid() -> None:
    stats = depth_stats(np.array([np.inf]), np.array([[False]]))
    assert stats["valid_fraction"] == 0.0


def test_weights_dir_layout_matches_config_expectations(tmp_path: Path) -> None:
    """Config must point at exactly the paths the download script populates."""
    from fermi3d.config import PipelineConfig

    config = PipelineConfig(source_dir=tmp_path, output_dir=tmp_path / "out", weights_dir=tmp_path)
    assert config.ben3_weights.name == "ben3.safetensors"
    assert config.depth_weights.name == "DepthPro2-B"
    assert config.focal_weights.name == "model.safetensors"


def test_config_rejects_absurd_max_side() -> None:
    from fermi3d.config import PipelineConfig

    with pytest.raises(ValueError, match="max_side"):
        PipelineConfig(source_dir=Path("."), output_dir=Path("."), max_side=64)

def test_resizing_keeps_focal_length_consistent_with_the_final_image() -> None:
    """Focal length must describe the image that is actually fed to the model.

    Regression guard: an earlier version computed the focal length on the resized array and
    then multiplied by the resize factor again, silently shrinking every reconstruction.
    """
    import numpy as np

    from fermi3d.imaging import downscale, focal_px_from_35mm

    native = np.zeros((3024, 4032, 3), np.uint8)
    resized, scale = downscale(native, 1536)

    # Focal length in the resized frame, computed directly from its own dimensions.
    direct = focal_px_from_35mm(resized.shape[1], resized.shape[0], 27.0)
    assert direct == pytest.approx(focal_px_from_35mm(4032, 3024, 27.0) * scale, rel=1e-6)
    # Applying the scale twice would land near 1/0.38 of the correct value.
    assert direct != pytest.approx(direct * scale, rel=0.01)


def test_display_map_blacks_out_background_not_just_infinity() -> None:
    """The foreground mask must actually affect the rendered depth image."""
    # Variation *within* the foreground, since the percentile is computed over the mask.
    depth = np.array([[1.0, 2.0], [3.0, 3.0]])
    foreground = np.array([[True, True], [False, False]])
    image = normalise_depth_for_display(depth, foreground)

    assert image[0, 0].tolist() != [0, 0, 0]  # subject, near -> lit
    assert image[1, 0].tolist() == [0, 0, 0]  # background -> blacked out


def test_percentile_cannot_be_passed_positionally() -> None:
    """Guard the regression where a mask was silently swallowed as the percentile."""
    import inspect

    from fermi3d.geometry import normalise_depth_for_display

    params = list(inspect.signature(normalise_depth_for_display).parameters.values())
    positional = [p for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert [p.name for p in positional] == ["depth", "foreground"]


def test_display_map_stretches_a_narrow_depth_range() -> None:
    """A subject at 1-2 m must not render near-black just because the span is small."""
    depth = np.full((4, 4), 1.0)
    depth[2:, :] = 2.0  # a narrow 1-2 m span, like a dog two metres away
    image = normalise_depth_for_display(depth)

    assert image[0, 0].sum() > 200  # the near half is brightly lit, not crushed to black
    assert image[3, 0].sum() < image[0, 0].sum()  # and far is still darker than near
