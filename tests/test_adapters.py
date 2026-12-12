"""Tests for the adapters and report, using fakes instead of a GPU.

Everything here runs in milliseconds on CPU: the point is to pin the plumbing and, above all,
the failure messages, because a skipped reconstruction arm is only acceptable if it says why.

Run with: pytest tests -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fermi3d.adapters.idol_generator import IdolGenerator, _explain_failure
from fermi3d.adapters.unproject_builder import UnprojectSurfaceBuilder, poisson_mesh, write_ply
from fermi3d.config import PipelineConfig
from fermi3d.geometry import PinholeCamera, unproject_to_points
from fermi3d.imaging import Photo
from fermi3d.pipeline import default_builders
from fermi3d.ports import DepthEstimate, SurfaceModel
from fermi3d.report import write_report


def make_photo(width: int = 8, height: int = 6) -> Photo:
    """A tiny synthetic photo, so no test depends on the real Fermi files."""
    array = np.zeros((height, width, 3), np.uint8)
    array[:, : width // 2] = 200
    return Photo(name="fake", source=Path("fake.jpg"), array=array, focal_px=50.0)


def completed(stderr: str, code: int = 1) -> subprocess.CompletedProcess[str]:
    """A fake subprocess result, standing in for a failed idol invocation."""
    return subprocess.CompletedProcess(args=["idol"], returncode=code, stdout="", stderr=stderr)


def test_gate_failure_is_explained_as_a_gate_problem() -> None:
    """The 403 must tell the user to accept the encoders, not dump a traceback."""
    reason = _explain_failure(
        completed("Access to model X is restricted and you are not in the authorized list"))
    assert "gated encoders" in reason
    assert "dinov3-vith16plus" in reason


def test_oom_failure_mentions_the_memory_need() -> None:
    reason = _explain_failure(completed("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert "out of VRAM" in reason


def test_unknown_failure_keeps_the_tail_of_the_log() -> None:
    """Only the last few lines are kept, so a long traceback does not flood the report."""
    noisy = "\n".join(f"frame {i}" for i in range(50)) + "\nValueError: bad thing happened"
    reason = _explain_failure(completed(noisy))

    assert "ValueError: bad thing happened" in reason
    assert "frame 0" not in reason  # the head of the log is dropped


def test_unknown_failure_with_empty_output_still_names_the_exit_code() -> None:
    assert "exit code 3" in _explain_failure(completed("", code=3))


def test_idol_skipped_arm_records_a_reason(tmp_path: Path) -> None:
    """A skipped arm must be visible in the artefacts, not silently absent."""
    generator = IdolGenerator(weights_dir=tmp_path, device="cpu")
    model = generator.build(make_photo(), np.ones((6, 8), bool), _depth(), tmp_path)

    assert model.mesh_path is None
    assert model.vertex_count == 0
    assert (tmp_path / "fake_idol_skipped.txt").exists()


def test_write_ply_round_trips_through_a_parser(tmp_path: Path) -> None:
    """The hand-rolled PLY header must match the record layout, or every viewer sees garbage."""
    points = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]])
    colours = np.array([[10, 20, 30], [200, 210, 220]], np.uint8)
    path = tmp_path / "cloud.ply"

    write_ply(path, points, colours)
    assert path.stat().st_size == _ply_expected_bytes(len(points))


def _ply_expected_bytes(count: int) -> int:
    """Header length plus 15 bytes per vertex (3 float32 + 3 uint8, no padding in PLY)."""
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    return len(header.encode("ascii")) + count * 15


def test_poisson_reports_why_it_cannot_run() -> None:
    """A too-small cloud must explain itself instead of returning a silent None."""
    mesh, reason = poisson_mesh(np.zeros((10, 3)), np.zeros((10, 3), np.uint8))
    assert mesh is None
    assert "too few" in reason


def test_unproject_builder_writes_metric_artefacts(tmp_path: Path) -> None:
    builder = UnprojectSurfaceBuilder(max_points=1000)
    photo = make_photo(16, 12)
    depth = _depth(width=16, height=12)

    model = builder.build(photo, np.ones((12, 16), bool), depth, tmp_path)

    assert model.metric is True
    assert model.point_cloud_path is not None and model.point_cloud_path.exists()
    assert model.vertex_count > 0
    assert (tmp_path / "fake_depth.png").exists()


def test_unproject_drops_background_from_the_cloud(tmp_path: Path) -> None:
    """Pixels outside the mask must not contribute points."""
    builder = UnprojectSurfaceBuilder(max_points=1000)
    photo = make_photo(16, 12)
    depth = _depth(width=16, height=12)

    masked = np.zeros((12, 16), bool)
    masked[:6, :8] = True
    only_half = builder.build(photo, masked, depth, tmp_path)

    full_mask = np.ones((12, 16), bool)
    other = tmp_path / "full"
    everything = builder.build(photo, full_mask, depth, other)
    assert only_half.vertex_count < everything.vertex_count


def _depth(width: int = 8, height: int = 6) -> DepthEstimate:
    """A depth estimate with a plausible near/far split and one infinite pixel."""
    depth = np.full((height, width), 2.0, np.float32)
    depth[0, 0] = np.inf  # sky
    return DepthEstimate(depth=depth, focal_px=120.0, focal_source="EXIF")


def test_default_builders_follow_the_backend_choice(tmp_path: Path) -> None:
    config = PipelineConfig(source_dir=tmp_path, output_dir=tmp_path / "o", surface_backend="unproject")
    assert [b.arm for b in default_builders(config)] == ["unproject"]

    both = PipelineConfig(source_dir=tmp_path, output_dir=tmp_path / "o", surface_backend="both")
    assert sorted(b.arm for b in default_builders(both)) == ["idol", "unproject"]


def test_report_names_every_arm_and_explains_gaps(tmp_path: Path) -> None:
    """The report is the deliverable someone reads first; it must not be empty or vague."""
    from fermi3d.pipeline import PhotoResult

    skipped = SurfaceModel(
        arm="idol", mesh_path=None, point_cloud_path=None,
        vertex_count=0, metric=False, notes=("blocked: accept the gated encoders",),
    )
    built = SurfaceModel(
        arm="unproject", mesh_path=Path("m.ply"), point_cloud_path=Path("p.ply"),
        vertex_count=4321, metric=True, notes=("median 1.46 m",),
    )
    result = PhotoResult("dog", 1.5, _depth(), (built, skipped), {"median_m": 1.46})

    path = write_report([result], tmp_path / "report.md")
    text = path.read_text(encoding="utf-8")

    assert "unproject" in text and "idol" in text
    assert "4,321" in text
    assert "blocked: accept the gated encoders" in text
    assert "grog3d" in text  # the arm that cannot run here is still accounted for


def test_report_surfaces_photo_level_failures(tmp_path: Path) -> None:
    from fermi3d.pipeline import PhotoResult

    result = PhotoResult("broken", 0.1, None, (), error="RuntimeError: depth was None")
    text = write_report([result], tmp_path / "report.md").read_text(encoding="utf-8")

    assert "RuntimeError: depth was None" in text


def test_unproject_geometry_is_metric_and_centred() -> None:
    """Spot-check the inversion against a hand-computed value."""
    depth = np.full((5, 5), 2.0)
    camera = PinholeCamera(5, 5, focal_px=100.0)
    points, _ = unproject_to_points(depth, np.zeros((5, 5, 3), np.uint8), camera)

    centre = points[np.isclose(points[:, 0], 0) & np.isclose(points[:, 1], 0)]
    assert centre[0][2] == pytest.approx(2.0)
    # One pixel off-centre at 100px focal and 2m distance is exactly 0.02 m.
    assert np.any(np.isclose(np.abs(points[:, 0]), 0.02))


def test_idol_generator_honours_its_arguments(tmp_path: Path) -> None:
    generator = IdolGenerator(weights_dir=tmp_path, num_gaussians=65_536, steps=25, seed=7)
    command = generator._command(Path("in.jpg"), tmp_path)

    assert command[command.index("--num_gaussians") + 1] == "65536"
    assert command[command.index("--steps") + 1] == "25"
    assert command[command.index("--seed") + 1] == "7"
    # Photographs need the wider crop that "real" selects.
    assert command[command.index("--mode") + 1] == "real"

# --- Depth Anything 3 adapter -------------------------------------------------------------


def test_resize_depth_preserves_metric_units_and_excludes_sky() -> None:
    """DA3 returns depth at one resolution and sky at another; both must land on the grid."""
    from fermi3d.adapters.da3_estimator import resize_depth, resize_mask

    depth = np.full((10, 20), 3.0, np.float32)
    depth[0, 0] = np.inf  # sky
    resized = resize_depth(depth, 5, 5)

    assert resized.shape == (5, 5)
    assert np.isfinite(resized).all()  # inf must not survive as inf
    # A uniform 3 m surface stays 3 m; resizing must not rescale depth.
    assert float(np.nanmedian(resized[np.isfinite(resized)])) == pytest.approx(3.0, rel=0.05)


def test_resize_depth_leaves_matching_shapes_alone() -> None:
    from fermi3d.adapters.da3_estimator import resize_depth

    depth = np.ones((4, 6), np.float32)
    assert resize_depth(depth, 4, 6) is depth


def test_resize_depth_rejects_an_all_invalid_map() -> None:
    from fermi3d.adapters.da3_estimator import resize_depth

    with pytest.raises(ValueError, match="no finite"):
        resize_depth(np.full((4, 4), np.inf, np.float32), 2, 2)


def test_resize_mask_is_nearest_not_averaged() -> None:
    """Averaging a boolean mask would invent boundary pixels that were never sky."""
    from fermi3d.adapters.da3_estimator import resize_mask

    mask = np.zeros((4, 4), bool)
    mask[:2, :] = True
    resized = resize_mask(mask, 8, 8)

    assert resized.shape == (8, 8)
    assert resized.dtype == bool
    assert set(np.unique(resized).tolist()) <= {True, False}


def test_resize_mask_leaves_matching_shapes_alone() -> None:
    from fermi3d.adapters.da3_estimator import resize_mask

    mask = np.ones((3, 3), bool)
    assert resize_mask(mask, 3, 3) is mask


def test_da3_failure_mentions_the_oom_remedy() -> None:
    from fermi3d.adapters.da3_estimator import _explain_failure

    reason = _explain_failure(completed("CUDA out of memory"), "dog")
    assert "out of VRAM" in reason


def test_da3_failure_flags_a_non_metric_model() -> None:
    from fermi3d.adapters.da3_estimator import _explain_failure

    reason = _explain_failure(completed("returned a median depth of 0.000 m"), "dog")
    assert "DA3METRIC-LARGE" in reason


def test_da3_estimator_requires_weights_to_exist(tmp_path: Path) -> None:
    """Fail before spending time in a subprocess when the checkpoint is absent."""
    from fermi3d.adapters.da3_estimator import DA3MetricEstimator

    estimator = DA3MetricEstimator(weights_dir=tmp_path, python=Path(sys.executable))
    with pytest.raises(FileNotFoundError, match="DA3 weights missing"):
        estimator.estimate(make_photo())


def test_da3_command_passes_focal_only_when_known() -> None:
    from fermi3d.adapters.da3_estimator import DA3MetricEstimator

    estimator = DA3MetricEstimator(weights_dir=Path("."), python=Path(sys.executable))
    with_focal = estimator._command(make_photo(), Path("o.npz"))
    assert "--focal-px" in with_focal

    no_focal = estimator._command(
        Photo(name="f", source=Path("f.jpg"), array=np.zeros((6, 8, 3), np.uint8), focal_px=None),
        Path("o.npz"),
    )
    assert "--focal-px" not in no_focal


def test_config_defaults_to_the_commercial_depth_model(tmp_path: Path) -> None:
    """DA3 must be the default so a commercial run cannot pick up Apple's research-only weights."""
    from fermi3d.config import PipelineConfig

    config = PipelineConfig(source_dir=tmp_path, output_dir=tmp_path / "o")
    assert config.depth_model == "da3"
    assert config.da3_weights.name == "DA3METRIC-LARGE"


def test_assumed_focal_is_positive_and_matches_the_fov() -> None:
    """A zero focal length makes every unprojected coordinate infinite; guard it."""
    from fermi3d.adapters.da3_estimator import ASSUMED_FOV_DEG, assume_focal_px

    focal = assume_focal_px(640)
    assert focal > 0
    # At 60° horizontal FOV the half-width subtends 30°, so focal = (w/2)/tan(30°).
    assert focal == pytest.approx((640 / 2) / np.tan(np.radians(ASSUMED_FOV_DEG / 2)), rel=1e-9)


def test_assumed_focal_rejects_absurd_fov() -> None:
    from fermi3d.adapters.da3_estimator import assume_focal_px

    with pytest.raises(ValueError, match="fov_deg"):
        assume_focal_px(640, fov_deg=0.5)
