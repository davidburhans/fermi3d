"""Depth-unprojection surface builder: metric point cloud plus a Poisson mesh.

This is the arm that always runs. It uses only surfaces the camera actually saw, so it is
metrically honest but leaves holes where the subject occludes itself — the trade against idol,
which invents the unseen sides.

Example:
    >>> builder = UnprojectSurfaceBuilder(max_points=1_500_000)
    >>> model = builder.build(photo, foreground, depth, out_dir=Path("out"))
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..geometry import (
    PinholeCamera,
    depth_stats,
    normalise_depth_for_display,
    subsample_points,
    unproject_to_points,
)
from ..imaging import Photo, save_rgb
from ..ports import DepthEstimate, SurfaceModel

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]


def write_ply(path: Path, points: FloatArray, colours: npt.NDArray[np.uint8]) -> None:
    """Write a coloured point cloud as a binary PLY readable by MeshLab/CloudCompare."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(points)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    # Struct-of-arrays layout must match the header exactly: 3 floats then 3 bytes.
    record = np.empty(count, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("r", "u1"), ("g", "u1"), ("b", "u1")])
    record["x"], record["y"], record["z"] = points[:, 0], points[:, 1], points[:, 2]
    record["r"], record["g"], record["b"] = colours[:, 0], colours[:, 1], colours[:, 2]

    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(record.tobytes())


def poisson_mesh(
    points: FloatArray, colours: npt.NDArray[np.uint8]
) -> tuple[Any, str | None]:
    """Reconstruct a closed surface from a point cloud via Open3D's Poisson method.

    Returns ``(mesh, None)`` on success and ``(None, reason)`` otherwise, so a failed surface
    explains itself in the report instead of vanishing.

    Open3D 0.20 no longer derives normals for you: ``create_from_point_cloud_poisson`` raises
    "Point cloud has no normals" unless ``estimate_normals`` runs first.
    """
    if len(points) < 500:
        return None, f"only {len(points)} points, too few for Poisson reconstruction"
    try:
        import open3d as o3d
    except ImportError:
        return None, "open3d is not installed; wrote the point cloud only"

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255.0)
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # Poisson needs an oriented normal field; the camera sits at the origin looking down +z.
    # estimate_normals is silent when its search radius encloses no neighbours, which then makes
    # orient_normals_towards_camera_location raise "No normals in the PointCloud". Widen the
    # radius and fall back to a k-NN search before giving up, and report if normals are still absent.
    problem = _ensure_normals(cloud, points, o3d)
    if problem:
        return None, problem
    cloud.orient_normals_towards_camera_location(camera_location=np.zeros(3))

    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=9)
    except Exception as exc:  # noqa: BLE001 — Open3D's failure modes are many; the last line is reported per-photo
        return None, f"Poisson reconstruction failed: {str(exc).splitlines()[-1][:160]}"

    # Rebind to a new name with an explicit dtype: assigning the converted array
    # back onto Open3D's return value conflicts with the type mypy inferred from
    # the tuple unpack, and np.quantile has no overload for the result.
    density_values = np.asarray(densities, dtype=np.float64)
    density_mask = density_values < np.quantile(density_values, 0.02)
    # open3d's own py.typed stubs declare Sequence[bool]; the runtime takes a
    # numpy mask, which is the documented usage every Poisson run here uses.
    mesh.remove_vertices_by_mask(density_mask)  # type: ignore[arg-type]
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    if len(mesh.vertices) == 0:
        return None, "Poisson produced an empty mesh after density culling"
    return mesh, None


def _ensure_normals(cloud: Any, points: FloatArray, o3d: Any) -> str | None:
    """Populate a normal field on ``cloud``, returning None on success or a reason on failure.

    Tries a radius scaled to the cloud's extent first, then doubles it, then falls back to a
    k-NN search — a sparse or thin cloud can leave the first radius enclosing no neighbours at
    all, which Open3D does not report as an error.
    """
    attempts = (
        o3d.geometry.KDTreeSearchParamHybrid(radius=_normal_radius(points), max_nn=30),
        o3d.geometry.KDTreeSearchParamHybrid(radius=_normal_radius(points) * 4, max_nn=30),
        o3d.geometry.KDTreeSearchParamKNN(knn=min(30, max(6, len(points) // 10))),
    )
    for search in attempts:
        try:
            cloud.estimate_normals(search_param=search)
        except Exception:  # noqa: BLE001 — a search param Open3D rejects is expected; try the next
            continue
        if cloud.has_normals():
            return None
    return "could not estimate a normal field; point cloud is too sparse or too thin"


def _normal_radius(points: FloatArray) -> float:
    """Neighbourhood radius for normal estimation, scaled to the cloud's own extent."""
    extent = float(np.percentile(np.linalg.norm(points, axis=1), 95)) or 1.0
    return max(extent * 0.05, 1e-3)


class UnprojectSurfaceBuilder:
    """Builds a metric point cloud and Poisson mesh from depth + foreground.

    Attributes:
        max_points: Vertex budget for the written point cloud.
        seed: RNG seed for subsampling, keeping reruns byte-identical.
    """

    arm = "unproject"

    def __init__(self, max_points: int = 1_500_000, seed: int = 0) -> None:
        self.max_points = max_points
        self.seed = seed

    def build(
        self, photo: Photo, foreground: BoolArray, depth: DepthEstimate, out_dir: Path
    ) -> SurfaceModel:
        """Unproject ``depth`` through the photo's intrinsics and write the artefacts.

        Example:
            >>> UnprojectSurfaceBuilder().build(photo, fg, estimate, Path("out")).vertex_count > 0
            True
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        camera = PinholeCamera(photo.width, photo.height, depth.focal_px)
        stats = depth_stats(depth.depth, foreground)

        points, colours = unproject_to_points(depth.depth, photo.array, camera, foreground)
        points, colours = subsample_points(points, colours, self.max_points, seed=self.seed)

        cloud_path = out_dir / f"{photo.name}_points.ply"
        if len(points):
            write_ply(cloud_path, points, colours)

        save_rgb(
            out_dir / f"{photo.name}_depth.png",
            normalise_depth_for_display(depth.depth, foreground),
        )
        mesh, mesh_problem = self._write_mesh(points, colours, out_dir, photo.name)

        notes = [
            f"depth range {stats['min_m']:.2f}-{stats['max_m']:.2f} m, "
            f"median {stats['median_m']:.2f} m",
            f"{stats['valid_fraction']:.1%} of pixels became surface",
            f"focal length from {depth.focal_source}",
            "only camera-visible surfaces; occluded sides are holes, not inferred",
        ]
        if mesh_problem:
            notes.append(f"no mesh: {mesh_problem}")

        return SurfaceModel(
            arm=self.arm,
            mesh_path=mesh,
            point_cloud_path=cloud_path if len(points) else None,
            vertex_count=len(points),
            metric=True,
            notes=tuple(notes),
        )

    def _write_mesh(
        self,
        points: FloatArray,
        colours: npt.NDArray[np.uint8],
        out_dir: Path,
        name: str,
    ) -> tuple[Path | None, str | None]:
        """Poisson-reconstruct and export a PLY, returning ``(path, failure_reason)``."""
        mesh, problem = poisson_mesh(points, colours)
        if mesh is None:
            return None, problem

        import open3d as o3d

        path = out_dir / f"{name}_mesh.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(path, mesh):
            return None, "open3d refused to write the mesh file"
        return path, None
