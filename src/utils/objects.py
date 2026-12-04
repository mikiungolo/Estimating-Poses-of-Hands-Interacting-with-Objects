"""
YCB object meshes of DexYCB (config.data_root/models/<ycb name>/...).

Meshes are returned in MILLIMETERS, in the object frame; place them in the camera
frame with the object pose of load_frame() (also in millimeters):
    points_cam = transform_points_np(points_obj, sample["obj_poses"][i])
"""
from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

# preferred mesh file inside each model folder (DexYCB uses textured_simple.obj)
_MESH_CANDIDATES = ("textured_simple.obj", "textured.obj")


def ycb_model_dir(data_root: str | Path, ycb_name: str) -> Path:
    return Path(data_root) / "models" / ycb_name


def ycb_mesh_path(data_root: str | Path, ycb_name: str) -> Path:
    folder = ycb_model_dir(data_root, ycb_name)
    for name in _MESH_CANDIDATES:
        if (folder / name).exists():
            return folder / name
    found = sorted(folder.glob("*.obj")) + sorted(folder.glob("*.ply"))
    if not found:
        raise FileNotFoundError(f"No mesh found in {folder}")
    return found[0]


@cache
def _load_mesh_cached(path: str):
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    # DexYCB/YCB meshes are in meters: convert to millimeters (skip if already in mm)
    if np.ptp(vertices, axis=0).max() < 2.0:
        vertices = vertices * 1000.0
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(mesh.faces), process=False)


def load_ycb_mesh(data_root: str | Path, ycb_name: str):
    """trimesh.Trimesh of a YCB object, vertices in MILLIMETERS (object frame)."""
    return _load_mesh_cached(str(ycb_mesh_path(data_root, ycb_name))).copy()


@cache
def _surface_points_cached(path: str, n_points: int, seed: int) -> np.ndarray:
    import trimesh

    mesh = _load_mesh_cached(path)
    points, _ = trimesh.sample.sample_surface_even(mesh, n_points, seed=seed)
    if len(points) < n_points // 2:  # very uneven meshes: fall back to plain sampling
        points, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    return np.vstack([np.asarray(points), mesh.vertices])


def ycb_surface_points(
    data_root: str | Path, ycb_name: str, n_points: int = 50000, seed: int = 0
) -> np.ndarray:
    """
    Dense points on the object surface (object frame, millimeters), plus the mesh
    vertices. With 50k points the gap between samples is ~1 mm on YCB objects, so
    point-to-sample distances approximate point-to-surface distances well.
    """
    return _surface_points_cached(str(ycb_mesh_path(data_root, ycb_name)), n_points, seed).copy()


def is_valid_pose(pose_3x4: np.ndarray) -> bool:
    """
    False for object poses that DexYCB does not provide in a frame (stored as all
    zeros): a valid [R | t] has finite values and det(R) = 1.
    """
    pose_3x4 = np.asarray(pose_3x4, dtype=np.float64)
    return bool(np.isfinite(pose_3x4).all() and abs(np.linalg.det(pose_3x4[:, :3]) - 1.0) < 1e-2)


def transform_points_np(points: np.ndarray, pose_3x4: np.ndarray) -> np.ndarray:
    """(N, 3) points -> R @ p + t with pose [R | t] (3, 4)."""
    pose_3x4 = np.asarray(pose_3x4, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ pose_3x4[:, :3].T + pose_3x4[:, 3]
