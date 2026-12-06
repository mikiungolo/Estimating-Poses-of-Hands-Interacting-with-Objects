"""
Geometry utilities: projection, quaternion, MANO, transformations.
Use pytorch3d.transforms where possible.
"""
from __future__ import annotations

import numpy as np
import torch


def project_3d_to_2d(
    points_3d: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    """Project 3D points (camera coords) to 2D pixels."""
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    x = points_3d[..., 0]
    y = points_3d[..., 1]
    z = points_3d[..., 2].clamp(min=1e-6)

    u = fx * x / z + cx
    v = fy * y / z + cy

    return torch.stack([u, v], dim=-1)


def quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Quaternion (x, y, z, w) -> Rotation matrix (3, 3). Use pytorch3d.transforms.quaternion_to_matrix."""
    raise NotImplementedError("Use pytorch3d.transforms.quaternion_to_matrix")


def rotmat_to_quat(rotmat: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (3, 3) -> Quaternion (x, y, z, w). Use pytorch3d.transforms.matrix_to_quaternion."""
    raise NotImplementedError("Use pytorch3d.transforms.matrix_to_quaternion")


def transform_points(points: torch.Tensor, rotmat: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Apply rotation + translation to 3D points."""
    return points @ rotmat.transpose(-2, -1) + trans


def mano_forward(mano_params: torch.Tensor, mano_layer) -> dict:
    """Forward MANO layer (smplx) to get vertices and joints."""
    raise NotImplementedError("Integrate smplx MANO layer")


def estimate_contact_points(hand_verts: torch.Tensor, obj_verts: torch.Tensor, threshold: float = 5.0) -> torch.Tensor:
    """Estimate contact map: per-vertex hand-object distance < threshold."""
    raise NotImplementedError("Implement contact estimation")


def load_obj_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Wavefront .obj mesh file.

    Args:
        path: Path to the .obj file.

    Returns:
        verts: (N, 3) float32 array of vertex coordinates.
        faces: (M, 3) int64 array of face indices (0-based).
    """
    from pathlib import Path

    path = Path(path)
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()
                face: list[int] = []
                for part in parts[1:]:
                    # Gestire formati come v, v/t, v//n, v/t/n: prendere solo l'indice del vertice
                    vertex_index = int(part.split("/")[0]) - 1
                    face.append(vertex_index)
                faces.append(face)

    verts_array = np.array(verts, dtype=np.float32)
    faces_array = np.array(faces, dtype=np.int64)
    return verts_array, faces_array


def compute_min_vertex_distance(verts1: np.ndarray, verts2: np.ndarray) -> float:
    """Compute the minimum Euclidean distance between two sets of 3D vertices.

    Args:
        verts1: (N, 3) array of vertices.
        verts2: (M, 3) array of vertices.

    Returns:
        Minimum distance as a Python float.
    """
    diff = verts1[:, None, :] - verts2[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    return float(dist.min())
