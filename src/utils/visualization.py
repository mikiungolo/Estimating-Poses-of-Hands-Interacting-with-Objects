"""
Qualitative visualization: overlay predictions on RGB.

Spec: "overlay predicted 3D pose directly onto original RGB
using camera intrinsic calibration parameters... predicted MANO 3D
hand mesh (778 vertices) and transformed YCB 3D object mesh
oriented via predicted quaternion and translation should be rendered
with dynamic transparency (e.g., alpha = 0.65) and distinct color overlays"

Implemented (Part 1, data inspection): draw_keypoints_2d, plot_mesh_overlay,
plot_hand_object (matplotlib, no OpenGL needed).
Still to do (Figure 4, Part 3): overlay_predictions, render_hand_object (pyrender),
create_comparison_figure.
"""
from __future__ import annotations

import numpy as np

from src.utils.mano import SKELETON

# one color per finger (thumb, index, middle, ring, little), RGB 0-255
FINGER_COLORS = ((230, 60, 60), (240, 160, 30), (60, 180, 75), (40, 120, 220), (160, 70, 200))


def _project(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = np.clip(points[:, 2:3], 1e-6, None)
    return points[:, :2] / z * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def draw_keypoints_2d(
    image: np.ndarray,
    keypoints_2d: np.ndarray,
    connections: list = None,
    color: tuple = None,
    radius: int = 3,
) -> np.ndarray:
    """
    Draw the 21 hand joints and bones on a copy of the image (uint8, H x W x 3).
    color=None -> one color per finger; otherwise a single RGB color.
    """
    import cv2

    img = np.ascontiguousarray(image.copy())
    connections = SKELETON if connections is None else connections
    kp = np.asarray(keypoints_2d, dtype=np.float64)
    for i, (a, b) in enumerate(connections):
        c = color if color is not None else FINGER_COLORS[min(i // 4, 4)]
        cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), c, 2, cv2.LINE_AA)
    for j, p in enumerate(kp):
        if color is not None:
            c = color
        else:
            c = (255, 255, 255) if j == 0 else FINGER_COLORS[(j - 1) // 4]
        cv2.circle(img, (int(p[0]), int(p[1])), radius, c, -1, cv2.LINE_AA)
    return img


def plot_mesh_overlay(
    ax,
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    color: str = "tab:blue",
    alpha: float = 0.65,
) -> None:
    """
    Draw a 3D mesh (camera frame, any unit) projected on a matplotlib axis that already
    shows the image. Triangles are drawn from far to near (painter's algorithm), so
    nearer parts cover farther ones.
    """
    from matplotlib.collections import PolyCollection

    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces)
    uv = _project(verts, K)
    depth = verts[faces, 2].mean(axis=1)
    order = np.argsort(-depth)
    polys = uv[faces[order]]
    ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none", alpha=alpha))


def plot_hand_object(
    ax,
    rgb: np.ndarray,
    K: np.ndarray,
    hand_verts: np.ndarray | None = None,
    hand_faces: np.ndarray | None = None,
    obj_verts: np.ndarray | None = None,
    obj_faces: np.ndarray | None = None,
    joints_2d: np.ndarray | None = None,
    title: str | None = None,
    alpha: float = 0.65,
) -> None:
    """
    Image + object mesh (red) + hand mesh (blue) + optional 2D joints.
    """
    ax.imshow(rgb)
    if obj_verts is not None and obj_faces is not None:
        plot_mesh_overlay(ax, obj_verts, obj_faces, K, color="tab:red", alpha=alpha)
    if hand_verts is not None and hand_faces is not None:
        plot_mesh_overlay(ax, hand_verts, hand_faces, K, color="tab:blue", alpha=alpha)
    if joints_2d is not None:
        ax.scatter(joints_2d[:, 0], joints_2d[:, 1], s=8, c="lime")
    ax.set_xlim(0, rgb.shape[1])
    ax.set_ylim(rgb.shape[0], 0)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


def overlay_predictions(
    rgb: np.ndarray,
    pred: dict,
    target: dict = None,
    intrinsics: np.ndarray = None,
    mano_layer=None,
    obj_meshes: dict = None,
    alpha: float = 0.65,
) -> np.ndarray:
    """
    Overlay predictions (and optionally GT) on RGB image.

    Args:
        rgb: (H, W, 3) uint8 or float32 [0,1]
        pred: dict with hand_joints_3d, hand_mano, obj_pose, etc.
        target: optional ground truth for comparison
        intrinsics: (3, 3) camera matrix
        mano_layer: MANO layer to generate hand mesh
        obj_meshes: dict {class_id: trimesh.Trimesh} YCB object meshes
        alpha: mesh transparency (0.65 default)
    Returns:
        vis: (H, W, 3) uint8 image with overlay
    """
    raise NotImplementedError("Implement overlay_predictions")


def render_hand_object(
    rgb: np.ndarray,
    hand_verts: np.ndarray,
    hand_faces: np.ndarray,
    obj_verts: np.ndarray,
    obj_faces: np.ndarray,
    intrinsics: np.ndarray,
    hand_color: tuple = (0.0, 1.0, 0.0),
    obj_color: tuple = (1.0, 0.0, 0.0),
    alpha: float = 0.65,
) -> np.ndarray:
    """Off-screen rendering with pyrender for mesh overlay."""
    raise NotImplementedError("Implement render_hand_object")


def create_comparison_figure(
    rgb: np.ndarray,
    pred: dict,
    target: dict,
    intrinsics: np.ndarray,
    mano_layer=None,
    obj_meshes: dict = None,
) -> np.ndarray:
    """Create comparison figure: GT left, Pred right (like Figure 4)."""
    raise NotImplementedError("Implement create_comparison_figure")
