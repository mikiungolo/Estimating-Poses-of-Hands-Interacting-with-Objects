"""
Active object (Part 1).

Project definition: "an active object is strictly defined as an object in direct
contact with the hand in a given frame. Frames without active contact must be
identified and handled accordingly."

Implementation:
- the hand is the MANO mesh (778 vertices, src/utils/mano.py), in millimeters;
- for EVERY object on the table we measure the distance between the hand vertices and
  the object surface (Euclidean point-to-surface distance, approximated with ~1 mm
  dense samples of the YCB mesh);
- the active object is the object closest to the hand, if that distance is below
  `threshold_mm`; otherwise the frame has no active object;
- objects whose pose is missing in a frame (all zeros in DexYCB) are skipped
  (distance = nan).

The table for all frames is computed once by scripts/compute_active_object.py
(active_object.npz) and read by the Dataset with active_lookup().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NO_OBJECT = -1  # active_ycb_id of a frame without contact


class ObjectSurface:
    """Dense samples of one object surface (object frame, mm) with a KD-tree for queries."""

    def __init__(self, surface_points: np.ndarray):
        self.tree = cKDTree(np.asarray(surface_points, dtype=np.float64))

    def distance(self, points_cam: np.ndarray, pose_3x4: np.ndarray) -> float:
        """
        Minimum distance between points in the CAMERA frame (mm) and the object surface,
        with the object placed by pose [R | t] (t in mm). The points are moved into the
        object frame (R^T (p - t)), so the KD-tree is built only once per object.
        """
        R, t = pose_3x4[:, :3], pose_3x4[:, 3]
        points_obj = (np.asarray(points_cam, dtype=np.float64) - t) @ R
        return float(self.tree.query(points_obj, k=1)[0].min())


def select_active_object(
    distances_mm: np.ndarray, ycb_ids: np.ndarray, threshold_mm: float
) -> tuple[int, float]:
    """
    Active object of a frame from the hand distance to each object on the table
    (nan = object without a pose in this frame, ignored).
    Returns (ycb id of the active object or NO_OBJECT, distance of the closest object,
    nan if no object has a valid pose).
    """
    if len(distances_mm) == 0 or not np.isfinite(distances_mm).any():
        return NO_OBJECT, float("nan")
    i = int(np.nanargmin(distances_mm))
    closest = float(distances_mm[i])
    return (int(ycb_ids[i]) if closest < threshold_mm else NO_OBJECT), closest


def load_active_object_table(path: str | Path) -> dict[str, np.ndarray]:
    """Arrays of active_object.npz (see scripts/compute_active_object.py)."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def active_lookup(table: dict[str, np.ndarray]) -> dict[tuple[str, int], int]:
    """{(sequence, frame): active ycb id, or NO_OBJECT}, ready for the Dataset."""
    return {
        (str(s), int(f)): int(a)
        for s, f, a in zip(table["sequence"], table["frame"], table["active_ycb_id"], strict=True)
    }


def contact_statistics(table: dict[str, np.ndarray], thresholds=(2.0, 5.0, 10.0)) -> dict:
    """Numbers for the report: frames with a hand, share with an active object per threshold."""
    valid = table["hand_valid"] & np.isfinite(table["min_dist_mm"])  # hand and >= 1 object pose
    dist = table["min_dist_mm"][valid]
    active = table["active_ycb_id"][valid] != NO_OBJECT
    stats = {
        "frames": int(len(valid)),
        "frames_with_hand": int(table["hand_valid"].sum()),
        "frames_measured": int(valid.sum()),
        "frames_with_active_object": int(active.sum()),
        "active_is_grasped_object": float(
            (table["active_ycb_id"][valid][active] == table["grasped_id"][valid][active]).mean()
        ) if active.any() else float("nan"),
    }
    for t in thresholds:
        stats[f"share_active_{t:g}mm"] = float((dist < t).mean()) if len(dist) else 0.0
    return stats
