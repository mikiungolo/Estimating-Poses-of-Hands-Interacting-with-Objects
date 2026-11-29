"""
Low-level DexYCB I/O shared by the whole project (Part 1).

Every other component (Dataset, MANO/geometry, active object, visualization) reads
the raw data ONLY through these functions, so that everybody agrees on names,
shapes and units.

Folder layout under config.data_root (see scripts/download_dataset.py):
    <subject>/<sequence>/meta.yml
    <subject>/<sequence>/<serial>/color_XXXXXX.jpg
    <subject>/<sequence>/<serial>/aligned_depth_to_color_XXXXXX.png
    <subject>/<sequence>/<serial>/labels_XXXXXX.npz
    calibration/intrinsics/<serial>_640x480.yml
    calibration/mano_<mano_calib>/mano.yml
    calibration/extrinsics_<extrinsics>/extrinsics.yml
    models/...                                   (YCB meshes, used by the geometry code)

Conventions of the dict returned by load_frame():
- 3D positions (joints_3d, obj_poses translation) are in MILLIMETERS, in the camera
  frame of `serial` (DexYCB stores meters).
- MANO parameters are returned AS STORED by DexYCB (radians / PCA coefficients,
  translation in METERS), because they are fed as they are to the MANO layer.
- 2D positions are pixels of the original 640x480 image.
- K is the 3x3 color intrinsics: u = fx * X / Z + cx, v = fy * Y / Z + cy.
  (checked on subject-01: projecting joints_3d with K gives joints_2d)
"""
from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import yaml
from PIL import Image

# DexYCB object ids (meta.yml -> ycb_ids) -> YCB model names (folder names in models/)
YCB_CLASSES: dict[int, str] = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}

IMAGE_HEIGHT, IMAGE_WIDTH = 480, 640
NUM_JOINTS = 21


class FrameKey(NamedTuple):
    """Identifies one image of the dataset: one camera view of one frame of one sequence."""

    sequence: str  # e.g. "20200709_141754"
    serial: str    # camera serial, e.g. "836212060125"
    frame: int     # frame index inside the sequence, 0 .. num_frames-1


# --------------------------------------------------------------------------- YAML
class _DexYCBLoader(yaml.SafeLoader):
    """SafeLoader that also accepts the '!!python/tuple' tag used by the calibration files."""


_DexYCBLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: loader.construct_sequence(node),
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open() as f:
        return yaml.load(f, Loader=_DexYCBLoader)


# ------------------------------------------------------------------ sequences/meta
def subject_dir(data_root: str | Path, subject: str) -> Path:
    return Path(data_root) / subject


def list_sequences(data_root: str | Path, subject: str) -> list[str]:
    """Sorted sequence names of a subject (100 for subject-01)."""
    root = subject_dir(data_root, subject)
    return sorted(p.name for p in root.iterdir() if (p / "meta.yml").exists())


@cache
def _load_meta_cached(path: str) -> dict[str, Any]:
    return _load_yaml(Path(path))


def load_meta(data_root: str | Path, subject: str, sequence: str) -> dict[str, Any]:
    """
    meta.yml of a sequence. Keys: serials (8 cameras), num_frames, extrinsics,
    ycb_ids (objects on the table), ycb_grasp_ind (index in ycb_ids of the grasped
    object), mano_sides (['right'] or ['left']), mano_calib, pcnn_init.
    """
    return _load_meta_cached(str(subject_dir(data_root, subject) / sequence / "meta.yml"))


def build_index(
    data_root: str | Path,
    subject: str,
    sequences: list[str] | None = None,
    serials: list[str] | None = None,
) -> list[FrameKey]:
    """
    List every (sequence, camera, frame) image, using num_frames of meta.yml.

    Args:
        sequences: restrict to these sequences (e.g. the train split). None = all.
        serials: restrict to these cameras (e.g. a single view). None = all 8.
    """
    keys: list[FrameKey] = []
    for seq in sequences if sequences is not None else list_sequences(data_root, subject):
        meta = load_meta(data_root, subject, seq)
        for serial in meta["serials"]:
            if serials is not None and serial not in serials:
                continue
            keys.extend(FrameKey(seq, serial, f) for f in range(meta["num_frames"]))
    return keys


# -------------------------------------------------------------------- calibration
def calibration_dir(data_root: str | Path) -> Path:
    return Path(data_root) / "calibration"


@cache
def _load_intrinsics_cached(data_root: str, serial: str) -> np.ndarray:
    c = _load_yaml(calibration_dir(data_root) / "intrinsics" / f"{serial}_640x480.yml")["color"]
    return np.array(
        [[c["fx"], 0.0, c["ppx"]], [0.0, c["fy"], c["ppy"]], [0.0, 0.0, 1.0]], dtype=np.float32
    )


def load_intrinsics(data_root: str | Path, serial: str) -> np.ndarray:
    """3x3 intrinsics matrix K of the color camera `serial` (640x480 images)."""
    return _load_intrinsics_cached(str(data_root), serial).copy()


@cache
def _load_betas_cached(data_root: str, mano_calib: str) -> np.ndarray:
    path = calibration_dir(data_root) / f"mano_{mano_calib}" / "mano.yml"
    return np.asarray(_load_yaml(path)["betas"], dtype=np.float32)


def load_mano_betas(data_root: str | Path, mano_calib: str) -> np.ndarray:
    """(10,) MANO shape parameters of the subject (meta.yml -> mano_calib[0])."""
    return _load_betas_cached(str(data_root), mano_calib).copy()


@cache
def _load_extrinsics_cached(data_root: str, name: str) -> dict[str, np.ndarray]:
    raw = _load_yaml(calibration_dir(data_root) / f"extrinsics_{name}" / "extrinsics.yml")
    return {
        str(k): np.asarray(v, dtype=np.float32).reshape(3, 4)
        for k, v in raw["extrinsics"].items()
        if isinstance(v, list) and len(v) == 12
    }


def load_extrinsics(data_root: str | Path, name: str) -> dict[str, np.ndarray]:
    """
    {serial: (3, 4) [R|t]} extrinsics of the camera rig (meta.yml -> extrinsics),
    translation in meters. Only needed for the multi-view extension.
    """
    return {k: v.copy() for k, v in _load_extrinsics_cached(str(data_root), name).items()}


# --------------------------------------------------------------------------- frame
def frame_paths(data_root: str | Path, subject: str, key: FrameKey) -> dict[str, Path]:
    folder = subject_dir(data_root, subject) / key.sequence / key.serial
    return {
        "color": folder / f"color_{key.frame:06d}.jpg",
        "depth": folder / f"aligned_depth_to_color_{key.frame:06d}.png",
        "labels": folder / f"labels_{key.frame:06d}.npz",
    }


def load_frame(
    data_root: str | Path,
    subject: str,
    key: FrameKey,
    load_rgb: bool = True,
    load_depth: bool = False,
) -> dict[str, Any]:
    """
    Load one image and all its annotations, with fixed names, shapes and units.

    Returns a dict:
        key           FrameKey(sequence, serial, frame)
        rgb           (480, 640, 3) uint8                  [if load_rgb]
        depth         (480, 640) float32, raw depth values  [if load_depth] (to check: mm)
        seg           (480, 640) uint8 segmentation mask
        hand_valid    bool, False when the hand is not annotated in this view
        mano_side     "right" | "left"
        joints_2d     (21, 2) float32 pixels
        joints_3d     (21, 3) float32 MILLIMETERS, camera frame
        mano_pose     (48,) float32 = 3 global rotation (axis-angle) + 45 PCA coefficients
        mano_trans    (3,) float32 METERS (as stored, input of the MANO layer)
        mano_betas    (10,) float32 subject shape
        K             (3, 3) float32 color intrinsics
        ycb_ids       (N,) int64 objects on the table (DexYCB ids, see YCB_CLASSES)
        obj_poses     (N, 3, 4) float32 [R | t] per object, t in MILLIMETERS
        grasp_ind     int, index in ycb_ids of the grasped object
        grasped_id    int, DexYCB id of the grasped object
        grasped_name  str, YCB model name of the grasped object
    """
    if not isinstance(key, FrameKey):
        key = FrameKey(*key)
    meta = load_meta(data_root, subject, key.sequence)
    paths = frame_paths(data_root, subject, key)
    labels = np.load(paths["labels"])

    joints_2d = labels["joint_2d"].reshape(NUM_JOINTS, 2).astype(np.float32)
    joints_3d_m = labels["joint_3d"].reshape(NUM_JOINTS, 3).astype(np.float32)
    pose_m = labels["pose_m"].reshape(-1).astype(np.float32)  # 51 = 48 pose + 3 translation
    # DexYCB marks views without a hand annotation with -1 everywhere
    hand_valid = bool(np.isfinite(joints_3d_m).all() and not np.all(joints_3d_m == -1))

    obj_poses = labels["pose_y"].astype(np.float32).copy()  # (N, 3, 4), t in meters
    obj_poses[:, :, 3] *= 1000.0

    ycb_ids = np.asarray(meta["ycb_ids"], dtype=np.int64)
    grasp_ind = int(meta["ycb_grasp_ind"])

    out: dict[str, Any] = {
        "key": key,
        "seg": labels["seg"],
        "hand_valid": hand_valid,
        "mano_side": meta["mano_sides"][0],
        "joints_2d": joints_2d,
        "joints_3d": joints_3d_m * 1000.0,
        "mano_pose": pose_m[:48],
        "mano_trans": pose_m[48:51],
        "mano_betas": load_mano_betas(data_root, meta["mano_calib"][0]),
        "K": load_intrinsics(data_root, key.serial),
        "ycb_ids": ycb_ids,
        "obj_poses": obj_poses,
        "grasp_ind": grasp_ind,
        "grasped_id": int(ycb_ids[grasp_ind]),
        "grasped_name": YCB_CLASSES.get(int(ycb_ids[grasp_ind]), "unknown"),
    }
    if load_rgb:
        out["rgb"] = np.asarray(Image.open(paths["color"]).convert("RGB"))
    if load_depth:
        out["depth"] = np.asarray(Image.open(paths["depth"]), dtype=np.float32)
    return out


def project_points(points_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(..., 3) camera-frame points (any unit) -> (..., 2) pixels with intrinsics K."""
    z = np.clip(points_3d[..., 2:3], 1e-6, None)
    uv = points_3d[..., :2] / z
    return uv * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
