"""
MANO hand model (Romero et al., 2017) in NumPy, configured exactly as in DexYCB.

Settings verified against the DexYCB annotations (subject-01: mean joint error
0.7 mm between these joints and labels['joint_3d']):
- pose: 3 global axis-angle + 45 PCA coefficients (multiplied by hands_components)
- flat_hand_mean = False: the mean hand pose (hands_mean) is added to the fingers
- betas: the 10 shape parameters of the subject (calibration/mano_<...>/mano.yml)
- trans: in METERS, added at the end (output in meters, x1000 for millimeters)
- 21 joints in DexYCB order: the 16 MANO joints + 5 fingertip vertices, reordered

The original MANO_*.pkl files contain `chumpy` objects (an old library that does not
install on recent Python): load_mano_params() reads them anyway, and
scripts/convert_mano.py saves a clean NumPy-only copy (MANO_*_clean.pkl).
"""
from __future__ import annotations

import contextlib
import pickle
import sys
import types
from functools import cache
from pathlib import Path

import numpy as np

NUM_VERTS = 778
NUM_MANO_JOINTS = 16

# Vertices used as fingertips: thumb, index, middle, ring, pinky (as in manopth/DexYCB)
FINGERTIP_VERTS = (745, 317, 444, 556, 673)
# [16 MANO joints + 5 tips] -> DexYCB order: wrist, then 4 joints per finger from base to tip
JOINT_REORDER = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)

JOINT_NAMES = (
    "wrist",
    "thumb_mcp", "thumb_pip", "thumb_dip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "little_mcp", "little_pip", "little_dip", "little_tip",
)
# Bones between the 21 joints, for drawing the hand skeleton
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

# Keys of the clean parameter dict
PARAM_KEYS = (
    "v_template", "shapedirs", "posedirs", "J_regressor", "weights",
    "parents", "faces", "hands_components", "hands_mean",
)


# ------------------------------------------------------------------------ loading
@contextlib.contextmanager
def _chumpy_stub():
    """Temporarily register fake `chumpy` modules so pickle can rebuild its objects."""

    class Ch:
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {"_state": state})

    class Select(Ch):
        pass

    names = ("chumpy", "chumpy.ch", "chumpy.reordering")
    saved = {n: sys.modules.get(n) for n in names}
    root, ch, reordering = (types.ModuleType(n) for n in names)
    ch.Ch, reordering.Select = Ch, Select
    sys.modules.update({"chumpy": root, "chumpy.ch": ch, "chumpy.reordering": reordering})
    try:
        yield
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def _to_numpy(value) -> np.ndarray:
    """Plain array from a numpy array, a scipy sparse matrix or a chumpy object."""
    if hasattr(value, "toarray"):  # scipy sparse
        return value.toarray()
    if isinstance(value, np.ndarray):
        return value
    state = getattr(value, "__dict__", {})
    if "idxs" in state and "a" in state:  # chumpy Select: a.x.ravel()[idxs]
        return _to_numpy(state["a"]).ravel()[state["idxs"]].reshape(state["preferred_shape"])
    if "x" in state:  # chumpy Ch
        return np.asarray(state["x"])
    return np.asarray(value)


def _clean_params(raw: dict) -> dict[str, np.ndarray]:
    return {
        "v_template": _to_numpy(raw["v_template"]).astype(np.float64),
        "shapedirs": _to_numpy(raw["shapedirs"]).astype(np.float64),      # (778, 3, 10)
        "posedirs": _to_numpy(raw["posedirs"]).astype(np.float64),        # (778, 3, 135)
        "J_regressor": _to_numpy(raw["J_regressor"]).astype(np.float64),  # (16, 778)
        "weights": _to_numpy(raw["weights"]).astype(np.float64),          # (778, 16)
        "parents": _to_numpy(raw["kintree_table"])[0].astype(np.int64),   # (16,), root = -1
        "faces": _to_numpy(raw["f"]).astype(np.int64),                    # (1538, 3)
        "hands_components": _to_numpy(raw["hands_components"]).astype(np.float64),  # (45, 45)
        "hands_mean": _to_numpy(raw["hands_mean"]).astype(np.float64),    # (45,)
    }


@cache
def _load_cached(path: str) -> dict[str, np.ndarray]:
    with _chumpy_stub(), Path(path).open("rb") as f:
        raw = pickle.load(f, encoding="latin1")
    params = raw if set(PARAM_KEYS) <= set(raw) else _clean_params(raw)
    params = {k: np.asarray(params[k]) for k in PARAM_KEYS}
    params["parents"] = params["parents"].astype(np.int64)
    params["parents"][0] = -1
    return params


def load_mano_params(path: str | Path) -> dict[str, np.ndarray]:
    """MANO parameters as plain NumPy arrays, from an original or a clean .pkl file."""
    return {k: v.copy() for k, v in _load_cached(str(path)).items()}


def mano_file(mano_dir: str | Path, side: str = "right", clean: bool = True) -> Path:
    """Path of the MANO model for a hand side; prefers the clean copy when it exists."""
    base = Path(mano_dir) / f"MANO_{side.upper()}"
    clean_path = base.with_name(base.name + "_clean.pkl")
    return clean_path if clean and clean_path.exists() else base.with_suffix(".pkl")


def save_clean_params(src: str | Path, dst: str | Path) -> Path:
    """Save a NumPy-only copy of a MANO .pkl (no chumpy needed to read it back)."""
    params = load_mano_params(src)
    dst = Path(dst)
    with dst.open("wb") as f:
        pickle.dump(params, f, protocol=4)
    return dst


# ------------------------------------------------------------------------ forward
def axis_angle_to_matrix_np(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues formula: (..., 3) axis-angle -> (..., 3, 3) rotation matrices."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    axis = rotvec / np.maximum(angle, 1e-8)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(x)
    K = np.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], axis=-1)
    K = K.reshape(rotvec.shape[:-1] + (3, 3))
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def dexycb_full_pose(
    params: dict[str, np.ndarray], pose: np.ndarray, flat_hand_mean: bool = False
) -> np.ndarray:
    """
    DexYCB pose -> axis-angle rotations of the 16 MANO joints.

    pose: (48,) or (B, 48) = 3 global axis-angle + 45 PCA coefficients.
    Returns (16, 3) or (B, 16, 3): global rotation, then the 15 finger joints, with the
    PCA coefficients decoded (hands_components) and, as in DexYCB, the mean pose added.
    """
    pose = np.asarray(pose, dtype=np.float64)
    single = pose.ndim == 1
    pose = np.atleast_2d(pose)
    finger_pose = pose[:, 3:] @ params["hands_components"]
    if not flat_hand_mean:
        finger_pose = finger_pose + params["hands_mean"]
    full = np.concatenate([pose[:, :3], finger_pose], axis=1).reshape(-1, 16, 3)
    return full[0] if single else full


def dexycb_pose_to_rotmat(params: dict[str, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """
    DexYCB pose (48,) / (B, 48) -> rotation matrices (16, 3, 3) / (B, 16, 3, 3).

    Same format as the MANO output of HaMeR: index 0 = global_orient, 1-15 = hand_pose.
    `params` must be the MANO model of the same hand side (right / left).
    """
    return axis_angle_to_matrix_np(dexycb_full_pose(params, pose))


def mano_forward_np(
    params: dict[str, np.ndarray],
    pose: np.ndarray,
    betas: np.ndarray,
    trans: np.ndarray | None = None,
    flat_hand_mean: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    MANO forward pass, DexYCB settings.

    Args:
        params: from load_mano_params()
        pose: (48,) or (B, 48) = 3 global axis-angle + 45 PCA coefficients
        betas: (10,) or (B, 10) shape parameters
        trans: (3,) or (B, 3) translation in METERS (None = no translation)
        flat_hand_mean: keep False for DexYCB (the mean pose is added)

    Returns:
        verts (778, 3) / (B, 778, 3) and joints (21, 3) / (B, 21, 3), in METERS,
        joints in DexYCB order (see JOINT_NAMES).
    """
    pose = np.asarray(pose, dtype=np.float64)
    single = pose.ndim == 1
    pose = np.atleast_2d(pose)
    B = pose.shape[0]
    betas = np.broadcast_to(np.atleast_2d(np.asarray(betas, dtype=np.float64)), (B, 10))
    trans = np.zeros((B, 3)) if trans is None else np.broadcast_to(
        np.atleast_2d(np.asarray(trans, dtype=np.float64)), (B, 3)
    )

    # PCA coefficients -> 15 joint rotations (axis-angle), plus the global rotation
    full_pose = dexycb_full_pose(params, pose, flat_hand_mean)          # (B, 16, 3)

    # 1. shape: template + shape blendshapes, then joint locations at rest
    v_shaped = params["v_template"] + np.einsum("vck,bk->bvc", params["shapedirs"], betas)
    J = np.einsum("jv,bvc->bjc", params["J_regressor"], v_shaped)

    # 2. pose blendshapes (corrective offsets that depend on the joint rotations)
    R = axis_angle_to_matrix_np(full_pose)                     # (B, 16, 3, 3)
    pose_feature = (R[:, 1:] - np.eye(3)).reshape(B, -1)        # (B, 135)
    v_posed = v_shaped + np.einsum("vcp,bp->bvc", params["posedirs"], pose_feature)

    # 3. kinematic chain: global transform of every joint
    parents = params["parents"]
    G = np.zeros((B, 16, 4, 4))
    for i in range(16):
        local = np.tile(np.eye(4), (B, 1, 1))
        local[:, :3, :3] = R[:, i]
        local[:, :3, 3] = J[:, i] if i == 0 else J[:, i] - J[:, parents[i]]
        G[:, i] = local if i == 0 else G[:, parents[i]] @ local
    joints16 = G[:, :, :3, 3].copy()

    # 4. linear blend skinning
    G_rel = G.copy()
    G_rel[:, :, :3, 3] -= np.einsum("bjcd,bjd->bjc", G[:, :, :3, :3], J)
    T = np.einsum("vj,bjcd->bvcd", params["weights"], G_rel)
    verts = np.einsum("bvcd,bvd->bvc", T[..., :3, :3], v_posed) + T[..., :3, 3]

    # 5. 21 joints in DexYCB order, then global translation
    joints = np.concatenate([joints16, verts[:, list(FINGERTIP_VERTS)]], axis=1)
    joints = joints[:, list(JOINT_REORDER)]
    verts = verts + trans[:, None]
    joints = joints + trans[:, None]
    return (verts[0], joints[0]) if single else (verts, joints)


def mano_from_sample(params: dict[str, np.ndarray], sample: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Hand mesh of a load_frame() sample, in MILLIMETERS in the camera frame
    (same units as sample['joints_3d']). Returns (verts (778, 3), joints (21, 3)).
    """
    verts, joints = mano_forward_np(
        params, sample["mano_pose"], sample["mano_betas"], sample["mano_trans"]
    )
    return verts * 1000.0, joints * 1000.0
