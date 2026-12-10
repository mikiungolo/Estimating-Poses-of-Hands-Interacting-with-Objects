"""
Tests for the MANO model (src/utils/mano.py).

The tests that need the MANO file look for it in $MANO_DIR, then in the project
folder on Google Drive; they are skipped if it is not there.
"""
import os

import numpy as np
import pytest

from src.utils.mano import (
    FINGERTIP_VERTS,
    JOINT_NAMES,
    JOINT_REORDER,
    SKELETON,
    axis_angle_to_matrix_np,
    dexycb_pose_to_rotmat,
    load_mano_params,
    mano_file,
    mano_forward_np,
)

MANO_DIRS = [os.environ.get("MANO_DIR", ""), "/content/drive/MyDrive/HOI_Project/mano"]

# Real DexYCB annotation: subject-01, sequence 20200709_141754, camera 836212060125,
# frame 40 (values rounded to 3 decimals). joint_3d in meters.
POSE_M = np.array([
    0.44, -0.966, 2.117, 0.757, -0.26, -0.413, 0.17, -0.151, 0.44, 0.885, 0.134, 1.0, 0.174,
    -1.069, -0.19, 0.718, 0.79, -1.155, 0.07, -0.542, -1.716, 0.628, 0.967, -0.166, -0.014,
    -0.709, -0.237, 0.567, -0.089, 0.016, 0.143, 0.156, 0.191, 0.295, 0.167, -0.328, -0.337,
    0.003, -0.231, -0.304, -0.372, -0.096, -0.077, 0.264, -0.017, 0.094, -0.09, 0.083,
    -0.171, 0.166, 0.887,
])
BETAS = np.array([
    0.6993994116783142, -0.16909725964069366, -0.8955091834068298, -0.09764610230922699,
    0.07754238694906235, 0.336286723613739, -0.05547792464494705, 0.5248727798461914,
    -0.38668063282966614, -0.00133091164752841,
])
JOINT_3D = np.array([
    [-0.078, 0.173, 0.893], [-0.051, 0.148, 0.903], [-0.022, 0.145, 0.91],
    [0.003, 0.138, 0.913], [0.036, 0.146, 0.915], [-0.018, 0.118, 0.86],
    [-0.004, 0.103, 0.835], [0.015, 0.101, 0.824], [0.037, 0.097, 0.817],
    [-0.016, 0.131, 0.84], [0.004, 0.124, 0.817], [0.026, 0.126, 0.812],
    [0.052, 0.129, 0.807], [-0.022, 0.154, 0.834], [-0.0, 0.146, 0.818],
    [0.023, 0.149, 0.811], [0.045, 0.147, 0.803], [-0.027, 0.174, 0.833],
    [-0.011, 0.172, 0.821], [0.007, 0.173, 0.814], [0.024, 0.171, 0.804],
])


def _mano_path(side="right"):
    for d in MANO_DIRS:
        if d:
            p = mano_file(d, side)
            if p.exists():
                return p
    pytest.skip("MANO model not found (set MANO_DIR or upload it to Drive)")


def test_constants():
    assert len(JOINT_NAMES) == 21
    assert sorted(JOINT_REORDER) == list(range(21))
    assert len(FINGERTIP_VERTS) == 5
    assert len(SKELETON) == 20


def test_axis_angle_is_rotation():
    R = axis_angle_to_matrix_np(np.random.default_rng(0).normal(size=(10, 3)))
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-10)
    assert np.allclose(np.linalg.det(R), 1.0)
    assert np.allclose(axis_angle_to_matrix_np(np.zeros(3)), np.eye(3))


def test_mano_matches_dexycb_annotation():
    """DexYCB settings: MANO joints = labels['joint_3d'] (only rounding error left)."""
    params = load_mano_params(_mano_path("right"))
    verts, joints = mano_forward_np(params, POSE_M[:48], BETAS, POSE_M[48:])
    assert verts.shape == (778, 3) and joints.shape == (21, 3)
    err_mm = np.linalg.norm(joints - JOINT_3D, axis=1) * 1000
    assert err_mm.mean() < 1.5, f"mean joint error {err_mm.mean():.2f} mm"


def test_flat_hand_mean_would_be_wrong():
    """Guard against the most common mistake: flat_hand_mean=True gives a wrong hand."""
    params = load_mano_params(_mano_path("right"))
    _, joints = mano_forward_np(params, POSE_M[:48], BETAS, POSE_M[48:], flat_hand_mean=True)
    assert (np.linalg.norm(joints - JOINT_3D, axis=1) * 1000).mean() > 10


def test_left_hand_is_mirrored():
    _, right = mano_forward_np(load_mano_params(_mano_path("right")), np.zeros(48), np.zeros(10))
    _, left = mano_forward_np(load_mano_params(_mano_path("left")), np.zeros(48), np.zeros(10))
    assert np.sign(right[4, 0] - right[0, 0]) == -np.sign(left[4, 0] - left[0, 0])


def test_dexycb_pose_to_rotmat_decodes_pca_and_mean():
    """Synthetic MANO parameters: identity PCA basis, known mean pose (no MANO file needed)."""
    rng = np.random.default_rng(0)
    params = {"hands_components": np.eye(45), "hands_mean": rng.normal(0, 0.1, 45)}
    pose = rng.normal(0, 0.3, (2, 48))
    R = dexycb_pose_to_rotmat(params, pose)
    assert R.shape == (2, 16, 3, 3)
    expected = np.concatenate([pose[:, :3], pose[:, 3:] + params["hands_mean"]], 1).reshape(2, 16, 3)
    assert np.allclose(R, axis_angle_to_matrix_np(expected))
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-10)   # rotations
    assert dexycb_pose_to_rotmat(params, pose[0]).shape == (16, 3, 3)
