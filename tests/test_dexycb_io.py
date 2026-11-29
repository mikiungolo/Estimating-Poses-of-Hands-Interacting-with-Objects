"""
Tests for src/data/dexycb_io.py on a tiny fake DexYCB folder (no real data needed).
"""
import numpy as np
import pytest
from PIL import Image

from src.data.dexycb_io import (
    FrameKey,
    build_index,
    list_sequences,
    load_frame,
    load_intrinsics,
    load_mano_betas,
    project_points,
)

SUBJECT = "20200709-subject-01"
SEQ = "20200709_141754"
SERIALS = ["836212060125", "839512060362"]
FX, FY, CX, CY = 616.64, 616.26, 308.55, 248.52


@pytest.fixture
def data_root(tmp_path):
    """Fake data_root: 1 sequence, 2 cameras, 3 frames, calibration with python/tuple tags."""
    calib = tmp_path / "calibration"
    (calib / "intrinsics").mkdir(parents=True)
    for s in SERIALS:
        (calib / "intrinsics" / f"{s}_640x480.yml").write_text(
            f"color:\n  fx: {FX}\n  fy: {FY}\n  ppx: {CX}\n  ppy: {CY}\n"
            "extrinsics: !!python/tuple\n" + "".join("- 0.0\n" for _ in range(12))
        )
    (calib / "mano_20200709_140042_subject-01_right").mkdir()
    (calib / "mano_20200709_140042_subject-01_right" / "mano.yml").write_text(
        "betas:\n" + "".join(f"- {0.1 * i}\n" for i in range(10))
    )

    seq_dir = tmp_path / SUBJECT / SEQ
    seq_dir.mkdir(parents=True)
    (seq_dir / "meta.yml").write_text(
        "serials:\n" + "".join(f"  - '{s}'\n" for s in SERIALS)
        + "num_frames: 3\nextrinsics: '20200702_151821'\n"
        "ycb_ids: [1, 5, 6, 15]\nycb_grasp_ind: 0\n"
        "mano_sides:\n  - 'right'\nmano_calib:\n  - '20200709_140042_subject-01_right'\n"
    )

    rng = np.random.default_rng(0)
    for s in SERIALS:
        cam = seq_dir / s
        cam.mkdir()
        for f in range(3):
            joint_3d = rng.uniform([-0.1, -0.1, 0.7], [0.1, 0.2, 1.0], size=(1, 21, 3))
            uv = joint_3d[..., :2] / joint_3d[..., 2:] * [FX, FY] + [CX, CY]
            pose_y = np.tile(np.hstack([np.eye(3), [[0.1], [0.2], [0.9]]]), (4, 1, 1))
            np.savez(
                cam / f"labels_{f:06d}.npz",
                seg=np.zeros((480, 640), np.uint8),
                pose_y=pose_y.astype(np.float32),
                pose_m=np.arange(51, dtype=np.float32)[None] / 100,
                joint_3d=joint_3d.astype(np.float32),
                joint_2d=uv.astype(np.float32),
            )
            Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(cam / f"color_{f:06d}.jpg")
    return tmp_path


def test_index(data_root):
    assert list_sequences(data_root, SUBJECT) == [SEQ]
    index = build_index(data_root, SUBJECT)
    assert len(index) == 2 * 3
    assert index[0] == FrameKey(SEQ, SERIALS[0], 0)
    assert len(build_index(data_root, SUBJECT, serials=[SERIALS[1]])) == 3


def test_calibration_with_python_tuple(data_root):
    K = load_intrinsics(data_root, SERIALS[0])
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(FX) and K[1, 2] == pytest.approx(CY)
    assert load_mano_betas(data_root, "20200709_140042_subject-01_right").shape == (10,)


def test_load_frame_shapes_and_units(data_root):
    s = load_frame(data_root, SUBJECT, FrameKey(SEQ, SERIALS[0], 1))
    assert s["rgb"].shape == (480, 640, 3) and s["rgb"].dtype == np.uint8
    assert s["joints_2d"].shape == (21, 2)
    assert s["joints_3d"].shape == (21, 3)
    assert 700 <= s["joints_3d"][:, 2].min() <= 1000  # millimeters
    assert s["mano_pose"].shape == (48,) and s["mano_trans"].shape == (3,)
    assert s["mano_betas"].shape == (10,)
    assert s["obj_poses"].shape == (4, 3, 4)
    assert s["obj_poses"][0, 2, 3] == pytest.approx(900.0)  # translation in mm
    assert s["grasped_id"] == 1 and s["grasped_name"] == "002_master_chef_can"
    assert s["hand_valid"] and s["mano_side"] == "right"


def test_projection_matches_joints_2d(data_root):
    s = load_frame(data_root, SUBJECT, FrameKey(SEQ, SERIALS[1], 2), load_rgb=False)
    err = np.linalg.norm(project_points(s["joints_3d"], s["K"]) - s["joints_2d"], axis=-1)
    assert err.max() < 1e-2
