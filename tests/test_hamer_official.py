"""
Tests for the HaMeR -> DexYCB conversions of src/models/hamer/official.py
(no HaMeR weights needed: only the geometry).
"""
import math

import torch

from src.models.hamer.official import crop_cam_to_camera, mirror_points, mirror_rotations

F_CROP, S = 5000.0, 256  # HaMeR crop camera: focal length and crop size


def _rot(axis: str, a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    m = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return torch.tensor(m, dtype=torch.float64)


def test_hand_centre_lands_on_the_same_pixel_and_scale():
    """The hand placed with crop_cam_to_camera in the real camera must look like HaMeR's crop
    camera shows it: same pixel for the hand centre, same size in pixels."""
    torch.manual_seed(0)
    B = 5
    K = torch.zeros(B, 3, 3, dtype=torch.float64)
    K[:, 0, 0], K[:, 1, 1] = 616.6, 616.3
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = 308.6, 248.5, 1.0
    box = torch.stack([torch.rand(B) * 400 + 100, torch.rand(B) * 300 + 80, torch.rand(B) * 200 + 120], -1).double()
    cam = torch.stack([torch.rand(B) * 2 + 4, torch.randn(B) * 0.01, torch.randn(B) * 0.01], -1).double()

    T = crop_cam_to_camera(cam, box, K)

    # HaMeR: hand centre at (tx, ty, tz_crop) seen by the crop camera, crop pixel -> image pixel
    tz_crop = 2 * F_CROP / (S * cam[:, 0])
    u_crop = S / 2 + F_CROP * cam[:, 1] / tz_crop
    v_crop = S / 2 + F_CROP * cam[:, 2] / tz_crop
    u_img = box[:, 0] + (u_crop - S / 2) * box[:, 2] / S
    v_img = box[:, 1] + (v_crop - S / 2) * box[:, 2] / S
    # real camera
    u = K[:, 0, 0] * T[:, 0] / T[:, 2] + K[:, 0, 2]
    v = K[:, 1, 1] * T[:, 1] / T[:, 2] + K[:, 1, 2]
    assert torch.allclose(u, u_img, atol=1e-6)
    # vertical: exact up to fy / fx (the depth uses fx; DexYCB cameras have fx != fy by ~0.05%)
    assert torch.allclose(v, v_img, atol=1e-2)

    # a 10 cm object at the hand: same size in pixels in both cameras
    size_crop_px = F_CROP * 0.1 / tz_crop * box[:, 2] / S
    size_real_px = K[:, 0, 0] * 0.1 / T[:, 2]
    assert torch.allclose(size_real_px, size_crop_px, rtol=1e-6)


def test_bigger_crop_means_hand_closer():
    K = torch.tensor([[[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]]]).repeat(2, 1, 1)
    cam = torch.tensor([[5.0, 0, 0], [5.0, 0, 0]])
    box = torch.tensor([[320.0, 240, 100], [320.0, 240, 200]])
    T = crop_cam_to_camera(cam, box, K)
    assert T[1, 2] < T[0, 2]
    assert torch.allclose(T[:, :2], torch.zeros(2, 2))   # crop at the principal point, centred hand


def test_mirroring_points_and_rotations_is_consistent():
    """Mirroring a rotated hand = rotating the mirrored hand with M R M; right hands untouched."""
    torch.manual_seed(1)
    R = (_rot("z", 0.7) @ _rot("x", -0.4) @ _rot("y", 1.1)).float()
    rots = R.expand(2, 16, 3, 3).clone()
    pts = torch.randn(2, 21, 3)
    is_right = torch.tensor([True, False])

    rotated = pts @ R.T                                        # R p
    mirrored_rot = mirror_rotations(rots, is_right)
    lhs = mirror_points(rotated, is_right)                     # M (R p)
    rhs = mirror_points(pts, is_right) @ mirrored_rot[:, 0].transpose(1, 2)   # (M R M)(M p)
    assert torch.allclose(lhs, rhs, atol=1e-5)

    assert torch.equal(mirrored_rot[0], rots[0]) and torch.equal(mirror_points(pts, is_right)[0], pts[0])
    assert torch.allclose(torch.linalg.det(mirrored_rot[1]), torch.ones(16), atol=1e-5)    # still rotations
    assert torch.allclose(mirror_rotations(mirrored_rot, is_right), rots, atol=1e-6)       # involution


def test_dexycb_conversion_stays_float32_under_autocast():
    """Training uses mixed precision: the conversion to the DexYCB camera must still run in
    float32 (K @ X in millimetres overflows float16) and give the same result as without autocast."""
    from src.models.hamer.official import PretrainedHaMeR

    torch.manual_seed(0)
    B = 4
    K = torch.zeros(B, 3, 3)
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = 616.6, 616.3, 308.6, 248.5, 1.0
    out = {"pred_keypoints_3d": torch.randn(B, 21, 3) * 0.05, "pred_vertices": torch.randn(B, 778, 3) * 0.05,
           "pred_cam": torch.stack([torch.rand(B) + 4, torch.randn(B) * 0.01, torch.randn(B) * 0.01], -1),
           "pred_mano_params": {"global_orient": torch.eye(3).expand(B, 1, 3, 3), "betas": torch.zeros(B, 10),
                                "hand_pose": torch.eye(3).expand(B, 15, 3, 3)}}
    batch = {"camera_intrinsics": K, "crop_box": torch.tensor([300.0, 240.0, 200.0]).expand(B, 3)}
    is_right = torch.tensor([True, False, True, False])

    ref = PretrainedHaMeR._to_dexycb(None, out, batch, is_right)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        model = PretrainedHaMeR.__new__(PretrainedHaMeR)
        with torch.autocast(device_type="cpu", enabled=False):
            res = PretrainedHaMeR._to_dexycb(model, out, batch, is_right)
    for k in ("joints_3d", "joints_2d", "vertices"):
        assert res[k].dtype == torch.float32 and torch.isfinite(res[k]).all()
        assert torch.allclose(res[k], ref[k])
