"""Tests for HaMeRLoss (Task 2 fine-tuning)."""
from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from src.models.losses import HaMeRLoss


def _make_config():
    """Minimal config with loss_weights for HaMeRLoss."""
    return OmegaConf.create({
        "train": {
            "hamer": {
                "loss_weights": {
                    "l3d_abs": 1.0,
                    "l3d_rel": 1.0,
                    "l2d": 1.0,
                    "lmano_rot": 1.0,
                    "lmano_betas": 1.0,
                    "lmano_betas_reg": 0.1,
                }
            }
        }
    })


def _make_batch_and_pred(B=4, hand_visible_ratio=0.75, requires_grad=True):
    """Create synthetic batch and prediction with known offsets."""
    torch.manual_seed(42)

    # Ground truth
    gt_j3d = torch.randn(B, 21, 3) * 50.0          # mm
    gt_j2d = torch.randn(B, 21, 2) * 100.0         # pixels
    gt_rotmat = torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 16, 1, 1)  # identity rotations
    gt_betas = torch.randn(B, 10) * 0.5            # shape params

    # hand_visible mask
    n_vis = int(B * hand_visible_ratio)
    hand_visible = torch.zeros(B, dtype=torch.bool)
    hand_visible[:n_vis] = True

    # Predictions with known offsets
    # Translation offset of +5mm on x for visible samples
    pred_j3d = gt_j3d.clone()
    pred_j3d[:n_vis, :, 0] += 5.0

    # 2D projection offset of +10px on u for visible samples
    pred_j2d = gt_j2d.clone()
    pred_j2d[:n_vis, :, 0] += 10.0

    # Rotation: add small rotation to visible samples (det remains 1)
    pred_rotmat = gt_rotmat.clone()
    # Apply small rotation around z-axis (0.1 rad) to visible
    c, s = torch.cos(torch.tensor(0.1)), torch.sin(torch.tensor(0.1))
    rot_z = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)
    pred_rotmat[:n_vis] = pred_rotmat[:n_vis] @ rot_z

    # Betas offset
    pred_betas = gt_betas.clone()
    pred_betas[:n_vis, 0] += 0.2

    batch = {
        "joints_3d": gt_j3d,
        "joints_2d": gt_j2d,
        "mano_rotmat": gt_rotmat,
        "mano_betas": gt_betas,
        "hand_visible": hand_visible,
        "crop_box": torch.tensor([[200, 200, 256]] * B, dtype=torch.float32),  # side=256
    }

    pred = {
        "joints_3d": pred_j3d,
        "joints_2d": pred_j2d,
        "global_orient": pred_rotmat[:, 0:1],    # (B, 1, 3, 3)
        "hand_pose": pred_rotmat[:, 1:],         # (B, 15, 3, 3)
        "betas": pred_betas,
    }

    if requires_grad:
        for k, v in pred.items():
            if isinstance(v, torch.Tensor):
                pred[k] = v.requires_grad_(True)

    return pred, batch, n_vis


class TestHaMeRLoss:
    """Unit tests for HaMeRLoss components."""

    def test_loss_structure_and_keys(self):
        """Loss returns dict with all required keys."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, _ = _make_batch_and_pred(B=2, hand_visible_ratio=1.0)

        out = loss_fn(pred, batch)

        assert set(out.keys()) == {"loss", "l3d_abs", "l3d_rel", "l2d", "lmano_rot", "lmano_betas", "lmano_betas_reg"}
        assert out["loss"].requires_grad  # scalar for backward
        for k in ["l3d_abs", "l3d_rel", "l2d", "lmano_rot", "lmano_betas", "lmano_betas_reg"]:
            assert not out[k].requires_grad  # detached for logging

    def test_l3d_abs_captures_translation_offset(self):
        """L3D_abs should detect the +5mm translation on x for visible samples."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, n_vis = _make_batch_and_pred(B=4, hand_visible_ratio=0.5)

        out = loss_fn(pred, batch)

        # Expected MSE: only n_vis samples have +5mm offset on x
        # MSE = (n_vis * 21 * 5^2) / (n_vis * 21 * 3) = 25/3 ≈ 8.33
        expected_l3d_abs = 25.0 / 3.0
        assert out["l3d_abs"].item() == pytest.approx(expected_l3d_abs, rel=1e-3)

    def test_l3d_rel_zero_for_pure_translation(self):
        """L3D_rel should be zero when pred and GT differ only by global translation."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, n_vis = _make_batch_and_pred(B=4, hand_visible_ratio=0.5)

        out = loss_fn(pred, batch)

        # Root-relative subtracts wrist (joint 0), so pure translation -> zero
        assert out["l3d_rel"].item() == pytest.approx(0.0, abs=1e-5)

    def test_l2d_normalized_by_crop_side(self):
        """L2D uses crop_box side for normalization (scale invariant)."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, n_vis = _make_batch_and_pred(B=4, hand_visible_ratio=0.5)

        out = loss_fn(pred, batch)

        # offset = 10px, crop_side = 256, normalized = 10/256
        # MSE = (n_vis * 21 * (10/256)^2) / (n_vis * 21 * 2) = (100/65536) / 2 ≈ 0.000763
        expected = (10.0 / 256.0) ** 2 / 2.0
        assert out["l2d"].item() == pytest.approx(expected, rel=1e-3)

    def test_lmano_rot_zero_for_identical_rotations(self):
        """LMANO_rot should be zero when predicted rotations match GT exactly."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)

        # Create batch with perfect rotation match
        B = 3
        gt_rotmat = torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 16, 1, 1)
        pred_rotmat = gt_rotmat.clone()

        pred = {
            "global_orient": pred_rotmat[:, 0:1],
            "hand_pose": pred_rotmat[:, 1:],
            "joints_3d": torch.zeros(B, 21, 3),
            "joints_2d": torch.zeros(B, 21, 2),
            "betas": torch.zeros(B, 10),
        }
        batch = {
            "joints_3d": torch.zeros(B, 21, 3),
            "joints_2d": torch.zeros(B, 21, 2),
            "mano_rotmat": gt_rotmat,
            "mano_betas": torch.zeros(B, 10),
            "hand_visible": torch.ones(B, dtype=torch.bool),
            "crop_box": torch.tensor([[200, 200, 256]] * B, dtype=torch.float32),
        }

        out = loss_fn(pred, batch)
        assert out["lmano_rot"].item() == pytest.approx(0.0, abs=1e-6)

    def test_lmano_rot_detects_rotation_difference(self):
        """LMANO_rot should be > 0 when rotations differ."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, n_vis = _make_batch_and_pred(B=4, hand_visible_ratio=0.5)

        out = loss_fn(pred, batch)

        # We applied 0.1 rad rotation to visible samples
        assert out["lmano_rot"].item() > 0.0

    def test_lmano_betas_and_reg(self):
        """LMANO_betas captures betas offset, reg keeps betas near zero."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)
        pred, batch, n_vis = _make_batch_and_pred(B=4, hand_visible_ratio=0.5)

        out = loss_fn(pred, batch)

        # betas offset of 0.2 on first component for visible
        # MSE = (n_vis * 0.2^2) / (n_vis * 10) = 0.04/10 = 0.004
        expected_betas = 0.04 / 10.0
        assert out["lmano_betas"].item() == pytest.approx(expected_betas, rel=1e-3)

        # reg = mean(pred_betas^2) over visible samples
        # pred_betas has offset 0.2 on first comp, rest random ~N(0,0.5)
        assert out["lmano_betas_reg"].item() > 0.0

    def test_hand_visible_mask_excludes_invisible_frames(self):
        """Frames with hand_visible=False must not contribute to loss."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)

        B = 4
        n_vis = 2
        hand_visible = torch.tensor([True, True, False, False])

        # Large errors on invisible frames
        pred = {
            "joints_3d": torch.zeros(B, 21, 3),
            "joints_2d": torch.zeros(B, 21, 2),
            "global_orient": torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1),
            "hand_pose": torch.eye(3).unsqueeze(0).repeat(B, 15, 1, 1),
            "betas": torch.zeros(B, 10),
        }
        pred["joints_3d"][2:] = 1000.0  # huge error on invisible
        pred["joints_2d"][2:] = 1000.0

        batch = {
            "joints_3d": torch.zeros(B, 21, 3),
            "joints_2d": torch.zeros(B, 21, 2),
            "mano_rotmat": torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 16, 1, 1),
            "mano_betas": torch.zeros(B, 10),
            "hand_visible": hand_visible,
            "crop_box": torch.tensor([[200, 200, 256]] * B, dtype=torch.float32),
        }

        out = loss_fn(pred, batch)

        # Only visible frames (first 2) have zero error -> all losses should be zero
        assert out["l3d_abs"].item() == pytest.approx(0.0, abs=1e-5)
        assert out["l3d_rel"].item() == pytest.approx(0.0, abs=1e-5)
        assert out["l2d"].item() == pytest.approx(0.0, abs=1e-5)
        assert out["lmano_rot"].item() == pytest.approx(0.0, abs=1e-5)
        assert out["lmano_betas"].item() == pytest.approx(0.0, abs=1e-5)

    def test_all_invisible_batch_returns_zero_loss(self):
        """When no frame has hand_visible=True, loss returns zero tensor with grad."""
        config = _make_config()
        loss_fn = HaMeRLoss(config)

        B = 2
        pred = {
            "joints_3d": torch.randn(B, 21, 3) * 100.0,
            "joints_2d": torch.randn(B, 21, 2) * 100.0,
            "global_orient": torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1),
            "hand_pose": torch.eye(3).unsqueeze(0).repeat(B, 15, 1, 1),
            "betas": torch.randn(B, 10),
        }
        batch = {
            "joints_3d": torch.randn(B, 21, 3) * 100.0,
            "joints_2d": torch.randn(B, 21, 2) * 100.0,
            "mano_rotmat": torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(B, 16, 1, 1),
            "mano_betas": torch.randn(B, 10),
            "hand_visible": torch.zeros(B, dtype=torch.bool),  # ALL False
            "crop_box": torch.tensor([[200, 200, 256]] * B, dtype=torch.float32),
        }

        out = loss_fn(pred, batch)

        assert out["loss"].item() == 0.0
        assert out["loss"].requires_grad  # must be differentiable for backward()

    def test_loss_weights_affect_total(self):
        """Changing loss_weights should change total loss proportionally."""
        config1 = _make_config()
        config2 = OmegaConf.create({
            "train": {
                "hamer": {
                    "loss_weights": {
                        "l3d_abs": 2.0,   # doubled
                        "l3d_rel": 1.0,
                        "l2d": 1.0,
                        "lmano_rot": 1.0,
                        "lmano_betas": 1.0,
                        "lmano_betas_reg": 0.1,
                    }
                }
            }
        })

        loss_fn1 = HaMeRLoss(config1)
        loss_fn2 = HaMeRLoss(config2)
        pred, batch, _ = _make_batch_and_pred(B=2, hand_visible_ratio=1.0)

        out1 = loss_fn1(pred, batch)
        out2 = loss_fn2(pred, batch)

        # l3d_abs doubled -> total should increase
        assert out2["loss"].item() > out1["loss"].item()
        # The difference should be exactly the extra l3d_abs contribution
        extra = out2["loss"].item() - out1["loss"].item()
        expected_extra = out1["l3d_abs"].item()  # because weight went from 1.0 to 2.0
        assert extra == pytest.approx(expected_extra, rel=1e-3)