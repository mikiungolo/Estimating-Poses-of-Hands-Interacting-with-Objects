"""Tests for HaMeRLoss (Task 2 fine-tuning): HaMeR paper Eq. 1-2 with the official weights."""
from __future__ import annotations

import math

import pytest
import torch
from omegaconf import OmegaConf

from src.models.losses import HaMeRLoss

TERMS = {"keypoints_3d", "keypoints_2d", "global_orient", "hand_pose", "betas", "keypoints_3d_abs"}


def _config(weights=None):
    return OmegaConf.create({"train": {"hamer": {"loss_weights": weights or {}}}})


def _rot_z(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _batch(B=4, n_visible=4):
    """Ground truth (DexYCBDataset batch fields) and a perfect prediction (PretrainedHaMeR fields)."""
    torch.manual_seed(0)
    batch = {
        "joints_3d": torch.randn(B, 21, 3) * 50.0 + torch.tensor([0.0, 0.0, 800.0]),   # mm
        "joints_2d": torch.rand(B, 21, 2) * 400.0,                                      # px
        "mano_rotmat": torch.eye(3).expand(B, 16, 3, 3).clone(),
        "mano_betas": torch.randn(B, 10) * 0.5,
        "crop_box": torch.tensor([300.0, 200.0, 256.0]).expand(B, 3).clone(),
        "hand_visible": torch.arange(B) < n_visible,
    }
    pred = {
        "joints_3d": batch["joints_3d"].clone().requires_grad_(True),
        "joints_2d": batch["joints_2d"].clone().requires_grad_(True),
        "global_orient": batch["mano_rotmat"][:, :1].clone().requires_grad_(True),
        "hand_pose": batch["mano_rotmat"][:, 1:].clone().requires_grad_(True),
        "betas": batch["mano_betas"].clone().requires_grad_(True),
    }
    return batch, pred


class TestHaMeRLoss:
    def test_keys_and_official_default_weights(self):
        loss_fn = HaMeRLoss(_config())
        assert loss_fn.weights == {"keypoints_3d": 0.05, "keypoints_2d": 0.01, "global_orient": 0.001,
                                   "hand_pose": 0.001, "betas": 0.0005, "keypoints_3d_abs": 0.0}
        batch, pred = _batch()
        out = loss_fn(pred, batch)
        assert set(out) == TERMS | {"loss"}

    def test_perfect_prediction_gives_zero(self):
        batch, pred = _batch()
        out = HaMeRLoss(_config())(pred, batch)
        assert all(float(out[k]) == pytest.approx(0.0, abs=1e-6) for k in TERMS | {"loss"})

    def test_keypoints_3d_is_root_relative_l1_in_meters(self):
        """A pure translation (5 mm on x) is not penalized by keypoints_3d (root-relative), only by
        keypoints_3d_abs: 21 joints x 0.005 m, L1 summed per sample."""
        batch, pred = _batch()
        pred["joints_3d"] = (batch["joints_3d"] + torch.tensor([5.0, 0.0, 0.0])).requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["keypoints_3d"]) == pytest.approx(0.0, abs=1e-6)
        assert float(out["keypoints_3d_abs"]) == pytest.approx(21 * 0.005, rel=1e-4)

    def test_keypoints_3d_detects_shape_error(self):
        batch, pred = _batch()
        moved = batch["joints_3d"].clone()
        moved[:, 8, 1] += 10.0                                     # index fingertip 10 mm off
        pred["joints_3d"] = moved.requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["keypoints_3d"]) == pytest.approx(0.010, rel=1e-4)

    def test_keypoints_2d_normalized_by_crop_side(self):
        """10 px on u for the 21 joints, crop side 256 -> 21 * 10 / 256 per sample."""
        batch, pred = _batch()
        pred["joints_2d"] = (batch["joints_2d"] + torch.tensor([10.0, 0.0])).requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["keypoints_2d"]) == pytest.approx(21 * 10 / 256, rel=1e-4)
        # same pixel error on a crop twice as big = half the loss (scale invariant)
        batch["crop_box"][:, 2] = 512.0
        assert float(HaMeRLoss(_config())(pred, batch)["keypoints_2d"]) == pytest.approx(21 * 10 / 512, rel=1e-4)

    def test_rotation_terms_mse_on_matrices(self):
        """||R(a) - I||_F^2 = 4 (1 - cos a): global_orient one matrix, hand_pose 15 matrices."""
        batch, pred = _batch()
        a = 0.1
        R = _rot_z(a)
        pred["global_orient"] = R.expand(4, 1, 3, 3).clone().requires_grad_(True)
        pred["hand_pose"] = R.expand(4, 15, 3, 3).clone().requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["global_orient"]) == pytest.approx(4 * (1 - math.cos(a)), rel=1e-4)
        assert float(out["hand_pose"]) == pytest.approx(15 * 4 * (1 - math.cos(a)), rel=1e-4)

    def test_betas_mse(self):
        batch, pred = _batch()
        pred["betas"] = (batch["mano_betas"] + 0.2).requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["betas"]) == pytest.approx(10 * 0.04, rel=1e-4)

    def test_hand_visible_mask(self):
        """Huge errors on the frames without a visible hand change nothing."""
        batch, pred = _batch(B=4, n_visible=2)
        ref = HaMeRLoss(_config())(pred, batch)
        for k in ("joints_3d", "joints_2d", "betas"):
            bad = pred[k].detach().clone()
            bad[2:] += 1000.0
            pred[k] = bad.requires_grad_(True)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["loss"]) == pytest.approx(float(ref["loss"]), abs=1e-6)

    def test_no_visible_hand_gives_zero_loss_with_backward(self):
        batch, pred = _batch(B=3, n_visible=0)
        out = HaMeRLoss(_config())(pred, batch)
        assert float(out["loss"]) == 0.0
        out["loss"].backward()                                     # must not raise

    def test_total_is_weighted_sum_and_config_overrides(self):
        batch, pred = _batch()
        pred["joints_3d"] = (batch["joints_3d"] * 1.1).requires_grad_(True)
        pred["joints_2d"] = (batch["joints_2d"] + 5.0).requires_grad_(True)
        pred["betas"] = (batch["mano_betas"] + 0.1).requires_grad_(True)
        weights = {"keypoints_3d": 1.0, "keypoints_2d": 2.0, "global_orient": 0.0, "hand_pose": 0.0,
                   "betas": 3.0, "keypoints_3d_abs": 0.5}
        loss_fn = HaMeRLoss(_config(weights))
        out = loss_fn(pred, batch)
        expected = sum(weights[k] * float(out[k]) for k in TERMS)
        assert float(out["loss"]) == pytest.approx(expected, rel=1e-5)

    def test_gradients_reach_every_supervised_output(self):
        batch, pred = _batch()
        for k in ("joints_3d", "joints_2d", "betas"):
            pred[k] = (pred[k].detach() + 1.0).requires_grad_(True)
        HaMeRLoss(_config({"keypoints_3d_abs": 0.1}))(pred, batch)["loss"].backward()
        assert all(pred[k].grad is not None and pred[k].grad.abs().sum() > 0
                   for k in ("joints_3d", "joints_2d", "betas"))
