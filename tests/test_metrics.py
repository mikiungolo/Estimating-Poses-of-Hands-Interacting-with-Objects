"""Tests for hand evaluation metrics (Contract 3)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.metrics import (
    HAND_METRIC_KEYS,
    EXTRA_AUC_KEYS,
    compute_auc,
    compute_mpjpe,
    compute_mpvpe,
    compute_pa_mpjpe,
    compute_pa_mpvpe,
    compute_rrj,
    compute_rrv,
    evaluate_hand_metrics,
    hand_errors,
    summarize,
)


def _rotation_matrix_z(angle_rad: float) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)


def _rotation_matrix_x(angle_rad: float) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float32)


class TestMetrics:
    """Unit tests for individual hand metrics."""

    def test_perfect_predictions_are_zero(self):
        torch.manual_seed(0)
        joints = torch.randn(4, 21, 3) * 50.0
        verts = torch.randn(4, 778, 3) * 50.0

        assert compute_mpjpe(joints, joints) == pytest.approx(0.0, abs=1e-5)
        assert compute_rrj(joints, joints) == pytest.approx(0.0, abs=1e-5)
        assert compute_pa_mpjpe(joints, joints) == pytest.approx(0.0, abs=1e-4)
        assert compute_mpvpe(verts, verts) == pytest.approx(0.0, abs=1e-5)
        assert compute_rrv(verts, verts, joints[:, 0, :], joints[:, 0, :]) == pytest.approx(0.0, abs=1e-5)
        assert compute_pa_mpvpe(verts, verts) == pytest.approx(0.0, abs=1e-4)

    def test_pure_translation_zeroes_rrj_and_rrv(self):
        """Known translation: MPJPE/MPVPE == ||t||, RRJ/RRV == 0, PAJ/PAV == 0."""
        torch.manual_seed(1)
        gt_j = torch.randn(3, 21, 3) * 40.0
        gt_v = torch.randn(3, 778, 3) * 40.0
        shift = torch.tensor([12.0, -9.0, 20.0])  # norm = 25.0 mm

        pred_j = gt_j + shift
        pred_v = gt_v + shift

        assert compute_mpjpe(pred_j, gt_j) == pytest.approx(25.0, abs=1e-4)
        assert compute_mpvpe(pred_v, gt_v) == pytest.approx(25.0, abs=1e-4)
        assert compute_rrj(pred_j, gt_j) == pytest.approx(0.0, abs=1e-5)
        assert compute_rrv(pred_v, gt_v, pred_j[:, 0, :], gt_j[:, 0, :]) == pytest.approx(0.0, abs=1e-5)
        assert compute_pa_mpjpe(pred_j, gt_j) == pytest.approx(0.0, abs=1e-4)
        assert compute_pa_mpvpe(pred_v, gt_v) == pytest.approx(0.0, abs=1e-4)

    def test_similarity_transform_zeroes_paj_and_pav(self):
        """Scale + rotation + translation: PAJ == 0 and PAV == 0, while RRJ > 0."""
        torch.manual_seed(2)
        gt_j = torch.randn(2, 21, 3) * 40.0
        gt_v = torch.randn(2, 778, 3) * 40.0

        rot = _rotation_matrix_z(0.7) @ _rotation_matrix_x(-0.4)
        scale = 1.35
        trans = torch.tensor([15.0, -30.0, 50.0])

        pred_j = scale * (gt_j @ rot.T) + trans
        pred_v = scale * (gt_v @ rot.T) + trans

        assert compute_rrj(pred_j, gt_j) > 1.0
        assert compute_pa_mpjpe(pred_j, gt_j) == pytest.approx(0.0, abs=1e-4)
        assert compute_pa_mpvpe(pred_v, gt_v) == pytest.approx(0.0, abs=1e-4)

    def test_auc_extremes_and_range(self):
        assert compute_auc(np.zeros(10), max_threshold=50.0) == pytest.approx(1.0)
        assert compute_auc(np.full(10, 100.0), max_threshold=50.0) == pytest.approx(0.0)
        auc = compute_auc(np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]), max_threshold=50.0)
        assert 0.0 < auc < 1.0


class TestContract3Pipeline:
    """Tests for hand_errors, summarize, and evaluate_hand_metrics."""

    def test_hand_visible_mask_filters_invalid_frames(self):
        """Frames with hand_visible=False (even with -1000 placeholders) must be ignored."""
        torch.manual_seed(3)
        gt_j = torch.randn(4, 21, 3) * 30.0
        gt_v = torch.randn(4, 778, 3) * 30.0
        pred_j = gt_j.clone()
        pred_v = gt_v.clone()

        # Corrupt invisible frames (indices 1 and 3)
        gt_j[[1, 3]] = -1000.0
        gt_v[[1, 3]] = 0.0
        pred_j[[1, 3]] = 999.0
        pred_v[[1, 3]] = -999.0

        batch = {
            "joints_3d": gt_j,
            "verts_3d": gt_v,
            "hand_visible": torch.tensor([True, False, True, False]),
        }
        pred = {"joints_3d": pred_j, "vertices": pred_v}

        errs = hand_errors(pred, batch)
        assert all(errs[k].shape == (2,) for k in ("MPVPE", "RRV", "PAV", "MPJPE", "RRJ", "PAJ"))
        assert errs["JOINT_DIST"].shape == (2, 21) and errs["VERT_DIST"].shape == (2, 778)

        summary = summarize([errs])
        assert set(summary.keys()) == set(HAND_METRIC_KEYS) | set(EXTRA_AUC_KEYS)
        assert summary["MPJPE"] == pytest.approx(0.0, abs=1e-5)
        assert summary["MPVPE"] == pytest.approx(0.0, abs=1e-5)
        assert summary["AUCJ"] == pytest.approx(1.0)
        assert summary["AUCV"] == pytest.approx(1.0)

    def test_all_invisible_batch_is_handled(self):
        batch = {
            "joints_3d": torch.full((2, 21, 3), -1000.0),
            "verts_3d": torch.zeros(2, 778, 3),
            "hand_visible": torch.tensor([False, False]),
        }
        pred = {
            "joints_3d": torch.zeros(2, 21, 3),
            "vertices": torch.zeros(2, 778, 3),
        }
        errs = hand_errors(pred, batch)
        assert errs["MPJPE"].numel() == 0
        summary = summarize([errs])
        assert all(math.isnan(v) for v in summary.values())

    def test_evaluate_hand_metrics_with_mock_model(self):
        class _DummyDataset(Dataset):
            def __len__(self):
                return 6

            def __getitem__(self, idx):
                g = torch.Generator().manual_seed(idx)
                return {
                    "joints_3d": torch.randn(21, 3, generator=g) * 30.0,
                    "verts_3d": torch.randn(778, 3, generator=g) * 30.0,
                    "hand_visible": torch.tensor(idx % 2 == 0, dtype=torch.bool),
                }

        class _PerfectMockModel(torch.nn.Module):
            def forward(self, batch):
                return {
                    "joints_3d": batch["joints_3d"] + torch.tensor([10.0, 0.0, 0.0]),
                    "vertices": batch["verts_3d"] + torch.tensor([10.0, 0.0, 0.0]),
                }

        loader = DataLoader(_DummyDataset(), batch_size=2)
        metrics = evaluate_hand_metrics(_PerfectMockModel(), loader, device="cpu")

        assert set(metrics.keys()) == set(HAND_METRIC_KEYS) | set(EXTRA_AUC_KEYS) | {"n_evaluated", "n_excluded"}
        assert (metrics["n_evaluated"], metrics["n_excluded"]) == (3, 3)
        assert metrics["MPJPE"] == pytest.approx(10.0, abs=1e-4)
        assert metrics["MPVPE"] == pytest.approx(10.0, abs=1e-4)
        assert metrics["RRJ"] == pytest.approx(0.0, abs=1e-5)
        assert metrics["RRV"] == pytest.approx(0.0, abs=1e-5)
        assert metrics["PAJ"] == pytest.approx(0.0, abs=1e-4)
        assert metrics["PAV"] == pytest.approx(0.0, abs=1e-4)
        # every joint / vertex is 10 mm off: PCK = 0 below 10 mm, 1 from 10 mm -> AUC = 40.5 / 50
        # (tolerance: float32 distances can be 10.000001 mm, just above the 10 mm threshold)
        assert metrics["AUCJ_CAM"] == pytest.approx(0.81, abs=2e-3)
        assert metrics["AUCV_CAM"] == pytest.approx(0.81, abs=2e-3)
        # after the Procrustes alignment the shift disappears: Table AUCs ~1
        assert metrics["AUCJ"] > 0.98 and metrics["AUCV"] > 0.98

    def test_table_auc_vs_paper_auc(self):
        """Right shape, 40 mm too far: the Table AUC (after Procrustes, as asked by the TA) only
        looks at the shape -> 1.0; the extra camera-frame AUC punishes the position."""
        torch.manual_seed(4)
        gt_j, gt_v = torch.randn(3, 21, 3) * 30.0, torch.randn(3, 778, 3) * 30.0
        shift = torch.tensor([0.0, 0.0, 40.0])
        batch = {"joints_3d": gt_j, "verts_3d": gt_v, "hand_visible": torch.ones(3, dtype=torch.bool)}
        summary = summarize([hand_errors({"joints_3d": gt_j + shift, "vertices": gt_v + shift}, batch)])
        # every point 40 mm off: PCK = 1 only from 40 mm -> AUC = 10.5 / 50
        assert summary["AUCJ_CAM"] == pytest.approx(0.21, abs=2e-3)
        assert summary["AUCV_CAM"] == pytest.approx(0.21, abs=2e-3)
        # aligned errors are ~1e-5 mm, not exactly 0: only the 0 mm threshold can miss them
        assert summary["AUCJ"] > 0.98
        assert summary["AUCV"] > 0.98

    def test_auc_uses_every_joint_not_the_image_mean(self):
        """Half of the joints exact, half 100 mm off: the image mean (50 mm) would give AUC
        about 0, the single joints give PCK = 0.5 at every threshold -> AUC = 0.5."""
        gt = torch.zeros(4, 21, 3)
        pred = gt.clone()
        pred[:, ::2, 0] += 100.0                         # 11 of 21 joints off by 100 mm
        gt_v = torch.zeros(4, 778, 3)
        batch = {"joints_3d": gt, "verts_3d": gt_v, "hand_visible": torch.ones(4, dtype=torch.bool)}
        summary = summarize([hand_errors({"joints_3d": pred, "vertices": gt_v.clone()}, batch)])
        assert summary["AUCJ_CAM"] == pytest.approx(10 / 21, abs=1e-6)   # 10 of 21 joints exact
        assert summary["AUCV_CAM"] == pytest.approx(1.0)