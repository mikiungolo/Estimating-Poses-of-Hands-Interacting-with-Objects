"""
Multi-task Loss Functions for HOI.

Spec: "MSE across predicted and ground-truth parameters,
supervising 3D hand translations, 3D object translations and rotation
and relative hand-object translations."
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


def quat_mse_loss(pred_quat: torch.Tensor, target_quat: torch.Tensor) -> torch.Tensor:
    """MSE loss for quaternion considering double cover (q and -q)."""
    loss1 = F.mse_loss(pred_quat, target_quat)
    loss2 = F.mse_loss(pred_quat, -target_quat)
    return torch.min(loss1, loss2)


class HaMeRLoss(nn.Module):
    """
    HaMeR fine-tuning loss on DexYCB (Task 2, second row of Table 1), as in the HaMeR paper
    (Pavlakos et al. 2024, Sec. 3.4, Eq. 1-2) and its official code
    (hamer/models/hamer.py, hamer/models/losses.py, hamer_vit_transformer.yaml):

        L3D = ||theta - theta*||^2 + ||beta - beta*||^2 + ||X - X*||_1      (Eq. 1)
        L2D = ||x - x*||_1                                                   (Eq. 2)

    without the adversarial term (only needed for images with 2D-only labels, see Sec. 3.4).

    Terms, each one SUMMED over its coordinates and AVERAGED over the visible samples:
    - keypoints_3d:     L1 on the 21 joints, root-relative (wrist = joint 0, like the official
                        Keypoint3DLoss with pelvis_id=0), in METERS like HaMeR
    - keypoints_2d:     L1 on the 21 projected joints, in crop-normalized units: pixel errors divided
                        by the crop side (the official code compares joints normalized by the crop)
    - global_orient:    MSE on the 3x3 global rotation (pred vs batch['mano_rotmat'][:, 0])
    - hand_pose:        MSE on the 15 joint rotations (pred vs batch['mano_rotmat'][:, 1:])
    - betas:            MSE on the 10 shape parameters (pred vs batch['mano_betas'])
    - keypoints_3d_abs: optional, NOT in HaMeR: L1 on the absolute joint positions in the camera
                        (meters). Weight 0 by default; the absolute position is already learnt
                        through keypoints_2d, which uses the real camera K.

    Weights (config.train.hamer.loss_weights) default to the official ones:
    keypoints_3d 0.05, keypoints_2d 0.01, global_orient 0.001, hand_pose 0.001, betas 0.0005.
    The official code also sums over the batch (batch of 8); here we average over the samples, which
    only rescales the whole loss and keeps the relative weights of the terms.

    Why not plain MSE in millimetres with all weights 1: the absolute-position term would be ~500
    (38 mm error squared), the others between 0.001 and 10, so it would decide almost the whole
    gradient and the pose / shape terms would be ignored.

    Only frames with batch['hand_visible'] contribute.
    """

    TERMS = ("keypoints_3d", "keypoints_2d", "global_orient", "hand_pose", "betas", "keypoints_3d_abs")
    DEFAULT_WEIGHTS = {"keypoints_3d": 0.05, "keypoints_2d": 0.01, "global_orient": 0.001,
                       "hand_pose": 0.001, "betas": 0.0005, "keypoints_3d_abs": 0.0}

    def __init__(self, config: DictConfig):
        super().__init__()
        cfg_weights = config.train.hamer.get("loss_weights", {}) or {}
        self.weights = {k: float(cfg_weights.get(k, v)) for k, v in self.DEFAULT_WEIGHTS.items()}

    def forward(self, pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Args:
            pred: output of PretrainedHaMeR (joints_3d mm, joints_2d px, global_orient (B,1,3,3),
                  hand_pose (B,15,3,3), betas (B,10))
            batch: DexYCBDataset batch (joints_3d mm, joints_2d px, mano_rotmat (B,16,3,3),
                   mano_betas, crop_box, hand_visible)
        Returns:
            'loss' (scalar to backpropagate) and every weighted-free term, for logging.
        """
        vis = batch["hand_visible"].to(pred["joints_3d"].device).bool()
        if not vis.any():
            # keep the graph alive so backward() works on batches without visible hands
            zero = pred["joints_3d"].sum() * 0.0
            return {"loss": zero, **{k: zero.detach() for k in self.TERMS}}

        # 3D joints in meters (HaMeR works in meters; our contract is in mm)
        pred_j = pred["joints_3d"][vis].float() / 1000.0
        gt_j = batch["joints_3d"][vis].float() / 1000.0
        pred_rel = pred_j - pred_j[:, :1]
        gt_rel = gt_j - gt_j[:, :1]

        # 2D joints divided by the crop side -> same scale for big and small hands
        side = batch["crop_box"][vis, 2].float().view(-1, 1, 1)
        pred_2d = pred["joints_2d"][vis].float() / side
        gt_2d = batch["joints_2d"][vis].float() / side

        gt_rot = batch["mano_rotmat"][vis].float()

        terms = {
            "keypoints_3d": (pred_rel - gt_rel).abs().sum(dim=(1, 2)).mean(),
            "keypoints_2d": (pred_2d - gt_2d).abs().sum(dim=(1, 2)).mean(),
            "global_orient": ((pred["global_orient"][vis].float() - gt_rot[:, :1]) ** 2).sum(dim=(1, 2, 3)).mean(),
            "hand_pose": ((pred["hand_pose"][vis].float() - gt_rot[:, 1:]) ** 2).sum(dim=(1, 2, 3)).mean(),
            "betas": ((pred["betas"][vis].float() - batch["mano_betas"][vis].float()) ** 2).sum(dim=1).mean(),
            "keypoints_3d_abs": (pred_j - gt_j).abs().sum(dim=(1, 2)).mean(),
        }
        loss = sum(self.weights[k] * terms[k] for k in self.TERMS)
        return {"loss": loss, **{k: v.detach() for k, v in terms.items()}}


class HOILoss(nn.Module):
    """
    Multi-task MSE Loss for HOI.
    
    Components (weights from config):
    - hand_trans: Hand global translation (3)
    - hand_mano: MANO parameters (48)
    - hand_joints: Joints 3D relative (21x3)
    - obj_trans: Object translation (3)
    - obj_rot: Object rotation quaternion (4)
    - rel_trans: Relative hand-object translation (3) = hand_trans - obj_trans
    """

    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.loss_weights = config.train.hoi.loss_weights

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pred: output from HOIModel.forward()
            target: ground truth from dataset
        Returns:
            dict with total loss and individual components
        """
        raise NotImplementedError("Implement loss computation")
