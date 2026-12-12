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
    Multi-task MSE Loss for HaMeR fine-tuning on DexYCB.

    Components (weights from config.train.hamer.loss_weights):
    - l3d_abs: Absolute 3D joint position MSE (mm) -> guides MPJPE
    - l3d_rel: Root-relative 3D joint position MSE (mm) -> guides RRJ
    - l2d: 2D joint projection MSE normalized by crop box size -> scale invariant
    - lmano_rot: MANO rotation matrices MSE (16x3x3) -> guides MANO pose
    - lmano_betas: MANO betas MSE + L2 regularization -> guides hand shape

    All terms masked by hand_visible (only frames with visible hand).
    """

    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.loss_weights = config.train.hamer.loss_weights

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pred: HaMeR output (Contract 2) with keys:
                - joints_3d: (B, 21, 3) mm, DexYCB camera frame
                - joints_2d: (B, 21, 2) pixels, full image
                - global_orient: (B, 1, 3, 3) rotation matrix
                - hand_pose: (B, 15, 3, 3) rotation matrices
                - betas: (B, 10) shape parameters
            batch: Dataset batch (Contract 1) with keys:
                - joints_3d: (B, 21, 3) mm, GT
                - verts_3d: (B, 778, 3) mm, GT mesh (not used directly)
                - joints_2d: (B, 21, 2) pixels, GT
                - mano_rotmat: (B, 16, 3, 3) GT rotation matrices (0=global, 1-15=hand)
                - mano_betas: (B, 10) GT shape
                - hand_visible: (B,) bool mask
                - crop_box: (B, 3) (cx, cy, side) in pixels
        Returns:
            dict with 'loss' (scalar for backward) and component values for logging
        """
        device = pred['joints_3d'].device
        hand_visible = batch['hand_visible'].to(device)

        # If no visible hands in batch, return zero loss with requires_grad
        if not hand_visible.any():
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return {
                'loss': zero,
                'l3d_abs': zero.detach(),
                'l3d_rel': zero.detach(),
                'l2d': zero.detach(),
                'lmano_rot': zero.detach(),
                'lmano_betas': zero.detach(),
                'lmano_betas_reg': zero.detach(),
            }

        # ========== L3D_abs: Absolute 3D joint position (mm) ==========
        pred_j3d = pred['joints_3d'][hand_visible]      # (N_vis, 21, 3)
        gt_j3d = batch['joints_3d'][hand_visible]       # (N_vis, 21, 3)
        l3d_abs = F.mse_loss(pred_j3d, gt_j3d)

        # ========== L3D_rel: Root-relative (subtract wrist joint 0) ==========
        pred_j3d_rel = pred_j3d - pred_j3d[:, 0:1, :]   # (N_vis, 21, 3)
        gt_j3d_rel = gt_j3d - gt_j3d[:, 0:1, :]         # (N_vis, 21, 3)
        l3d_rel = F.mse_loss(pred_j3d_rel, gt_j3d_rel)

        # ========== L2D: 2D projection normalized by crop box side ==========
        pred_j2d = pred['joints_2d'][hand_visible]      # (N_vis, 21, 2)
        gt_j2d = batch['joints_2d'][hand_visible]       # (N_vis, 21, 2)
        crop_side = batch['crop_box'][hand_visible, 2].view(-1, 1, 1)  # (N_vis, 1, 1)
        l2d = F.mse_loss(pred_j2d / crop_side, gt_j2d / crop_side)

        # ========== LMANO_rot: 16 rotation matrices (3x3) direct comparison ==========
        # pred: global_orient (B,1,3,3) + hand_pose (B,15,3,3) -> concat to (B,16,3,3)
        pred_rotmat = torch.cat([pred['global_orient'], pred['hand_pose']], dim=1)  # (B,16,3,3)
        gt_rotmat = batch['mano_rotmat'][hand_visible]  # (N_vis, 16, 3, 3)
        pred_rotmat_vis = pred_rotmat[hand_visible]
        lmano_rot = F.mse_loss(pred_rotmat_vis, gt_rotmat)

        # ========== LMANO_betas: Shape parameters + L2 regularization ==========
        pred_betas = pred['betas'][hand_visible]        # (N_vis, 10)
        gt_betas = batch['mano_betas'][hand_visible]    # (N_vis, 10)
        lmano_betas = F.mse_loss(pred_betas, gt_betas)
        lmano_betas_reg = (pred_betas ** 2).mean()  # L2 reg to keep near zero (dataset mean)

        # ========== Weighted total loss ==========
        w = self.loss_weights
        total_loss = (
            w.l3d_abs * l3d_abs +
            w.l3d_rel * l3d_rel +
            w.l2d * l2d +
            w.lmano_rot * lmano_rot +
            w.lmano_betas * lmano_betas +
            w.lmano_betas_reg * lmano_betas_reg
        )

        return {
            'loss': total_loss,
            'l3d_abs': l3d_abs.detach(),
            'l3d_rel': l3d_rel.detach(),
            'l2d': l2d.detach(),
            'lmano_rot': lmano_rot.detach(),
            'lmano_betas': lmano_betas.detach(),
            'lmano_betas_reg': lmano_betas_reg.detach(),
        }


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
