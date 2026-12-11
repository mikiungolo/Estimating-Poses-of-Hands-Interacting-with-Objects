"""
Evaluation Metrics for HOI (Contract 3, Task 2).

Table 1 & 2 hand metrics (all computed in mm, only on frames with hand_visible == True):
- Joint metrics (21 joints):  MPJPE, RRJ, PAJ (PA-MPJPE), AUCJ (0-50 mm, step 1 mm)
- Vertex metrics (778 verts): MPVPE, RRV, PAV (PA-MPVPE), AUCV (0-50 mm, step 1 mm)
- Object metrics (Part 3):    ADD, PD (Projection Distance)

AUCJ / AUCV: area under the PCK curve of the error of EVERY joint (21 per image) / EVERY
vertex (778 per image), in the camera frame (the errors averaged by MPJPE / MPVPE), for
thresholds 0-50 mm. This is the definition compatible with the Baseline row of Table 2 in
the project text (AUCJ 0.11 with MPJPE 57.6 mm; aligned errors would give about 0.8).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import integrate

HAND_ERROR_KEYS = ("MPVPE", "RRV", "PAV", "MPJPE", "RRJ", "PAJ")
HAND_DIST_KEYS = ("JOINT_DIST", "VERT_DIST")  # per-joint (n, 21) / per-vertex (n, 778) errors, mm
HAND_METRIC_KEYS = ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ")


def _ensure_batch(pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure inputs have shape (B, N, 3)."""
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    if gt.ndim == 2:
        gt = gt.unsqueeze(0)
    return pred, gt


def procrustes_align(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Optimal similarity transform (scale, proper rotation, translation) aligning pred -> gt
    independently for each sample via SVD (Umeyama / Procrustes alignment).

    Args:
        pred: (B, N, 3) or (N, 3) predicted 3D points.
        gt:   (B, N, 3) or (N, 3) ground-truth 3D points.

    Returns:
        Aligned predictions with the same shape and dtype as `pred`.
    """
    squeeze = pred.ndim == 2
    pred_b, gt_b = _ensure_batch(pred, gt)

    # Run SVD in float64 on CPU/device for numerical stability
    x1 = pred_b.to(torch.float64)
    x2 = gt_b.to(torch.float64)

    mu1 = x1.mean(dim=1, keepdim=True)  # (B, 1, 3)
    mu2 = x2.mean(dim=1, keepdim=True)  # (B, 1, 3)
    x1_c = x1 - mu1
    x2_c = x2 - mu2

    var1 = (x1_c ** 2).sum(dim=(1, 2))  # (B,)
    cov = torch.bmm(x1_c.transpose(1, 2), x2_c)  # (B, 3, 3) = X1^T X2

    u, s, vh = torch.linalg.svd(cov)  # cov = U diag(S) V^T
    v = vh.transpose(1, 2)

    # Enforce proper rotation det(R) = +1 (no reflection)
    det = torch.linalg.det(torch.bmm(v, u.transpose(1, 2)))
    z = torch.ones((pred_b.shape[0], 3), dtype=torch.float64, device=pred_b.device)
    z[:, 2] = torch.where(det < 0, -1.0, 1.0)

    r = torch.bmm(v * z.unsqueeze(1), u.transpose(1, 2))  # (B, 3, 3)
    trace_rm = (s * z).sum(dim=1)  # (B,)

    scale = torch.where(var1 > 1e-12, trace_rm / var1.clamp_min(1e-12), torch.ones_like(var1))
    aligned = scale[:, None, None] * torch.bmm(x1_c, r.transpose(1, 2)) + mu2
    aligned = aligned.to(pred.dtype)

    return aligned.squeeze(0) if squeeze else aligned


def per_sample_mpjpe(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> torch.Tensor:
    """Per-sample Mean Per-Joint Position Error (mm), shape (B,)."""
    pred_b, gt_b = _ensure_batch(pred_joints, gt_joints)
    return torch.linalg.norm(pred_b - gt_b, dim=-1).mean(dim=-1)


def per_sample_rrj(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> torch.Tensor:
    """Per-sample Root-Relative Joint Error (mm) after subtracting wrist (joint 0), shape (B,)."""
    pred_b, gt_b = _ensure_batch(pred_joints, gt_joints)
    pred_rel = pred_b - pred_b[:, 0:1, :]
    gt_rel = gt_b - gt_b[:, 0:1, :]
    return torch.linalg.norm(pred_rel - gt_rel, dim=-1).mean(dim=-1)


def per_sample_paj(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> torch.Tensor:
    """Per-sample Procrustes-Aligned Joint Error (mm), shape (B,)."""
    pred_b, gt_b = _ensure_batch(pred_joints, gt_joints)
    aligned = procrustes_align(pred_b, gt_b)
    return torch.linalg.norm(aligned - gt_b, dim=-1).mean(dim=-1)


def per_sample_mpvpe(pred_verts: torch.Tensor, gt_verts: torch.Tensor) -> torch.Tensor:
    """Per-sample Mean Per-Vertex Position Error (mm), shape (B,)."""
    pred_b, gt_b = _ensure_batch(pred_verts, gt_verts)
    return torch.linalg.norm(pred_b - gt_b, dim=-1).mean(dim=-1)


def per_sample_rrv(
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    pred_root: torch.Tensor,
    gt_root: torch.Tensor,
) -> torch.Tensor:
    """
    Per-sample Root-Relative Vertex Error (mm) after subtracting wrist (joint 0), shape (B,).

    Args:
        pred_verts, gt_verts: (B, 778, 3) or (778, 3)
        pred_root, gt_root:   (B, 3) or (B, 1, 3) or (3,) wrist coordinates in mm.
    """
    pred_b, gt_b = _ensure_batch(pred_verts, gt_verts)
    if pred_root.ndim == 1:
        pred_root = pred_root.view(1, 1, 3)
    elif pred_root.ndim == 2:
        pred_root = pred_root.unsqueeze(1)
    if gt_root.ndim == 1:
        gt_root = gt_root.view(1, 1, 3)
    elif gt_root.ndim == 2:
        gt_root = gt_root.unsqueeze(1)

    pred_rel = pred_b - pred_root
    gt_rel = gt_b - gt_root
    return torch.linalg.norm(pred_rel - gt_rel, dim=-1).mean(dim=-1)


def per_sample_pav(pred_verts: torch.Tensor, gt_verts: torch.Tensor) -> torch.Tensor:
    """Per-sample Procrustes-Aligned Vertex Error (mm), shape (B,)."""
    pred_b, gt_b = _ensure_batch(pred_verts, gt_verts)
    aligned = procrustes_align(pred_b, gt_b)
    return torch.linalg.norm(aligned - gt_b, dim=-1).mean(dim=-1)


def compute_mpjpe(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> float:
    """Mean Per-Joint Position Error (mm)."""
    return float(per_sample_mpjpe(pred_joints, gt_joints).mean().item())


def compute_rrj(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> float:
    """Root-Relative Joint Error (mm) aligning wrist (joint 0)."""
    return float(per_sample_rrj(pred_joints, gt_joints).mean().item())


def compute_pa_mpjpe(pred_joints: torch.Tensor, gt_joints: torch.Tensor) -> float:
    """Procrustes-Aligned MPJPE (PAJ, mm)."""
    return float(per_sample_paj(pred_joints, gt_joints).mean().item())


def compute_mpvpe(pred_verts: torch.Tensor, gt_verts: torch.Tensor) -> float:
    """Mean Per-Vertex Position Error (mm) for 778 MANO vertices."""
    return float(per_sample_mpvpe(pred_verts, gt_verts).mean().item())


def compute_rrv(
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    pred_root: torch.Tensor,
    gt_root: torch.Tensor,
) -> float:
    """Root-Relative Vertex Error (RRV, mm) aligning wrist (joint 0)."""
    return float(per_sample_rrv(pred_verts, gt_verts, pred_root, gt_root).mean().item())


def compute_pa_mpvpe(pred_verts: torch.Tensor, gt_verts: torch.Tensor) -> float:
    """Procrustes-Aligned MPVPE (PAV, mm)."""
    return float(per_sample_pav(pred_verts, gt_verts).mean().item())


def compute_auc(
    errors: np.ndarray | torch.Tensor,
    max_threshold: float = 50.0,
    step: float = 1.0,
) -> float:
    """
    Area Under the PCK Curve in [0, 1] for thresholds 0..max_threshold mm (default step 1 mm).
    """
    if isinstance(errors, torch.Tensor):
        err_np = errors.detach().cpu().numpy().reshape(-1)
    else:
        err_np = np.asarray(errors, dtype=np.float64).reshape(-1)

    if err_np.size == 0:
        return float("nan")

    thresholds = np.arange(0.0, max_threshold + step * 0.5, step, dtype=np.float64)
    pck = np.array([(err_np <= t).mean() for t in thresholds], dtype=np.float64)
    return float(integrate.trapezoid(pck, thresholds) / max_threshold)


def hand_errors(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Per-sample hand errors (only frames with batch['hand_visible'] == True) for
    MPJPE, RRJ, PAJ, MPVPE, RRV, PAV, plus the error of every joint (JOINT_DIST, (n, 21))
    and of every vertex (VERT_DIST, (n, 778)) used by AUCJ / AUCV.

    Expects Contract 1 (batch: joints_3d, verts_3d, hand_visible) and
    Contract 2 (pred: joints_3d, vertices), all 3D coordinates in mm.
    """
    mask = batch["hand_visible"].to(dtype=torch.bool, device=pred["joints_3d"].device)
    if not mask.any():
        empty = {k: torch.empty(0, dtype=torch.float32) for k in HAND_ERROR_KEYS}
        empty["JOINT_DIST"] = torch.empty(0, pred["joints_3d"].shape[-2], dtype=torch.float32)
        empty["VERT_DIST"] = torch.empty(0, pred["vertices"].shape[-2], dtype=torch.float32)
        return empty

    pred_j = pred["joints_3d"][mask].detach().float()
    gt_j = batch["joints_3d"].to(pred_j.device)[mask].detach().float()
    pred_v = pred["vertices"][mask].detach().float()
    gt_v = batch["verts_3d"].to(pred_v.device)[mask].detach().float()

    return {
        "MPVPE": per_sample_mpvpe(pred_v, gt_v).cpu(),
        "RRV": per_sample_rrv(pred_v, gt_v, pred_j[:, 0, :], gt_j[:, 0, :]).cpu(),
        "PAV": per_sample_pav(pred_v, gt_v).cpu(),
        "MPJPE": per_sample_mpjpe(pred_j, gt_j).cpu(),
        "RRJ": per_sample_rrj(pred_j, gt_j).cpu(),
        "PAJ": per_sample_paj(pred_j, gt_j).cpu(),
        "JOINT_DIST": torch.linalg.norm(pred_j - gt_j, dim=-1).cpu(),
        "VERT_DIST": torch.linalg.norm(pred_v - gt_v, dim=-1).cpu(),
    }


def summarize(errors: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    """
    Aggregate per-sample error dicts across all batches into the 8 Table 1 columns:
    MPVPE, RRV, PAV, AUCV, MPJPE, RRJ, PAJ, AUCJ.
    """
    if not errors:
        return {k: float("nan") for k in HAND_METRIC_KEYS}

    merged = {k: torch.cat([e[k].reshape(-1) for e in errors], dim=0)
              for k in HAND_ERROR_KEYS + HAND_DIST_KEYS}
    if merged["MPJPE"].numel() == 0:
        return {k: float("nan") for k in HAND_METRIC_KEYS}

    return {
        "MPVPE": float(merged["MPVPE"].mean().item()),
        "RRV": float(merged["RRV"].mean().item()),
        "PAV": float(merged["PAV"].mean().item()),
        "AUCV": compute_auc(merged["VERT_DIST"], max_threshold=50.0, step=1.0),
        "MPJPE": float(merged["MPJPE"].mean().item()),
        "RRJ": float(merged["RRJ"].mean().item()),
        "PAJ": float(merged["PAJ"].mean().item()),
        "AUCJ": compute_auc(merged["JOINT_DIST"], max_threshold=50.0, step=1.0),
    }


@torch.no_grad()
def evaluate_hand_metrics(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str | torch.device,
) -> dict[str, float]:
    """
    Full hand evaluation over a split (notebook cells 3.3 and 4.2).

    Returns the 8 Table 1 columns plus n_evaluated (frames with hand_visible) and
    n_excluded (frames without a visible hand), to be reported with the results.
    """
    model.eval()
    all_errors: list[dict[str, torch.Tensor]] = []
    n_evaluated = n_excluded = 0

    for batch in loader:
        batch_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        pred = model(batch_dev)
        all_errors.append(hand_errors(pred, batch_dev))
        n_visible = int(batch["hand_visible"].sum())
        n_evaluated += n_visible
        n_excluded += len(batch["hand_visible"]) - n_visible

    return {**summarize(all_errors), "n_evaluated": n_evaluated, "n_excluded": n_excluded}


def compute_add(
    pred_rot: torch.Tensor,
    pred_trans: torch.Tensor,
    gt_rot: torch.Tensor,
    gt_trans: torch.Tensor,
    model_points: torch.Tensor,
) -> float:
    """ADD (Average Distance of Model Points) for object pose (Part 3)."""
    raise NotImplementedError("To be implemented in Part 3")