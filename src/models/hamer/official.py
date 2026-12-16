"""
Official pretrained HaMeR (Pavlakos et al., CVPR 2024, github.com/geopavlakos/hamer) wrapped
for DexYCB: Task 2, first row of Table 1 ("HaMeR-pretrained").

The official code and weights are installed by scripts/setup_hamer.py (notebook cell 3.1) into
config.hamer.code_dir; this module only imports the model from there.

model(batch) takes the batch of DexYCBDataset and returns the dictionary agreed for Task 2
(docs/LAVORO_SVOLTO.md, block 9):
    joints_3d  (B, 21, 3)   mm, DexYCB camera frame (absolute position)
    vertices   (B, 778, 3)  mm, DexYCB camera frame
    joints_2d  (B, 21, 2)   pixels of the full image (joints_3d projected with K)
    cam_t      (B, 3)       m, hand translation in the DexYCB camera
    global_orient (B, 1, 3, 3), hand_pose (B, 15, 3, 3), betas (B, 10)   MANO parameters

The three "translations" between HaMeR and DexYCB happen here:
1. input: the 256 x 256 crop of the Dataset (HaMeR keeps the central 256 x 192 itself);
   same ImageNet normalization as HaMeR;
2. left hands: HaMeR only reconstructs right hands, so left crops are mirrored before the
   network and the outputs are mirrored back (x -> -x for points, M R M for rotations);
3. camera: HaMeR predicts a camera for the crop with a fixed focal length (5000 px for a
   256 px crop); crop_cam_to_camera() moves the hand into the real DexYCB camera (K).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import DictConfig

MIRROR = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))  # reflection x -> -x


def crop_cam_to_camera(pred_cam: torch.Tensor, crop_box: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    HaMeR crop camera (s, tx, ty) -> hand translation (B, 3) in meters in the DexYCB camera.

    HaMeR places the hand at depth 2 f / (S s) in front of a camera with focal f = 5000 px for
    the S = 256 px crop. The crop is a square of side b pixels of the full image centred at
    (cx, cy), so the same apparent hand size in the real camera (focal fx, principal point
    px, py) needs depth tz = 2 f / (S s) * fx / (f b / S) = 2 fx / (b s): f and S cancel out.
    The crop centre is then moved to its position in the full image.
    Same formula as cam_crop_to_full() of the HaMeR demo, with the real intrinsics K instead
    of an approximate focal length and the image centre.
    """
    s, tx, ty = pred_cam[:, 0], pred_cam[:, 1], pred_cam[:, 2]
    cx, cy, b = crop_box[:, 0], crop_box[:, 1], crop_box[:, 2]
    fx, fy, px, py = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    tz = 2.0 * fx / (b * s + 1e-9)
    return torch.stack([tx + (cx - px) * tz / fx, ty + (cy - py) * tz / fy, tz], dim=-1)


def mirror_points(points: torch.Tensor, is_right: torch.Tensor) -> torch.Tensor:
    """x -> -x for the samples of left hands (points: (B, N, 3))."""
    sign = torch.where(is_right, 1.0, -1.0).to(points)
    return torch.cat([points[..., :1] * sign[:, None, None], points[..., 1:]], dim=-1)


def mirror_rotations(rot: torch.Tensor, is_right: torch.Tensor) -> torch.Tensor:
    """M R M for the samples of left hands (rot: (B, J, 3, 3)), M = diag(-1, 1, 1)."""
    M = MIRROR.to(rot)
    mirrored = M @ rot @ M
    return torch.where(is_right[:, None, None, None], rot, mirrored)


class PretrainedHaMeR(nn.Module):
    """
    Official HaMeR architecture, input/output in the DexYCB convention.

    pretrained=True  (default): the official pretrained weights (hamer.ckpt), as in Table 1 row 1
                     and in the fine-tuning (train.hamer.init: pretrained).
    pretrained=False: the SAME architecture (ViT-H backbone + MANO transformer head) with random
                     weights, to train HaMeR only on DexYCB (train.hamer_scratch, init: scratch).
                     The ViT gets its standard initialisation (truncated normal, std 0.02, as in
                     ViTPose); the MANO head starts, as always, from the MANO mean parameters.
                     The checkpoint folder is still needed for model_config.yaml (architecture).
    """

    def __init__(self, config: DictConfig, pretrained: bool = True):
        super().__init__()
        code_dir = Path(config.hamer.code_dir)
        ckpt = Path(config.hamer.pretrained_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} not found: run scripts/setup_hamer.py (notebook cell 3.1)")
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        from hamer.configs import get_config  # official code, see scripts/setup_hamer.py
        from hamer.models import HAMER

        cfg = get_config(str(ckpt.parent.parent / "model_config.yaml"), update_cachedir=True)
        cfg.defrost()
        cfg.MODEL.BBOX_SHAPE = [192, 256]                    # as in the official demo
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)   # only needed to train from scratch
        for key in ("MODEL_PATH", "MEAN_PARAMS"):            # ./_DATA/... -> absolute paths
            path = Path(cfg.MANO[key])
            cfg.MANO[key] = str(path if path.is_absolute() else code_dir / path)
        cfg.freeze()
        self.cfg = cfg
        if pretrained:
            self.hamer = HAMER.load_from_checkpoint(str(ckpt), strict=False, cfg=cfg, init_renderer=False)
        else:
            self.hamer = HAMER(cfg, init_renderer=False)     # random weights, same architecture
            self.hamer.backbone.init_weights()

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        is_right = batch["is_right"].bool()
        img = batch["rgb"]
        img = torch.where(is_right[:, None, None, None], img, img.flip(-1))   # left -> mirrored
        out = self.hamer({"img": img})
        # From here on everything in float32, also when training with mixed precision (autocast):
        # the projection K @ X multiplies millimetres by the focal length (~600 mm x 600 px), far
        # above the float16 maximum (65504), so in float16 joints_2d would become inf.
        with torch.autocast(device_type=img.device.type, enabled=False):
            return self._to_dexycb(out, batch, is_right)

    def _to_dexycb(self, out: dict, batch: dict[str, torch.Tensor], is_right: torch.Tensor) -> dict[str, torch.Tensor]:
        """HaMeR output (crop camera, mirrored left hands) -> DexYCB camera, millimetres, float32."""
        # back to the original side (HaMeR's 21 joints are in the DexYCB / OpenPose order)
        joints = mirror_points(out["pred_keypoints_3d"].float(), is_right)
        verts = mirror_points(out["pred_vertices"].float(), is_right)
        pred_cam = out["pred_cam"].float()
        pred_cam = torch.stack([pred_cam[:, 0], torch.where(is_right, pred_cam[:, 1], -pred_cam[:, 1]),
                                pred_cam[:, 2]], dim=-1)
        params = out["pred_mano_params"]
        global_orient = mirror_rotations(params["global_orient"].float().reshape(-1, 1, 3, 3), is_right)
        hand_pose = mirror_rotations(params["hand_pose"].float().reshape(-1, 15, 3, 3), is_right)

        # into the DexYCB camera, millimetres
        K = batch["camera_intrinsics"].float()
        cam_t = crop_cam_to_camera(pred_cam, batch["crop_box"].float(), K)
        joints_3d = (joints + cam_t[:, None]) * 1000.0
        vertices = (verts + cam_t[:, None]) * 1000.0
        proj = joints_3d @ K.transpose(1, 2)
        joints_2d = proj[..., :2] / proj[..., 2:].clamp_min(1e-6)

        return {
            "joints_3d": joints_3d,
            "vertices": vertices,
            "joints_2d": joints_2d,
            "cam_t": cam_t,
            "global_orient": global_orient,
            "hand_pose": hand_pose,
            "betas": params["betas"].float().reshape(-1, 10),
        }

def prepare_for_finetuning(model: PretrainedHaMeR, train_cfg: DictConfig) -> list[nn.Parameter]:
    """
    Set up PretrainedHaMeR for the fine-tuning on DexYCB and return the parameters to optimize.

    As in the official training (HAMER.get_parameters()), only the ViT backbone and the MANO head
    are trained. The discriminator, used by HaMeR only for its adversarial loss on images with
    2D-only labels, is frozen and not optimized.
    Options of config.train.hamer:
    - gradient_checkpointing: recompute the ViT activations during backward (official ViT flag
      use_checkpoint): much less GPU memory, about 30% slower;
    - freeze_backbone_blocks: N > 0 also freezes the patch embedding and the first N of the 32 ViT-H
      blocks (fewer parameters and optimizer states in memory).
    """
    hamer = model.hamer
    if getattr(hamer, "discriminator", None) is not None:
        hamer.discriminator.requires_grad_(False)

    backbone = hamer.backbone
    backbone.use_checkpoint = bool(train_cfg.get("gradient_checkpointing", False))
    n_frozen = int(train_cfg.get("freeze_backbone_blocks", 0))
    if n_frozen > 0:
        backbone.patch_embed.requires_grad_(False)
        backbone.pos_embed.requires_grad_(False)
        for block in backbone.blocks[:n_frozen]:
            block.requires_grad_(False)
        if backbone.use_checkpoint:
            # The official ViT uses torch.utils.checkpoint in its default (reentrant) mode, which
            # computes no gradient for the parameters of a block whose input does not require grad.
            # With the first blocks frozen, nothing before the trained blocks requires grad: mark the
            # patch embedding output as requiring grad so the trained blocks still get their gradients.
            def _require_grad(module, inputs, output):
                if torch.is_grad_enabled():
                    output[0].requires_grad_(True)
            backbone.patch_embed.register_forward_hook(_require_grad)

    params = [p for p in list(backbone.parameters()) + list(hamer.mano_head.parameters()) if p.requires_grad]
    print(f"Fine-tuning {sum(p.numel() for p in params) / 1e6:.0f} M parameters "
          f"(backbone + MANO head; {n_frozen} ViT blocks frozen, "
          f"gradient checkpointing {'on' if backbone.use_checkpoint else 'off'})")
    return params
