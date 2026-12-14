"""
DexYCB Dataset Class for Hand-Object Interaction.

Expected data structure (DexYCB subset 10%):
- RGB: hand-centred crop (src/data/crop.py), 256 x 256, the input of HaMeR
- Depth images: (H, W) float32 (mm), full frame
- MANO: pose (48,) = 3 global axis-angle + 45 PCA coefficients, betas (10,), trans (3,) m
- Joints 2D: (21, 2) - pixel coordinates of the full image
- Joints 3D: (21, 3) - camera coordinates (mm); hand mesh (778, 3) - camera coordinates (mm)
- Frames without an annotated hand: hand_valid = False (joints 2D = -1, joints 3D = -1000)
- Hand annotated but out of the camera view: hand_visible = False (see src/data/crop.py)
- Object 6D pose: rotation (3,3) or quaternion (4,), translation (3,)
- Object class: int [0-19] (20 YCB classes)
- Camera intrinsics: (3, 3)
- Contact/active object flag: bool

Active Object Definition:
"An active object is strictly defined as an object in direct contact 
with the hand in a given frame. Frames without active contact must 
be identified and handled accordingly."
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from src.data.crop import crop_image, hand_crop_box, jitter_crop_box, visible_fraction
from src.data.dexycb_io import build_index, FrameKey, load_frame, load_intrinsics, load_meta
from src.data.splits import get_sequence_splits
from src.utils.contact import NO_OBJECT, active_lookup, load_active_object_table
from src.utils.mano import NUM_VERTS, dexycb_pose_to_rotmat, load_mano_params, mano_file, mano_forward_np


class DexYCBDataset(Dataset):
    """
    DexYCB Dataset for HOI.
    
    Args:
        split: "train" | "val" | "test"
        config: OmegaConf config (data section)
        transform: Transform to apply (from get_transforms)
        data_root: Override dataset path (default from config)
    """

    def __init__(
        self,
        split: str,
        config: DictConfig,
        transform=None,
        data_root: str | None = None,
    ):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"

        self.split = split
        self.config = config
        self.transform = transform

        self.data_root = Path(data_root or config.data_root)
        self.splits_dir = Path(config.project_root) / "dataset" / "splits"

        self._load_annotations()
        self._load_split_indices()

        self.camera_intrinsics = self._get_camera_intrinsics()

        self.obj_class_mapping = self._build_obj_class_mapping()

        self.active_objects = self._load_active_objects()

        self.mano = self._load_mano()
        self.image_size = int(config.data.image_size)
        self.crop_scale = float(config.data.get("crop_scale", 2.0))
        self.min_visible = float(config.data.get("min_visible_fraction", 0.5))
        augment = config.data.get("augment", {}) or {}
        # crop jitter (scale + shift of the hand crop): training split only, as all augmentations
        self.crop_jitter = split == "train" and bool(augment.get("crop_jitter", False))
        self.jitter_scale = float(augment.get("jitter_scale", 0.3))
        self.jitter_trans = float(augment.get("jitter_trans", 0.02))

        print(f"DexYCBDataset({split}): {len(self)} samples")

    def _load_annotations(self) -> None:
        """
        Builds the complete index of all frames for the configured subject.
        Calls build_index from dexycb_io.py which enumerates every (sequence, camera, frame)
        tuple by reading num_frames from meta.yml of each sequence.
        Saves the result in self.all_frame_keys as a list of FrameKey.
        """
        subject = self.config.dexycb.subject
        self.all_frame_keys = build_index(self.data_root, subject)
        print(f"Loaded {len(self.all_frame_keys)} frame keys (all cameras, all sequences)")

    def _load_split_indices(self) -> None:
        """
        Loads or creates the per-sequence split (80/10/10, seed=42).
        Obtains train/val/test sequence names, then builds self.indices
        as the list of FrameKey indices corresponding to the sequences
        of the current split.
        """
        # Get unique sequence names from all_frame_keys
        sequences = sorted(set(key.sequence for key in self.all_frame_keys))
        
        # Get sequence splits
        train_seqs, val_seqs, test_seqs = get_sequence_splits(sequences, self.config, self.splits_dir)
        
        # Select sequences for this split
        split_map = {"train": train_seqs, "val": val_seqs, "test": test_seqs}
        split_seqs = set(split_map[self.split])
        
        # Build indices for frames belonging to these sequences
        self.indices = np.array([
            i for i, key in enumerate(self.all_frame_keys)
            if key.sequence in split_seqs
        ], dtype=np.int64)
        
        print(f"Split '{self.split}': {len(self.indices)} frames from {len(split_seqs)} sequences")

    def _get_camera_intrinsics(self) -> np.ndarray:
        """
        Reference intrinsics K (3x3, float32): the camera of the first frame in the index.
        The 8 DexYCB cameras have different intrinsics, so __getitem__ returns the K of
        each frame's own camera (from load_frame), not this one.
        """
        first_key = self.all_frame_keys[0]
        K = load_intrinsics(self.data_root, first_key.serial)
        return K.astype(np.float32)

    def _build_obj_class_mapping(self) -> dict[int, int]:
        """Mappa DexYCB ID (1-21) -> class index (0-19) basandosi su grasped_id reali nel dataset."""
        all_grasped_ids: set[int] = set()
        for key in self.all_frame_keys:
            meta = load_meta(self.data_root, self.config.dexycb.subject, key.sequence)
            ycb_ids = meta["ycb_ids"]
            grasp_ind = meta["ycb_grasp_ind"]
            grasped_id = int(ycb_ids[grasp_ind])
            all_grasped_ids.add(grasped_id)

        sorted_ids = sorted(all_grasped_ids)
        assert len(sorted_ids) <= 20, f"Troppi classi uniche: {len(sorted_ids)} > 20"
        return {dexycb_id: idx for idx, dexycb_id in enumerate(sorted_ids)}

    def _load_active_objects(self) -> dict[tuple[str, int], int]:
        """
        Active object of every (sequence, frame), read from the table computed once by
        scripts/compute_active_object.py (config.active_object.output, notebook cell 2B.5).

        Definition (src/utils/contact.py): the object on the table closest to the MANO hand
        mesh, if its surface is closer than config.active_object.threshold_mm (5 mm);
        otherwise the frame has no active object (NO_OBJECT).
        """
        path = Path(self.config.active_object.output)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found: run scripts/compute_active_object.py "
                "(notebook cell 2B.5) before building the dataset"
            )
        return active_lookup(load_active_object_table(path))

    def _load_mano(self) -> dict[str, dict[str, np.ndarray]]:
        """
        MANO models (right and left) from config.mano_dir, used to build the ground-truth
        hand mesh (verts_3d) and the ground-truth joint rotations (mano_rotmat).
        """
        mano = {side: load_mano_params(mano_file(self.config.mano_dir, side))
                for side in ("right", "left") if mano_file(self.config.mano_dir, side).exists()}
        if "right" not in mano:
            raise FileNotFoundError(
                f"MANO_RIGHT not found in {self.config.mano_dir}: "
                "upload MANO_RIGHT.pkl / MANO_LEFT.pkl (notebook cell 1.4)"
            )
        return mano

    def _is_active_object(self, idx: int) -> bool:
        """True if the frame of all_frame_keys[idx] has an active object (hand-object contact)."""
        key = self.all_frame_keys[idx]
        return self.active_objects.get((key.sequence, key.frame), NO_OBJECT) != NO_OBJECT

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Returns dict with (interface agreed for Task 2, docs/LAVORO_SVOLTO.md block 7):
        {
            'rgb': Tensor[3, S, S] float32, ImageNet-normalized hand crop (S = data.image_size),
                   NOT mirrored for left hands (the model does it),
            'crop_box': Tensor[3] float32, (cx, cy, side) of the crop in full-image pixels,
            'depth': Tensor[1, H, W] float32 (mm), full frame,
            'hand_valid': Tensor[] bool, False if the frame has no annotated hand,
            'hand_visible': Tensor[] bool, hand_valid and at least data.min_visible_fraction
                            of the 21 joints inside the image (use it for metrics and losses),
            'is_right': Tensor[] bool, True right hand / False left hand,
            'joints_2d': Tensor[21, 2] float32, full-image pixels (-1 without hand),
            'joints_3d': Tensor[21, 3] float32, camera frame, mm (-1000 without hand),
            'verts_3d': Tensor[778, 3] float32, ground-truth MANO mesh, camera frame, mm
                        (zeros without hand),
            'mano_pose': Tensor[48] float32, DexYCB format (3 global axis-angle + 45 PCA),
            'mano_rotmat': Tensor[16, 3, 3] float32, the same pose as rotation matrices
                           (HaMeR format: 0 = global_orient, 1-15 = hand_pose),
            'mano_betas': Tensor[10] float32,
            'mano_trans': Tensor[3] float32, meters,
            'obj_rot': Tensor[3, 3] float32,
            'obj_trans': Tensor[3] float32,
            'obj_class': Tensor[] int64,
            'camera_intrinsics': Tensor[3, 3] float32, K of this frame's camera (full image),
            'is_active': Tensor[] bool,
            'sample_idx': int,
        }
        """
        global_idx = self.indices[idx]
        frame_key = self.all_frame_keys[global_idx]

        frame_data = load_frame(
            self.data_root,
            self.config.dexycb.subject,
            frame_key,
            load_rgb=True,
            load_depth=True,
        )

        hand_valid = bool(frame_data["hand_valid"])
        side = frame_data["mano_side"]
        image_hw = frame_data["rgb"].shape[:2]
        hand_visible = hand_valid and visible_fraction(frame_data["joints_2d"], image_hw) >= self.min_visible
        box = hand_crop_box(frame_data["joints_2d"], hand_valid, image_hw, self.crop_scale)
        if self.crop_jitter and hand_valid:
            box = jitter_crop_box(box, self.jitter_scale, self.jitter_trans)
        rgb = crop_image(frame_data["rgb"], box, self.image_size)
        depth = frame_data["depth"]
        joints_2d = frame_data["joints_2d"]
        joints_3d = frame_data["joints_3d"]
        mano_pose = frame_data["mano_pose"]
        mano_trans = frame_data["mano_trans"]
        mano_betas = frame_data["mano_betas"]
        K = frame_data["K"]
        obj_poses = frame_data["obj_poses"]
        grasp_ind = frame_data["grasp_ind"]
        grasped_id = frame_data["grasped_id"]

        if self.transform is not None:
            rgb_transformed = self.transform(rgb)
        else:
            from torchvision.transforms import Normalize, ToTensor

            rgb_transformed = Normalize()(ToTensor()(rgb))

        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()

        # Ground-truth hand mesh and joint rotations, with the MANO model of this hand side
        mano = self.mano[side]
        if hand_valid:
            verts, _ = mano_forward_np(mano, mano_pose, mano_betas, mano_trans)
            verts = verts * 1000.0  # meters -> mm, like joints_3d
        else:
            verts = np.zeros((NUM_VERTS, 3))
        mano_rotmat = dexycb_pose_to_rotmat(mano, mano_pose)

        joints_2d_tensor = torch.from_numpy(joints_2d).float()
        joints_3d_tensor = torch.from_numpy(joints_3d).float()

        obj_rot = torch.from_numpy(obj_poses[grasp_ind, :3, :3]).float()
        obj_trans = torch.from_numpy(obj_poses[grasp_ind, :3, 3]).float()

        obj_class = torch.tensor(
            self.obj_class_mapping[grasped_id], dtype=torch.long
        )

        is_active = torch.tensor(
            self._is_active_object(global_idx), dtype=torch.bool
        )

        camera_intrinsics = torch.from_numpy(K).float()  # K of this frame's camera

        return {
            "rgb": rgb_transformed,
            "crop_box": torch.from_numpy(box).float(),
            "depth": depth_tensor,
            "hand_valid": torch.tensor(hand_valid, dtype=torch.bool),
            "hand_visible": torch.tensor(hand_visible, dtype=torch.bool),
            "is_right": torch.tensor(side == "right", dtype=torch.bool),
            "joints_2d": joints_2d_tensor,
            "joints_3d": joints_3d_tensor,
            "verts_3d": torch.from_numpy(verts).float(),
            "mano_pose": torch.from_numpy(mano_pose).float(),
            "mano_rotmat": torch.from_numpy(mano_rotmat).float(),
            "mano_betas": torch.from_numpy(np.asarray(mano_betas)).float(),
            "mano_trans": torch.from_numpy(mano_trans).float(),
            "obj_rot": obj_rot,
            "obj_trans": obj_trans,
            "obj_class": obj_class,
            "camera_intrinsics": camera_intrinsics,
            "is_active": is_active,
            "sample_idx": int(global_idx),
        }

    def get_sample_info(self, idx: int) -> dict[str, Any]:
        """Metadata for debugging/visualization (no transform)."""
        global_idx = self.indices[idx]
        frame_key = self.all_frame_keys[global_idx]

        frame_data = load_frame(
            self.data_root,
            self.config.dexycb.subject,
            frame_key,
            load_rgb=True,
            load_depth=True,
        )

        grasp_ind = frame_data["grasp_ind"]
        obj_rot = frame_data["obj_poses"][grasp_ind, :3, :3]
        obj_trans = frame_data["obj_poses"][grasp_ind, :3, 3]

        return {
            "rgb": frame_data["rgb"],
            "depth": frame_data["depth"],
            "mano_pose": frame_data["mano_pose"],
            "mano_trans": frame_data["mano_trans"],
            "mano_betas": frame_data["mano_betas"],
            "joints_2d": frame_data["joints_2d"],
            "joints_3d": frame_data["joints_3d"],
            "obj_rot": obj_rot,
            "obj_trans": obj_trans,
            "obj_class": self.obj_class_mapping[frame_data["grasped_id"]],
            "obj_name": frame_data["grasped_name"],
            "camera_intrinsics": frame_data["K"],
            "hand_valid": frame_data["hand_valid"],
            "mano_side": frame_data["mano_side"],
            "sequence": frame_key.sequence,
            "serial": frame_key.serial,
            "frame": frame_key.frame,
            "is_active": self._is_active_object(global_idx),
            "sample_idx": int(global_idx),
        }


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Custom collate for variable size tensors if needed."""
    return torch.utils.data.default_collate(batch)



