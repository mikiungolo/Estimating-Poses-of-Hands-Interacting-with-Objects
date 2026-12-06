"""
DexYCB Dataset Class for Hand-Object Interaction.

Expected data structure (DexYCB subset 10%):
- RGB images: (H, W, 3) uint8
- Depth images: (H, W) float32 (mm)
- MANO params: (48,) - 45 pose + 3 global orient
- Joints 2D: (21, 2) - pixel coordinates
- Joints 3D: (21, 3) - camera coordinates (mm)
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

from src.data.dexycb_io import build_index, FrameKey, load_frame, load_intrinsics, load_meta
from src.data.splits import get_sequence_splits
from src.utils.geometry import load_obj_mesh, compute_min_vertex_distance, transform_points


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
        Returns the camera intrinsics matrix K (3x3, float32) for the reference camera
        in the monocular setting. Uses the serial of the first camera (serials[0]) of
        the first sequence in the complete index.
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

    def _is_active_object(self, idx: int) -> bool:
        """Determina se l'oggetto afferrato è in contatto fisico con la mano (< 3mm).

        La distanza minima tra i vertici della mesh della mano (generata via MANO layer)
        e i vertici della mesh dell'oggetto (posizionati con la posa ground truth)
        viene confrontata con una soglia di 3 millimetri.
        """
        import smplx
        import torch

        global_idx = self.indices[idx]
        frame_key = self.all_frame_keys[global_idx]

        frame_data = load_frame(
            self.data_root,
            self.config.dexycb.subject,
            frame_key,
            load_rgb=False,
            load_depth=False,
        )

        mano_side = frame_data["mano_side"]
        mano_betas = frame_data["mano_betas"]
        mano_pose = frame_data["mano_pose"]
        mano_trans = frame_data["mano_trans"]
        obj_poses = frame_data["obj_poses"]
        grasp_ind = frame_data["grasp_ind"]
        grasped_name = frame_data["grasped_name"]
        hand_valid = frame_data["hand_valid"]

        if not hand_valid:
            return False

        # 1. Genera mesh della mano via MANO layer
        mano_layer = smplx.create(
            model_path=str(self.config.mano_dir),
            model_type="mano",
            is_rght=True if mano_side == "right" else False,
            num_pca_comps=45,
            flat_hand_mean=False,
        ).to(torch.device("cpu"))

        mano_output = mano_layer(
            global_orient=torch.from_numpy(mano_pose[:3]).unsqueeze(0).float(),
            hand_pose=torch.from_numpy(mano_pose[3:48]).unsqueeze(0).float(),
            betas=torch.from_numpy(mano_betas).unsqueeze(0).float(),
            transl=torch.from_numpy(mano_trans).unsqueeze(0).float(),
        )
        hand_verts = mano_output.vertices.squeeze(0).detach().cpu().numpy()  # (778, 3) in metri
        hand_verts_mm = hand_verts * 1000.0  # converti in millimetri

        # 2. Carica mesh oggetto afferrato
        obj_mesh_path = Path(self.data_root) / "models" / grasped_name / "textured_simple.obj"
        obj_verts, _ = load_obj_mesh(obj_mesh_path)

        # 3. Trasforma mesh oggetto con posa ground truth
        obj_rot = obj_poses[grasp_ind, :3, :3]      # (3, 3)
        obj_trans = obj_poses[grasp_ind, :3, 3]     # (3,) in millimetri
        obj_verts_transformed = transform_points(
            torch.from_numpy(obj_verts).float(),
            torch.from_numpy(obj_rot).float(),
            torch.from_numpy(obj_trans).float(),
        ).numpy()  # (V_obj, 3) in millimetri

        # 4. Distanza minima vertex-to-vertex
        min_dist = compute_min_vertex_distance(hand_verts_mm, obj_verts_transformed)

        return min_dist < 3.0

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Returns dict with:
        {
            'rgb': Tensor[3, H, W] float32 [0,1],
            'depth': Tensor[1, H, W] float32 (mm),
            'mano_params': Tensor[48] float32,
            'joints_2d': Tensor[21, 2] float32,
            'joints_3d': Tensor[21, 3] float32,
            'obj_rot': Tensor[3, 3] or Tensor[4] (quat) float32,
            'obj_trans': Tensor[3] float32,
            'obj_class': Tensor[] int64,
            'camera_intrinsics': Tensor[3, 3] float32,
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

        rgb = frame_data["rgb"]
        depth = frame_data["depth"]
        joints_2d = frame_data["joints_2d"]
        joints_3d = frame_data["joints_3d"]
        mano_pose = frame_data["mano_pose"]
        mano_trans = frame_data["mano_trans"]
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

        mano_params = torch.from_numpy(mano_pose).float()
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

        camera_intrinsics = torch.from_numpy(self.camera_intrinsics).float()

        return {
            "rgb": rgb_transformed,
            "depth": depth_tensor,
            "mano_params": mano_params,
            "joints_2d": joints_2d_tensor,
            "joints_3d": joints_3d_tensor,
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
            "mano_params": frame_data["mano_pose"],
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
