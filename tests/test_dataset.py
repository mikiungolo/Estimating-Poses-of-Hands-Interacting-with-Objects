"""
Tests for DexYCBDataset.
"""
import pytest
from omegaconf import OmegaConf

from src.data import DexYCBDataset, get_transforms
from src.data.dexycb_io import FrameKey


class TestDexYCBDataset:
    """Test dataset loading and transforms."""

    @pytest.fixture
    def config(self):
        return OmegaConf.create({
            "data": {
                "batch_size": 4,
                "num_workers": 0,
                "image_size": 256,
                "augment": {
                    "color_jitter": True,
                    "gaussian_blur": True,
                },
                "train_split": 0.8,
                "val_split": 0.1,
                "test_split": 0.1,
            },
            "project_root": ".",
            "data_root": "./dataset/raw",
            "dexycb": {
                "subject": "20200709-subject-01"
            },
            "seed": 42,
        })

    def test_transforms_train(self, config):
        transform = get_transforms("train", config)
        assert transform is not None

    def test_transforms_val(self, config):
        transform = get_transforms("val", config)
        assert transform is not None

    @pytest.mark.skipif(True, reason="Requires downloaded dataset")
    def test_dataset_load(self, config):
        dataset = DexYCBDataset("train", config)
        assert len(dataset) > 0

        sample = dataset[0]
        assert "rgb" in sample
        assert "mano_pose" in sample and "hand_valid" in sample and "verts_3d" in sample
        assert "hand_visible" in sample
        assert sample["rgb"].shape == (3, 256, 256)
        assert sample["mano_rotmat"].shape == (16, 3, 3)

    @pytest.mark.skipif(True, reason="Requires downloaded dataset")
    def test_load_annotations(self, config):
        """Test that _load_annotations builds all_frame_keys correctly."""
        dataset = DexYCBDataset("train", config)
        assert len(dataset.all_frame_keys) > 0
        assert all(isinstance(k, FrameKey) for k in dataset.all_frame_keys)

    @pytest.mark.skipif(True, reason="Requires downloaded dataset")
    def test_load_split_indices(self, config):
        """Test that _load_split_indices creates valid per-sequence splits."""
        train_ds = DexYCBDataset("train", config)
        val_ds = DexYCBDataset("val", config)
        test_ds = DexYCBDataset("test", config)

        # Each split has data
        assert len(train_ds) > 0
        assert len(val_ds) > 0
        assert len(test_ds) > 0

        # Sum equals total
        total = len(train_ds) + len(val_ds) + len(test_ds)
        assert total == len(train_ds.all_frame_keys)

        # No sequence overlap between splits
        train_seqs = set(k.sequence for i in train_ds.indices for k in [train_ds.all_frame_keys[i]])
        val_seqs = set(k.sequence for i in val_ds.indices for k in [val_ds.all_frame_keys[i]])
        test_seqs = set(k.sequence for i in test_ds.indices for k in [test_ds.all_frame_keys[i]])

        assert len(train_seqs & val_seqs) == 0
        assert len(train_seqs & test_seqs) == 0
        assert len(val_seqs & test_seqs) == 0

    @pytest.mark.skipif(True, reason="Requires downloaded dataset")
    def test_camera_intrinsics(self, config):
        """Test that _get_camera_intrinsics returns valid K matrix."""
        dataset = DexYCBDataset("train", config)
        K = dataset.camera_intrinsics

        assert K.shape == (3, 3)
        assert K[0, 0] > 0  # fx
        assert K[1, 1] > 0  # fy
        assert K[2, 2] == 1.0

        # Plausible values for 640x480 images
        assert 500 < K[0, 0] < 800
        assert 500 < K[1, 1] < 800
        assert 200 < K[0, 2] < 400
        assert 150 < K[1, 2] < 350

    @pytest.mark.skipif(True, reason="Requires downloaded dataset")
    def test_split_sequence_consistency(self, config):
        """Test that no sequence appears in more than one split."""
        train_ds = DexYCBDataset("train", config)
        val_ds = DexYCBDataset("val", config)
        test_ds = DexYCBDataset("test", config)

        train_seqs = {train_ds.all_frame_keys[i].sequence for i in train_ds.indices}
        val_seqs = {val_ds.all_frame_keys[i].sequence for i in val_ds.indices}
        test_seqs = {test_ds.all_frame_keys[i].sequence for i in test_ds.indices}

        # No overlap
        assert train_seqs.isdisjoint(val_seqs)
        assert train_seqs.isdisjoint(test_seqs)
        assert val_seqs.isdisjoint(test_seqs)

        # All sequences accounted for
        all_seqs = train_seqs | val_seqs | test_seqs
        expected_seqs = set(k.sequence for k in train_ds.all_frame_keys)
        assert all_seqs == expected_seqs

def test_jitter_crop_box_ranges():
    import numpy as np
    import torch

    from src.data.crop import jitter_crop_box

    torch.manual_seed(0)
    box = np.array([300.0, 200.0, 100.0], dtype=np.float32)
    out = np.stack([jitter_crop_box(box) for _ in range(500)])
    assert np.all(np.abs(out[:, :2] - box[:2]) <= 0.02 * 100 + 1e-4)       # centre within +-2% of the side
    assert out[:, 2].min() >= 70 - 1e-4 and out[:, 2].max() <= 130 + 1e-4  # side within +-30%
    assert out[:, 2].std() > 5                                             # it does change
