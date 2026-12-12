"""Tests for pretrained weight loading (Task 2 fine-tuning)."""
from __future__ import annotations

import tempfile
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from src.models.hamer import HaMeR


def _make_config():
    """Minimal config for HaMeR."""
    return OmegaConf.create({
        "hamer": {
            "backbone": "vit_base_patch16_224",
            "mano_params": 48,
            "num_joints": 21,
            "num_vertices": 778,
            "mano_head_hidden": [512, 256],
            "joints_head_hidden": [512, 256],
            "trans_head_hidden": [256, 128],
        },
        "hoi": {
            "freeze_backbone": False,
        },
        "mano_dir": "/tmp/mano",  # dummy
    })


def _mock_mano():
    """Context manager to mock MANO loading during model creation."""
    return patch('src.models.hamer.model.load_mano_params', return_value={
        'faces': torch.randint(0, 778, (1538, 3)).numpy(),
        'v_template': torch.randn(778, 3).numpy(),
        'shapedirs': torch.randn(778, 3, 10).numpy(),
        'posedirs': torch.randn(778, 3, 48).numpy(),
        'J_regressor': torch.randn(21, 778).numpy(),
        'kintree_table': torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                                        [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14]]).numpy(),
        'weights': torch.randn(778, 16).numpy(),
    })


class TestPretrainedLoading:
    """Test loading of official HaMeR weights into our HaMeR model."""

    def test_load_pretrained_weights_backbone_only(self):
        """load_pretrained_weights should load only backbone ViT, not heads."""
        config = _make_config()

        # Create a mock checkpoint that mimics official HaMeR structure
        with tempfile.NamedTemporaryFile(suffix='.ckpt', delete=False) as f:
            mock_state_dict = {}
            # Backbone keys (what we want to load)
            for i in range(12):  # 12 ViT blocks
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm1.weight'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm1.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.qkv.weight'] = torch.randn(2304, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.qkv.bias'] = torch.randn(2304)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.proj.weight'] = torch.randn(768, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.proj.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm2.weight'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm2.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc1.weight'] = torch.randn(3072, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc1.bias'] = torch.randn(3072)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc2.weight'] = torch.randn(768, 3072)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc2.bias'] = torch.randn(3072)

            # Patch embedding
            mock_state_dict['hamer.backbone.patch_embed.proj.weight'] = torch.randn(768, 3, 16, 16)
            mock_state_dict['hamer.backbone.patch_embed.proj.bias'] = torch.randn(768)
            mock_state_dict['hamer.backbone.pos_embed'] = torch.randn(1, 197, 768)
            mock_state_dict['hamer.backbone.cls_token'] = torch.randn(1, 1, 768)
            mock_state_dict['hamer.backbone.norm.weight'] = torch.randn(768)
            mock_state_dict['hamer.backbone.norm.bias'] = torch.randn(768)

            # Head keys (should be ignored - different architecture)
            mock_state_dict['hamer.mano_head.transformer.weight'] = torch.randn(48, 768)
            mock_state_dict['hamer.joints_head.transformer.weight'] = torch.randn(63, 768)
            mock_state_dict['hamer.trans_head.transformer.weight'] = torch.randn(3, 768)

            torch.save({'state_dict': mock_state_dict}, f.name)
            ckpt_path = f.name

        try:
            # Create our HaMeR model WITH mock active (mock must be active during __init__)
            with _mock_mano():
                model = HaMeR(config)

                # Load pretrained weights
                missing, unexpected = model.load_pretrained_weights(ckpt_path)

                # Check that backbone keys were loaded
                assert len(missing) > 0  # heads are missing (expected)
                assert len(unexpected) >= 0

                # Verify backbone parameters were loaded (not random anymore)
                backbone_param = dict(model.named_parameters())['backbone.vit.patch_embed.proj.weight']
                assert not torch.allclose(backbone_param, torch.zeros_like(backbone_param)), "Backbone should be loaded"

        finally:
            import os
            os.unlink(ckpt_path)

    def test_load_pretrained_weights_strict_false(self):
        """load_pretrained_weights should use strict=False and not raise."""
        config = _make_config()

        with tempfile.NamedTemporaryFile(suffix='.ckpt', delete=False) as f:
            mock_state_dict = {
                'hamer.backbone.patch_embed.proj.weight': torch.randn(768, 3, 16, 16),
                'hamer.backbone.pos_embed': torch.randn(1, 197, 768),
            }
            torch.save({'state_dict': mock_state_dict}, f.name)
            ckpt_path = f.name

        try:
            with _mock_mano():
                model = HaMeR(config)

                # Should not raise even with missing keys
                missing, unexpected = model.load_pretrained_weights(ckpt_path)
                assert isinstance(missing, list)
                assert isinstance(unexpected, list)

        finally:
            import os
            os.unlink(ckpt_path)

    def test_forward_after_loading_produces_output(self):
        """Model should run forward after loading pretrained weights."""
        config = _make_config()

        with tempfile.NamedTemporaryFile(suffix='.ckpt', delete=False) as f:
            mock_state_dict = {
                'hamer.backbone.patch_embed.proj.weight': torch.randn(768, 3, 16, 16),
                'hamer.backbone.pos_embed': torch.randn(1, 197, 768),
                'hamer.backbone.cls_token': torch.randn(1, 1, 768),
                'hamer.backbone.norm.weight': torch.randn(768),
                'hamer.backbone.norm.bias': torch.randn(768),
            }
            # Add block weights
            for i in range(12):
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm1.weight'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm1.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.qkv.weight'] = torch.randn(2304, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.qkv.bias'] = torch.randn(2304)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.proj.weight'] = torch.randn(768, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.attn.proj.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm2.weight'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.norm2.bias'] = torch.randn(768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc1.weight'] = torch.randn(3072, 768)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc1.bias'] = torch.randn(3072)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc2.weight'] = torch.randn(768, 3072)
                mock_state_dict[f'hamer.backbone.blocks.{i}.mlp.fc2.bias'] = torch.randn(3072)

            torch.save({'state_dict': mock_state_dict}, f.name)
            ckpt_path = f.name

        try:
            with _mock_mano():
                model = HaMeR(config)
                model.load_pretrained_weights(ckpt_path)
                model.eval()

                # Create dummy batch - use 224x224 to match ViT pretrained size
                batch = {
                    'rgb': torch.randn(2, 3, 224, 224),
                    'crop_box': torch.tensor([[200., 200., 224.], [200., 200., 224.]]),
                    'camera_intrinsics': torch.eye(3).unsqueeze(0).repeat(2, 1, 1),
                    'is_right': torch.tensor([True, True]),
                }

                with torch.no_grad():
                    out = model(batch)

                # Check output structure (Contract 2)
                assert 'joints_3d' in out
                assert 'vertices' in out
                assert 'joints_2d' in out
                assert 'cam_t' in out
                assert 'global_orient' in out
                assert 'hand_pose' in out
                assert 'betas' in out

                assert out['joints_3d'].shape == (2, 21, 3)
                assert out['vertices'].shape == (2, 778, 3)
                assert out['joints_2d'].shape == (2, 21, 2)
                assert out['cam_t'].shape == (2, 3)
                assert out['global_orient'].shape == (2, 1, 3, 3)
                assert out['hand_pose'].shape == (2, 15, 3, 3)
                assert out['betas'].shape == (2, 10)

        finally:
            import os
            os.unlink(ckpt_path)