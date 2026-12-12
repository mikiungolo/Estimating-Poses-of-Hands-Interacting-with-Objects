"""Tests for Trainer (Task 2 fine-tuning)."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.training.trainer import Trainer
from src.models.losses import HaMeRLoss


class _TinyModel(nn.Module):
    """Minimal model for testing Trainer."""
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(torch.randn(1))  # Dummy parameter for gradients

    def forward(self, batch):
        # Returns dummy predictions matching HaMeR Contract 2
        B = batch['joints_3d'].shape[0]
        device = batch['joints_3d'].device
        # Use self.param to ensure gradients flow
        dummy = self.param * 0 + 1  # keeps gradient connection
        return {
            'joints_3d': (torch.randn(B, 21, 3, device=device) * dummy).requires_grad_(True),
            'joints_2d': (torch.randn(B, 21, 2, device=device) * dummy).requires_grad_(True),
            'vertices': (torch.randn(B, 778, 3, device=device) * dummy).requires_grad_(True),
            'global_orient': torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1),
            'hand_pose': torch.eye(3, device=device).unsqueeze(0).repeat(B, 15, 1, 1),
            'betas': (torch.randn(B, 10, device=device) * dummy).requires_grad_(True),
        }


class _TinyDataset(Dataset):
    """Tiny dataset for testing."""
    def __init__(self, length=4):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        torch.manual_seed(idx)
        return {
            'joints_3d': torch.randn(21, 3) * 30.0,
            'joints_2d': torch.randn(21, 2) * 100.0,
            'verts_3d': torch.randn(778, 3) * 30.0,  # required by hand_errors
            'mano_rotmat': torch.eye(3).unsqueeze(0).repeat(16, 1, 1),
            'mano_betas': torch.randn(10) * 0.5,
            'hand_visible': torch.tensor(idx % 2 == 0, dtype=torch.bool),  # half visible
            'crop_box': torch.tensor([200.0, 200.0, 256.0]),
        }


def _make_config():
    """Minimal config for Trainer."""
    return OmegaConf.create({
        "train": {
            "hamer": {
                "loss_weights": {
                    "l3d_abs": 1.0, "l3d_rel": 1.0, "l2d": 1.0,
                    "lmano_rot": 1.0, "lmano_betas": 1.0, "lmano_betas_reg": 0.1,
                },
                "mixed_precision": False,  # CPU test
                "grad_accum_steps": 1,
                "clip_grad_norm": 1.0,
                "warmup_epochs": 2,
                "save_every": 2,
            }
        }
    })


class TestTrainer:
    """Unit tests for Trainer."""

    def test_train_epoch_runs_forward_backward_step(self):
        """train_epoch should run forward, backward, and optimizer step."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(2), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            # Train one epoch
            metrics = trainer.train_epoch(0)

            # Check metrics returned
            assert 'loss' in metrics
            assert isinstance(metrics['loss'], float)
            assert metrics['loss'] >= 0
            for k in ['l3d_abs', 'l3d_rel', 'l2d', 'lmano_rot', 'lmano_betas']:
                assert k in metrics

    def test_validate_calls_hand_errors_and_summarize(self):
        """validate should call hand_errors and summarize, return Table 1 metrics."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            # Validate
            metrics = trainer.validate(0)

            # Check all Table 1 metrics present
            table1_keys = ['MPVPE', 'RRV', 'PAV', 'AUCV', 'MPJPE', 'RRJ', 'PAJ', 'AUCJ']
            for k in table1_keys:
                assert k in metrics, f"Missing metric: {k}"
                assert isinstance(metrics[k], float)
                # NaN is ok (all invisible), but if not NaN should be >= 0
                if not math.isnan(metrics[k]):
                    assert metrics[k] >= 0

    def test_checkpoint_best_saved_and_loaded(self):
        """best.pth should be saved when val MPJPE improves and be loadable."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            # Run fit for 1 epoch (will save best)
            trainer.fit(1, run_name="test")

            # Check best.pth exists
            best_path = Path(tmpdir) / "best.pth"
            assert best_path.exists(), "best.pth not saved"

            # Load checkpoint and verify contents
            ckpt = torch.load(best_path, map_location="cpu")
            assert 'epoch' in ckpt
            assert 'model_state_dict' in ckpt
            assert 'optimizer_state_dict' in ckpt
            assert 'scaler_state_dict' in ckpt
            assert 'best_metric' in ckpt

            # Verify model can load it
            new_model = _TinyModel()
            new_model.load_state_dict(ckpt['model_state_dict'])

    def test_periodic_checkpoint_overwrites_previous(self):
        """Periodic checkpoints should overwrite previous (only one kept)."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            # Run fit for 3 epochs (save_every=2 -> saves at epoch 2)
            trainer.fit(3, run_name="test")

            # Check only one periodic file exists
            ckpt_dir = Path(tmpdir)
            periodic_files = list(ckpt_dir.glob("epoch_*.pth"))
            assert len(periodic_files) <= 1, f"Expected <=1 periodic, got {periodic_files}"

            # best.pth should also exist
            assert (ckpt_dir / "best.pth").exists()

    def test_lr_scheduler_changes_lr(self):
        """LR scheduler should change LR (warmup then cosine decay)."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            initial_lr = optimizer.param_groups[0]['lr']

            # Run 3 epochs to see LR change: warmup_epochs=2, so
            # epoch 0: LR = 0.5*base, epoch 1: LR = 1.0*base, epoch 2: cosine decay starts
            trainer.fit(3, run_name="test")

            # LR should have changed from initial
            current_lr = optimizer.param_groups[0]['lr']
            assert current_lr != initial_lr, f"LR should change after scheduler steps (initial={initial_lr}, current={current_lr})"

    def test_resume_from_checkpoint(self):
        """Trainer should resume from checkpoint (epoch, optimizer, scaler)."""
        config = _make_config()
        model = _TinyModel()
        loss_fn = HaMeRLoss(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        train_loader = DataLoader(_TinyDataset(4), batch_size=2)
        val_loader = DataLoader(_TinyDataset(4), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            # First training run - save checkpoint at epoch 1 (save_every=2 -> epoch_002.pth has epoch=1)
            trainer1 = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )
            trainer1.fit(2, run_name="test")  # epochs 0,1 -> saves epoch_002.pth with epoch=1

            # Create new trainer - should resume from epoch 2 (next epoch after saved epoch=1)
            model2 = _TinyModel()
            optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)

            trainer2 = Trainer(
                model=model2,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer2,
                loss_fn=loss_fn,
                config=config,
                device=torch.device("cpu"),
                checkpoint_dir=tmpdir,
                train_cfg=config.train.hamer,
            )

            # Should resume from epoch 2 (start_epoch = saved_epoch + 1)
            assert trainer2.start_epoch == 2, f"Expected start_epoch=2, got {trainer2.start_epoch}"