"""Tests for Trainer (Task 2 fine-tuning): schedule, accumulation, light checkpoints, resume."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.models.losses import HaMeRLoss
from src.training.trainer import Trainer, load_trainable_state_dict, trainable_state_dict
from src.utils.metrics import HAND_METRIC_KEYS


class _TinyModel(nn.Module):
    """Returns the PretrainedHaMeR dictionary; the prediction moves with two parameters."""

    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.full((3,), 20.0))     # mm, trained
        self.frozen = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, batch):
        B = batch["joints_3d"].shape[0]
        joints = batch["joints_3d"] + self.offset
        return {
            "joints_3d": joints,
            "vertices": batch["verts_3d"] + self.offset,
            "joints_2d": batch["joints_2d"] + self.offset[:2],
            "global_orient": torch.eye(3).expand(B, 1, 3, 3),
            "hand_pose": torch.eye(3).expand(B, 15, 3, 3),
            "betas": batch["mano_betas"] + self.frozen,
        }


class _TinyDataset(Dataset):
    def __init__(self, length=8):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx)
        return {
            "joints_3d": torch.randn(21, 3, generator=g) * 30.0 + torch.tensor([0.0, 0.0, 800.0]),
            "verts_3d": torch.randn(778, 3, generator=g) * 30.0 + torch.tensor([0.0, 0.0, 800.0]),
            "joints_2d": torch.rand(21, 2, generator=g) * 400.0,
            "mano_rotmat": torch.eye(3).expand(16, 3, 3).clone(),
            "mano_betas": torch.randn(10, generator=g) * 0.5,
            "crop_box": torch.tensor([300.0, 200.0, 256.0]),
            "hand_visible": torch.tensor(idx % 4 != 3),
        }


def _config(**train):
    hamer = {"mixed_precision": False, "grad_accum_steps": 1, "clip_grad_norm": 1.0, "warmup_steps": 2,
             "loss_weights": {"keypoints_3d_abs": 1.0}}
    hamer.update(train)
    return OmegaConf.create({"train": {"hamer": hamer}, "checkpoint_dir": "unused"})


def _trainer(tmpdir, model=None, lr=1e-1, n_train=8, batch_size=2, **train):
    config = _config(**train)
    model = model or _TinyModel()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    return Trainer(model, DataLoader(_TinyDataset(n_train), batch_size=batch_size),
                   DataLoader(_TinyDataset(4), batch_size=2), optimizer, HaMeRLoss(config), config,
                   torch.device("cpu"), checkpoint_dir=tmpdir, train_cfg=config.train.hamer)


class TestTrainer:
    def test_training_reduces_the_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp)
            before = trainer.validate(0)["MPJPE"]
            trainer.fit(3)
            after = trainer.validate(3)["MPJPE"]
            assert after < before

    def test_validate_returns_table1_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = _trainer(tmp).validate(0)
            assert set(HAND_METRIC_KEYS) <= set(metrics)
            assert metrics["MPJPE"] == pytest.approx(math.sqrt(3) * 20.0, rel=1e-4)   # offset (20, 20, 20) mm

    def test_lr_warmup_then_cosine_at_every_step(self):
        """4 optimizer steps per epoch x 2 epochs = 8 steps: warmup 2 steps, then cosine to ~0."""
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp, lr=1.0)
            scheduler = trainer.make_scheduler(epochs=2)
            lrs = []
            for _ in range(8):
                lrs.append(trainer.optimizer.param_groups[0]["lr"])
                trainer.optimizer.step()
                scheduler.step()
            assert lrs[0] == pytest.approx(0.5) and lrs[1] == pytest.approx(1.0)       # warmup
            assert all(a >= b for a, b in zip(lrs[1:], lrs[2:]))                       # then decreasing
            assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-9)

    def test_gradient_accumulation_steps_the_optimizer_less_often(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp, n_train=8, batch_size=2, grad_accum_steps=2)
            scheduler = trainer.make_scheduler(epochs=1)
            trainer.train_epoch(0, scheduler)
            assert scheduler.last_epoch == 2          # 4 batches / 2 = 2 optimizer steps

    def test_max_train_batches_stops_the_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp, n_train=8, batch_size=2, max_train_batches=1)
            scheduler = trainer.make_scheduler(epochs=1)
            trainer.train_epoch(0, scheduler)
            assert scheduler.last_epoch == 1

    def test_checkpoints_hold_only_trained_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            _trainer(tmp).fit(1)
            best = torch.load(Path(tmp) / "best.pth", weights_only=False)
            last = torch.load(Path(tmp) / "last.pth", weights_only=False)
            assert set(best["model_state_dict"]) == {"offset"}                     # frozen param not saved
            assert "optimizer_state_dict" not in best
            assert {"optimizer_state_dict", "scaler_state_dict", "scheduler_state_dict"} <= set(last)

    def test_best_weights_can_be_loaded_into_a_new_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp)
            trainer.fit(2)
            trained = trainable_state_dict(trainer.model)
            fresh = _TinyModel()
            load_trainable_state_dict(fresh, torch.load(Path(tmp) / "last.pth", weights_only=False)["model_state_dict"])
            assert torch.allclose(fresh.offset, trained["offset"])
            with pytest.raises(KeyError):
                load_trainable_state_dict(fresh, {"not_a_parameter": torch.zeros(1)})

    def test_resume_continues_epoch_schedule_and_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = _trainer(tmp)
            first.fit(2)
            resumed = _trainer(tmp)
            assert resumed.start_epoch == 2
            assert resumed.best_metric == pytest.approx(first.best_metric)
            assert torch.allclose(resumed.model.offset, first.model.offset)
            scheduler = resumed.make_scheduler(epochs=4)
            scheduler.load_state_dict(resumed._scheduler_state)
            assert scheduler.last_epoch == 8          # 2 epochs x 4 steps already done

    def test_no_checkpoint_starts_from_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp)
            assert trainer.start_epoch == 0 and trainer.best_metric == float("inf")


def test_log_every_prints_running_loss(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _trainer(tmp, n_train=8, batch_size=2, log_every=2)
        trainer.train_epoch(0, trainer.make_scheduler(epochs=1))
        assert capsys.readouterr().out.count("batch ") == 2     # after batches 2 and 4


class _StopAfter:
    """Wraps a DataLoader and raises after n batches (a Colab disconnection in the middle of an epoch)."""

    def __init__(self, loader, n):
        self.loader, self.n = loader, n

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            if i == self.n:
                raise RuntimeError("disconnected")
            yield batch


def test_validation_every_n_steps_saves_best_and_resume_point(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _trainer(tmp, n_train=8, batch_size=2, val_every_steps=2)   # 4 steps per epoch
        trainer.fit(1)
        out = capsys.readouterr().out
        assert out.count(" val: ") == 2                                     # after step 2 and at the end
        last = torch.load(Path(tmp) / "last.pth", weights_only=False)
        assert last["global_step"] == 4 and last["batches_done"] == 4


def test_resume_in_the_middle_of_an_epoch_skips_the_batches_already_done():
    with tempfile.TemporaryDirectory() as tmp:
        first = _trainer(tmp, n_train=8, batch_size=2, val_every_steps=2)
        first.train_loader = _StopAfter(first.train_loader, 3)               # dies during batch 4
        with pytest.raises(RuntimeError):
            first.fit(2)
        resumed = _trainer(tmp, n_train=8, batch_size=2, val_every_steps=2)
        assert (resumed.start_epoch, resumed.skip_batches, resumed.global_step) == (0, 2, 2)
        resumed.fit(2)
        assert resumed.global_step == 8                                      # 2 epochs x 4 steps, none repeated
        assert torch.load(Path(tmp) / "last.pth", weights_only=False)["epoch"] == 1


def test_same_batch_order_after_resume():
    """The order of an epoch depends only on seed + epoch (shuffled loader)."""
    config = _config()
    ds = _TinyDataset(8)
    orders = []
    for _ in range(2):
        loader = DataLoader(ds, batch_size=2, shuffle=True)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(_TinyModel(), loader, loader, torch.optim.SGD(_TinyModel().parameters(), lr=0.0),
                              HaMeRLoss(config), config, torch.device("cpu"), checkpoint_dir=tmp,
                              train_cfg=config.train.hamer)
            torch.manual_seed(trainer.seed + 1)
            orders.append([b["joints_2d"][:, 0, 0].tolist() for b in loader])
    assert orders[0] == orders[1]
