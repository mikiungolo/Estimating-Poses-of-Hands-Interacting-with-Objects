"""
Generic training loop (HaMeR fine-tuning in Task 2, HOI model in Part 3).

- Mixed precision (AMP) on GPU, gradient accumulation, gradient clipping.
- Learning rate updated at EVERY optimizer step: linear warmup for `warmup_steps`, then cosine
  decay to 0 at the end of training (with few long epochs an epoch-level schedule would change
  the learning rate only 2-3 times, and an epoch-level warmup longer than the run never ends).
- Validation at the end of every epoch with the Table 1 metrics (src/utils/metrics.py);
  best.pth = lowest validation MPJPE. The TEST split is never used here.
- Light checkpoints: only the parameters being trained (requires_grad=True) are saved. For the
  fine-tuning of HaMeR (~670 M parameters) a full model + optimizer checkpoint would be ~8 GB.
    best.pth  trained weights of the best epoch (for the final test evaluation)
    last.pth  trained weights + optimizer + scaler + scheduler + epoch (to resume after a Colab
              disconnection: a new Trainer on the same checkpoint_dir continues from there)

Options of the training section (config.train.<model>):
    mixed_precision, grad_accum_steps, clip_grad_norm, warmup_steps,
    max_train_batches / max_val_batches (optional, only for quick checks: stop each epoch early)
    log_every (optional, default 200): print running loss, lr and s/batch every N batches
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.utils.metrics import HAND_METRIC_KEYS, hand_errors, summarize


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Weights of the parameters being trained (requires_grad=True), on CPU."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load weights saved by trainable_state_dict(); the other parameters keep their values."""
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise KeyError(f"checkpoint has weights the model does not have: {result.unexpected_keys[:5]}")


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        config: DictConfig,
        device: torch.device,
        compute_metrics_fn: Callable | None = None,
        checkpoint_dir: str | None = None,
        train_cfg: DictConfig | None = None,
    ):
        """
        Args:
            compute_metrics_fn: optional f(model, loader, device) -> metrics dict used for validation
                instead of the default Table 1 hand metrics.
            checkpoint_dir: where THIS model saves and resumes, e.g.
                f"{config.checkpoint_dir}/{config.train.hamer.checkpoint_subdir}".
            train_cfg: training section of this model, e.g. config.train.hamer.
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config
        self.device = torch.device(device)
        self.compute_metrics_fn = compute_metrics_fn

        self.train_cfg = train_cfg if train_cfg is not None else config.train
        self.use_amp = bool(self.train_cfg.get("mixed_precision", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.grad_accum_steps = int(self.train_cfg.get("grad_accum_steps", 1))
        self.clip_grad_norm = self.train_cfg.get("clip_grad_norm", 1.0)
        self.warmup_steps = int(self.train_cfg.get("warmup_steps", 0))
        self.max_train_batches = self.train_cfg.get("max_train_batches", None)
        self.log_every = int(self.train_cfg.get("log_every", 200))   # print the running loss every N batches
        self.max_val_batches = self.train_cfg.get("max_val_batches", None)

        self.checkpoint_dir = Path(checkpoint_dir or config.checkpoint_dir)
        self.start_epoch = 0
        self.best_metric = float("inf")
        self._scheduler_state = None
        self._resume()

    # ------------------------------------------------------------------ checkpoints
    def _save(self, name: str, epoch: int, scheduler=None, full: bool = False) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt = {"epoch": epoch, "best_metric": self.best_metric,
                "model_state_dict": trainable_state_dict(self.model)}
        if full:
            ckpt.update(optimizer_state_dict=self.optimizer.state_dict(),
                        scaler_state_dict=self.scaler.state_dict(),
                        scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None)
        path = self.checkpoint_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(ckpt, tmp)          # write then rename: an interrupted save never corrupts the file
        tmp.replace(path)
        return path

    def _resume(self) -> None:
        last = self.checkpoint_dir / "last.pth"
        if not last.exists():
            print(f"No checkpoint in {self.checkpoint_dir}: starting from the pretrained weights.")
            return
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        load_trainable_state_dict(self.model, ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self._scheduler_state = ckpt.get("scheduler_state_dict")
        self.best_metric = ckpt.get("best_metric", float("inf"))
        self.start_epoch = ckpt["epoch"] + 1
        print(f"Resuming from {last}: next epoch {self.start_epoch}, best val MPJPE {self.best_metric:.2f}")

    # ------------------------------------------------------------------ schedule
    def make_scheduler(self, epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
        """Linear warmup for warmup_steps optimizer steps, then cosine decay to 0 at the last step."""
        batches = len(self.train_loader)
        if self.max_train_batches:
            batches = min(batches, int(self.max_train_batches))
        total = max(1, epochs * math.ceil(batches / self.grad_accum_steps))
        warmup = min(self.warmup_steps, total - 1)

        def lr_factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)

    # ------------------------------------------------------------------ loops
    def train_epoch(self, epoch: int, scheduler=None) -> dict[str, float]:
        """One epoch; the optimizer (and the scheduler) step every grad_accum_steps batches."""
        self.model.train()
        sums: dict[str, float] = {}
        n_batches = len(self.train_loader)
        if self.max_train_batches:
            n_batches = min(n_batches, int(self.max_train_batches))
        start = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            if step >= n_batches:
                break
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                pred = self.model(batch)
            loss_dict = self.loss_fn(pred, batch)          # losses in float32, outside autocast
            # divide so that the accumulated gradient is the mean over the accumulated batches
            self.scaler.scale(loss_dict["loss"] / self.grad_accum_steps).backward()

            if (step + 1) % self.grad_accum_steps == 0 or step + 1 == n_batches:
                self.scaler.unscale_(self.optimizer)
                if self.clip_grad_norm:
                    params = [p for p in self.model.parameters() if p.grad is not None]
                    torch.nn.utils.clip_grad_norm_(params, self.clip_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

            for k, v in loss_dict.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            if (step + 1) % self.log_every == 0:
                print(f"  epoch {epoch} batch {step + 1}/{n_batches}  loss {sums['loss'] / (step + 1):.4f}  "
                      f"lr {self.optimizer.param_groups[0]['lr']:.2e}  {(time.time() - start) / (step + 1):.2f} s/batch")

        avg = {k: v / max(1, n_batches) for k, v in sums.items()}
        print(f"Epoch {epoch} train ({(time.time() - start) / 60:.1f} min): "
              + "  ".join(f"{k}={v:.4f}" for k, v in avg.items()))
        return avg

    @torch.no_grad()
    def validate(self, epoch: int) -> dict[str, float]:
        """Table 1 hand metrics on the validation split (hand_visible frames only)."""
        if self.compute_metrics_fn is not None:
            metrics = self.compute_metrics_fn(self.model, self.val_loader, self.device)
        else:
            self.model.eval()
            errors = []
            for i, batch in enumerate(self.val_loader):
                if self.max_val_batches and i >= int(self.max_val_batches):
                    break
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    pred = self.model(batch)
                errors.append(hand_errors(pred, batch))
            metrics = summarize(errors)
        print(f"Epoch {epoch} val: " + " | ".join(
            f"{k}={metrics.get(k, float('nan')):.3f}" if k.startswith("AUC") else f"{k}={metrics.get(k, float('nan')):.2f}"
            for k in HAND_METRIC_KEYS))
        return metrics

    def fit(self, epochs: int, run_name: str | None = None) -> None:
        """Train from start_epoch to epochs-1, validating and checkpointing after every epoch."""
        scheduler = self.make_scheduler(epochs)
        if self._scheduler_state is not None:
            scheduler.load_state_dict(self._scheduler_state)
        print(f"\n{'=' * 60}\nTraining {run_name or ''}: epochs {self.start_epoch}..{epochs - 1}, "
              f"checkpoints in {self.checkpoint_dir}\n{'=' * 60}")

        for epoch in range(self.start_epoch, epochs):
            self.train_epoch(epoch, scheduler)
            val = self.validate(epoch)
            mpjpe = val.get("MPJPE", float("inf"))
            if mpjpe < self.best_metric:
                self.best_metric = mpjpe
                print(f"  new best (val MPJPE {mpjpe:.2f}) -> {self._save('best.pth', epoch)}")
            print(f"  resume point -> {self._save('last.pth', epoch, scheduler, full=True)}")

        print(f"Training finished. Best val MPJPE {self.best_metric:.2f}: {self.checkpoint_dir / 'best.pth'}")
