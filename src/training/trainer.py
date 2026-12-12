"""
Generic Training Loop for HaMeR/HOI.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import math

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.utils.checkpoint import resume_from_checkpoint
from src.utils.metrics import hand_errors, summarize


class Trainer:
    """
    Training loop with:
    - Mixed precision (AMP)
    - Gradient accumulation
    - Checkpoint saving (best.pth + periodic, old periodic deleted)
    - Resume support
    - Cosine LR scheduler with warmup
    - Console logging (no W&B)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        config: DictConfig,
        device: torch.device,
        compute_metrics_fn: Callable = None,
        checkpoint_dir: str | None = None,
        train_cfg: DictConfig | None = None,
    ):
        """
        Args:
            checkpoint_dir: where THIS model saves/resumes its checkpoints, e.g.
                f"{config.checkpoint_dir}/{config.train.hamer.checkpoint_subdir}".
                One folder per model, so a run never resumes from another model.
            train_cfg: training section of this model, e.g. config.train.hamer
                (config.train holds one sub-section per model).
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config
        self.device = device
        self.compute_metrics_fn = compute_metrics_fn

        self.train_cfg = train_cfg if train_cfg is not None else config.train
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.train_cfg.get("mixed_precision", True))
        self.grad_accum_steps = self.train_cfg.get("grad_accum_steps", 1)
        self.clip_grad_norm = self.train_cfg.get("clip_grad_norm", 1.0)

        self.checkpoint_dir = Path(checkpoint_dir or config.checkpoint_dir)
        self.save_every = self.train_cfg.get("save_every", 5)

        self.start_epoch, _ = resume_from_checkpoint(
            self.checkpoint_dir, model, optimizer
        )

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """One training epoch with mixed precision and gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        component_sums = {
            'l3d_abs': 0.0, 'l3d_rel': 0.0, 'l2d': 0.0,
            'lmano_rot': 0.0, 'lmano_betas': 0.0, 'lmano_betas_reg': 0.0
        }
        num_batches = 0

        for step, batch in enumerate(self.train_loader):
            # Move batch to device
            batch_dev = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Forward with mixed precision
            with torch.cuda.amp.autocast(enabled=True):
                pred = self.model(batch_dev)
                loss_dict = self.loss_fn(pred, batch_dev)
                loss = loss_dict['loss']

            # Backward with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient accumulation: step optimizer every grad_accum_steps
            if (step + 1) % self.grad_accum_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Accumulate for epoch average
            total_loss += loss.item()
            for k in component_sums:
                if k in loss_dict:
                    component_sums[k] += loss_dict[k].item()
            num_batches += 1

        # Logging to console
        n = max(num_batches, 1)
        avg_loss = total_loss / n
        avg_components = {k: v / n for k, v in component_sums.items()}
        print(f"Epoch {epoch} Train: loss={avg_loss:.4f} "
              f"l3d_abs={avg_components['l3d_abs']:.4f} "
              f"l3d_rel={avg_components['l3d_rel']:.4f} "
              f"l2d={avg_components['l2d']:.4f} "
              f"lmano_rot={avg_components['lmano_rot']:.4f} "
              f"lmano_betas={avg_components['lmano_betas']:.4f}")

        return {'loss': avg_loss, **avg_components}

    @torch.no_grad()
    def validate(self, epoch: int) -> dict[str, float]:
        """Validation loop using hand_errors + summarize from metrics."""
        self.model.eval()
        all_errors = []

        for batch in self.val_loader:
            batch_dev = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            with torch.cuda.amp.autocast(enabled=True):
                pred = self.model(batch_dev)
            # hand_errors uses hand_visible mask internally
            all_errors.append(hand_errors(pred, batch_dev))

        # summarize aggregates per-sample errors -> 8 Table 1 metrics
        metrics = summarize(all_errors)

        # Console logging (only Table 1 metrics)
        table1_keys = ['MPVPE', 'RRV', 'PAV', 'AUCV', 'MPJPE', 'RRJ', 'PAJ', 'AUCJ']
        val_str = " | ".join(f"{k}={metrics.get(k, float('nan')):.2f}" for k in table1_keys)
        print(f"Epoch {epoch} Val: {val_str}")

        return metrics

    def fit(self, epochs: int, run_name: str = None) -> None:
        """Full training loop with cosine LR scheduler + warmup."""
        # LR Scheduler: cosine annealing with warmup
        warmup_epochs = self.train_cfg.get("warmup_epochs", 5)

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs  # linear warmup
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))  # cosine decay

        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # Ensure checkpoint directory exists
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        best_metric = float('inf')  # lower MPJPE = better

        print(f"\n{'='*60}")
        print(f"Starting training for {epochs} epochs (resume from epoch {self.start_epoch})")
        print(f"Checkpoint dir: {self.checkpoint_dir}")
        print(f"{'='*60}\n")

        for epoch in range(self.start_epoch, epochs):
            print(f"\n{'='*50}")
            print(f"EPOCH {epoch+1}/{epochs}")
            print(f"{'='*50}")

            # Training
            train_metrics = self.train_epoch(epoch)

            # Validation
            val_metrics = self.validate(epoch)

            # Scheduler step
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            print(f"LR: {current_lr:.2e}")

            # Checkpointing
            current_mpjpe = val_metrics.get('MPJPE', float('inf'))

            # Save best.pth if validation MPJPE improves
            if current_mpjpe < best_metric:
                best_metric = current_mpjpe
                best_path = self.checkpoint_dir / "best.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scaler_state_dict': self.scaler.state_dict(),
                    'best_metric': best_metric,
                }, best_path)
                print(f"  ✓ Nuovo BEST salvato: {best_path} (MPJPE={best_metric:.2f})")

            # Save periodic checkpoint every save_every epochs (overwrites previous)
            if (epoch + 1) % self.save_every == 0:
                periodic_path = self.checkpoint_dir / f"epoch_{(epoch+1):03d}.pth"
                # Delete old periodic checkpoint
                for old in self.checkpoint_dir.glob("epoch_*.pth"):
                    if old != periodic_path:
                        old.unlink()
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scaler_state_dict': self.scaler.state_dict(),
                    'best_metric': best_metric,
                }, periodic_path)
                print(f"  ✓ Checkpoint periodico: {periodic_path}")

        print(f"\n{'='*60}")
        print(f"Training completato. Best MPJPE validation: {best_metric:.2f}")
        print(f"Best checkpoint: {self.checkpoint_dir / 'best.pth'}")
        print(f"{'='*60}\n")
