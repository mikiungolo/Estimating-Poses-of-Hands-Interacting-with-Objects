"""
Split logic for DexYCB: train/val/test 80/10/10 deterministic per sequence.
Sequence names saved in dataset/splits/ as .npy (committable).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from src.data.dexycb_io import list_sequences


def create_sequence_splits(
    sequences: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    splits_dir: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    Create deterministic split of sequence names into train/val/test.
    Saves sequence names as .npy files in splits_dir.
    
    Returns:
        (train_seq_names, val_seq_names, test_seq_names)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = np.random.default_rng(seed)
    seqs = np.array(sequences)
    rng.shuffle(seqs)

    n_total = len(seqs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_seqs = seqs[:n_train].tolist()
    val_seqs = seqs[n_train:n_train + n_val].tolist()
    test_seqs = seqs[n_train + n_val:].tolist()

    if splits_dir:
        splits_dir = Path(splits_dir)
        splits_dir.mkdir(parents=True, exist_ok=True)
        np.save(splits_dir / "train_seqs.npy", np.array(train_seqs))
        np.save(splits_dir / "val_seqs.npy", np.array(val_seqs))
        np.save(splits_dir / "test_seqs.npy", np.array(test_seqs))
        print(f"Sequence splits saved to {splits_dir}")
        print(f"  Train: {len(train_seqs)}, Val: {len(val_seqs)}, Test: {len(test_seqs)} sequences")

    return train_seqs, val_seqs, test_seqs


def load_sequence_splits(splits_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Load saved sequence splits."""
    splits_dir = Path(splits_dir)
    train_seqs = np.load(splits_dir / "train_seqs.npy").tolist()
    val_seqs = np.load(splits_dir / "val_seqs.npy").tolist()
    test_seqs = np.load(splits_dir / "test_seqs.npy").tolist()
    return train_seqs, val_seqs, test_seqs


def get_sequence_splits(
    sequences: list[str],
    config: DictConfig,
    splits_dir: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    Get sequence splits: load if exist, else create.
    """
    if splits_dir is None:
        splits_dir = Path(config.project_root) / "dataset" / "splits"

    splits_dir = Path(splits_dir)
    train_file = splits_dir / "train_seqs.npy"

    if train_file.exists():
        print(f"Loading sequence splits from {splits_dir}")
        return load_sequence_splits(splits_dir)
    else:
        print(f"Creating new sequence splits in {splits_dir}")
        return create_sequence_splits(
            sequences=sequences,
            train_ratio=config.data.train_split,
            val_ratio=config.data.val_split,
            test_ratio=config.data.test_split,
            seed=config.seed,
            splits_dir=splits_dir,
        )


def get_split_indices(
    dataset_len: int,
    config: DictConfig,
    splits_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy function for frame-level splits (kept for compatibility).
    """
    if splits_dir is None:
        splits_dir = Path(config.project_root) / "dataset" / "splits"

    splits_dir = Path(splits_dir)
    train_file = splits_dir / "train_indices.npy"

    if train_file.exists():
        print(f"Loading splits from {splits_dir}")
        return load_splits(splits_dir)
    else:
        print(f"Creating new splits in {splits_dir}")
        return create_splits(
            dataset_len=dataset_len,
            train_ratio=config.data.train_split,
            val_ratio=config.data.val_split,
            test_ratio=config.data.test_split,
            seed=config.seed,
            splits_dir=splits_dir,
        )


def load_splits(splits_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved frame-level split indices (legacy)."""
    splits_dir = Path(splits_dir)
    train_idx = np.load(splits_dir / "train_indices.npy")
    val_idx = np.load(splits_dir / "val_indices.npy")
    test_idx = np.load(splits_dir / "test_indices.npy")
    return train_idx, val_idx, test_idx


def create_splits(
    dataset_len: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    splits_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy frame-level split creation (kept for compatibility).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = np.random.default_rng(seed)
    indices = np.arange(dataset_len)
    rng.shuffle(indices)

    n_train = int(dataset_len * train_ratio)
    n_val = int(dataset_len * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    if splits_dir:
        splits_dir = Path(splits_dir)
        splits_dir.mkdir(parents=True, exist_ok=True)
        np.save(splits_dir / "train_indices.npy", train_idx)
        np.save(splits_dir / "val_indices.npy", val_idx)
        np.save(splits_dir / "test_indices.npy", test_idx)
        print(f"Splits saved to {splits_dir}")
        print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    return train_idx, val_idx, test_idx