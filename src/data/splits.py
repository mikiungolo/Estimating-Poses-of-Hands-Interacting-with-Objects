"""
Split logic for DexYCB: train/val/test 80/10/10 deterministic per sequence (video), never per frame:
frames of the same video are nearly identical, so a video belongs to one split only.

Two strategies (config.data.split_strategy):
- "hamer_unseen" (default): val and test only with videos that the pretrained HaMeR has NEVER seen.
  HaMeR is trained on the official DexYCB "s0" training split, which takes, for every subject, the
  sequences with index i % 5 != 4 (sorted sequence names): the first 4 of the 5 trials of each of
  the 20 objects. For subject-01 this leaves 20 unseen videos (the 5th trial of each object): 10 go
  to test and 10 to validation (chosen at random with config.seed), the 80 seen ones to training.
  Asked by the TA (Discord, 9/12/2026): "it would be better if you can find a way to select the test
  set taking into account that". It is fine that some objects are not in the test set (TA).
- "random": the 100 videos shuffled with config.seed and cut 80/10/10 (previous behaviour).

Sequence names are saved in dataset/splits/ as .npy, with the strategy in strategy.txt: a saved
split made with another strategy is not reused but recreated.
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

    _save_sequence_splits(splits_dir, train_seqs, val_seqs, test_seqs, "random")
    return train_seqs, val_seqs, test_seqs


HAMER_TRIALS_PER_OBJECT = 5     # DexYCB: every object is grasped in 5 consecutive videos (trials)


def hamer_unseen_sequences(sequences: list[str]) -> list[str]:
    """Videos NOT in HaMeR's training data: index i % 5 == 4 of the sorted names (DexYCB split s0)."""
    ordered = sorted(sequences)
    return [s for i, s in enumerate(ordered) if i % HAMER_TRIALS_PER_OBJECT == HAMER_TRIALS_PER_OBJECT - 1]


def create_unseen_test_splits(
    sequences: list[str],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    splits_dir: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    Split with val and test taken only from the videos HaMeR has never seen (see module docstring).
    Returns (train_seq_names, val_seq_names, test_seq_names).
    """
    n_total = len(sequences)
    n_test, n_val = round(n_total * test_ratio), round(n_total * val_ratio)
    unseen = np.array(hamer_unseen_sequences(sequences))
    if len(unseen) < n_val + n_test:
        raise ValueError(f"only {len(unseen)} videos unseen by HaMeR, {n_val + n_test} needed for val + test")
    np.random.default_rng(seed).shuffle(unseen)
    test_seqs = sorted(unseen[:n_test].tolist())
    val_seqs = sorted(unseen[n_test:n_test + n_val].tolist())
    held_out = set(test_seqs) | set(val_seqs)
    train_seqs = [s for s in sorted(sequences) if s not in held_out]
    _save_sequence_splits(splits_dir, train_seqs, val_seqs, test_seqs, "hamer_unseen")
    return train_seqs, val_seqs, test_seqs


def _save_sequence_splits(splits_dir, train_seqs, val_seqs, test_seqs, strategy: str) -> None:
    if not splits_dir:
        return
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_seqs.npy", np.array(train_seqs))
    np.save(splits_dir / "val_seqs.npy", np.array(val_seqs))
    np.save(splits_dir / "test_seqs.npy", np.array(test_seqs))
    (splits_dir / "strategy.txt").write_text(strategy)
    print(f"Sequence splits ({strategy}) saved to {splits_dir}")
    print(f"  Train: {len(train_seqs)}, Val: {len(val_seqs)}, Test: {len(test_seqs)} sequences")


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
    Get sequence splits: load the saved ones if made with the same strategy, else create them.
    """
    if splits_dir is None:
        splits_dir = Path(config.project_root) / "dataset" / "splits"

    splits_dir = Path(splits_dir)
    strategy = str(config.data.get("split_strategy", "hamer_unseen"))
    strategy_file = splits_dir / "strategy.txt"
    saved = strategy_file.read_text().strip() if strategy_file.exists() else "random"

    if (splits_dir / "train_seqs.npy").exists() and saved == strategy:
        print(f"Loading sequence splits ({strategy}) from {splits_dir}")
        return load_sequence_splits(splits_dir)
    print(f"Creating new sequence splits ({strategy}) in {splits_dir}")
    if strategy == "hamer_unseen":
        return create_unseen_test_splits(
            sequences=sequences,
            val_ratio=config.data.val_split,
            test_ratio=config.data.test_split,
            seed=config.seed,
            splits_dir=splits_dir,
        )
    if strategy == "random":
        return create_sequence_splits(
            sequences=sequences,
            train_ratio=config.data.train_split,
            val_ratio=config.data.val_split,
            test_ratio=config.data.test_split,
            seed=config.seed,
            splits_dir=splits_dir,
        )
    raise ValueError(f"unknown data.split_strategy: {strategy!r} (use 'hamer_unseen' or 'random')")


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