"""Tests for the sequence splits (src/data/splits.py)."""
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from src.data.splits import get_sequence_splits, hamer_unseen_sequences

SEQS = [f"20200709_{i:06d}" for i in range(100)]          # 20 objects x 5 trials, sorted by time


def _config(strategy="hamer_unseen"):
    return OmegaConf.create({"seed": 42, "project_root": ".",
                             "data": {"split_strategy": strategy, "train_split": 0.8,
                                      "val_split": 0.1, "test_split": 0.1}})


def test_unseen_are_the_fifth_trial_of_each_object():
    unseen = hamer_unseen_sequences(SEQS[::-1])               # order of the input does not matter
    assert unseen == [SEQS[i] for i in range(4, 100, 5)] and len(unseen) == 20


def test_val_and_test_only_unseen_80_10_10(tmp_path):
    train, val, test = get_sequence_splits(SEQS, _config(), tmp_path)
    unseen = set(hamer_unseen_sequences(SEQS))
    assert (len(train), len(val), len(test)) == (80, 10, 10)
    assert set(val) <= unseen and set(test) <= unseen and not set(val) & set(test)
    assert not set(train) & unseen                             # all 80 training videos were seen by HaMeR
    assert sorted(train + val + test) == SEQS
    assert (tmp_path / "strategy.txt").read_text() == "hamer_unseen"


def test_deterministic_and_reloaded(tmp_path):
    first = get_sequence_splits(SEQS, _config(), tmp_path / "a")
    again = get_sequence_splits(SEQS, _config(), tmp_path / "b")
    reloaded = get_sequence_splits(SEQS, _config(), tmp_path / "a")
    assert first == again == reloaded


def test_split_of_another_strategy_is_recreated(tmp_path):
    old = get_sequence_splits(SEQS, _config("random"), tmp_path)
    new = get_sequence_splits(SEQS, _config("hamer_unseen"), tmp_path)
    assert old[2] != new[2]
    assert set(new[2]) <= set(hamer_unseen_sequences(SEQS))


def test_old_split_without_strategy_file_is_recreated(tmp_path):
    for name, seqs in (("train", SEQS[:80]), ("val", SEQS[80:90]), ("test", SEQS[90:])):
        np.save(tmp_path / f"{name}_seqs.npy", np.array(seqs))
    _, _, test = get_sequence_splits(SEQS, _config(), tmp_path)
    assert set(test) <= set(hamer_unseen_sequences(SEQS))
