"""
EDA functions for DexYCB dataset exploration.
All outputs are printed or displayed in notebook cells. No files saved.
"""

from pathlib import Path
from typing import Union

from src.data.dexycb_io import (
    build_index,
    list_sequences,
    load_meta,
    load_frame,
    project_points,
    FrameKey,
)


def print_dataset_stats(data_root: Union[str, Path], subject: str) -> None:
    """
    Print dataset statistics: number of sequences, total frames,
    frames per sequence (min/max/mean), cameras per sequence.
    """
    data_root = Path(data_root)
    sequences = list_sequences(data_root, subject)
    index = build_index(data_root, subject)

    print(f"Subject: {subject}")
    print(f"Number of sequences: {len(sequences)}")
    print(f"Total frames (all cameras): {len(index)}")

    if len(sequences) > 0:
        frames_per_seq = []
        for seq in sequences:
            meta = load_meta(data_root, subject, seq)
            frames_per_seq.append(meta["num_frames"])
        print(f"Frames per sequence: min={min(frames_per_seq)}, max={max(frames_per_seq)}, mean={sum(frames_per_seq)/len(frames_per_seq):.1f}")
        print(f"Cameras per sequence: {len(meta['serials'])} (serials: {meta['serials']})")


def print_object_distribution(data_root: Union[str, Path], subject: str) -> None:
    """
    Print distribution of ycb_ids (YCB object identifiers) per sequence
    and frequency of each object.
    """
    data_root = Path(data_root)
    sequences = list_sequences(data_root, subject)

    object_counts = {}
    for seq in sequences:
        meta = load_meta(data_root, subject, seq)
        for obj_id in meta["ycb_ids"]:
            object_counts[obj_id] = object_counts.get(obj_id, 0) + 1

    print("Object distribution (ycb_id -> count):")
    for obj_id in sorted(object_counts.keys()):
        print(f"  {obj_id}: {object_counts[obj_id]} sequences")


def check_reprojection_error(data_root: Union[str, Path], subject: str) -> float:
    """
    Compute mean reprojection error: project joint_3d (mm) with camera intrinsics K
    and compare with joint_2d (pixel).
    """
    data_root = Path(data_root)
    index = build_index(data_root, subject)

    if len(index) == 0:
        print("No frames found")
        return 0.0

    for key in index:  # first frame with an annotated hand (no-hand frames hold -1000 placeholders)
        sample = load_frame(data_root, subject, key)
        if sample["hand_valid"]:
            break
    reproj = project_points(sample["joints_3d"], sample["K"])
    error = (reproj - sample["joints_2d"])
    mean_error = (error[:, 0] ** 2 + error[:, 1] ** 2).mean() ** 0.5
    print(f"Reprojection error (first frame): {mean_error:.4f} pixels")
    return mean_error


def check_hand_valid_fraction(data_root: Union[str, Path], subject: str) -> float:
    """
    Compute fraction of frames with hand_valid=True (hand annotated in this view).
    """
    data_root = Path(data_root)
    index = build_index(data_root, subject)

    if len(index) == 0:
        print("No frames found")
        return 0.0

    valid_count = 0
    for key in index[:100]:  # sample first 100 frames for speed
        sample = load_frame(data_root, subject, key, load_rgb=False, load_depth=False)
        if sample["hand_valid"]:
            valid_count += 1

    fraction = valid_count / min(100, len(index))
    print(f"Hand valid fraction (sample): {fraction:.3f}")
    return fraction


