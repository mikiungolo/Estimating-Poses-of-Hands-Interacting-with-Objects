#!/usr/bin/env python3
"""
Active object for every frame of the subject (Part 1, run once, ~5-10 min on Colab).

For every (sequence, frame):
  1. take one camera view where the hand is annotated (the hand-object distance in 3D
     does not depend on the camera: 1 view per frame is enough)
  2. rebuild the hand mesh with MANO (DexYCB settings, millimeters)
  3. measure the distance between the hand and EVERY object on the table
  4. active object = the closest object if its distance < threshold, else none

Output (config.active_object.output, default <Drive>/HOI_Project/outputs/active_object.npz),
one row per (sequence, frame):
    sequence, frame, serial (view used, "" if the hand is not annotated in any view)
    hand_valid        bool
    ycb_ids           (N, 8) int, objects on the table (padded with -1)
    obj_dist_mm       (N, 8) float32, hand distance to each of them
                      (nan for padding and for objects without a pose in that frame)
    min_dist_mm       float32, distance to the closest object (nan without hand)
    active_ycb_id     int, active object or -1
    grasped_id        int, object that DexYCB marks as grasped (meta.yml), for comparison
    threshold_mm

Usage (from the repository root):
    python scripts/compute_active_object.py --config configs/config.yaml
    python scripts/compute_active_object.py --max-sequences 2      # quick test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.data.dexycb_io import (  # noqa: E402
    YCB_CLASSES,
    FrameKey,
    list_sequences,
    load_frame,
    load_meta,
)
from src.utils.contact import (  # noqa: E402
    NO_OBJECT,
    ObjectSurface,
    contact_statistics,
    select_active_object,
)
from src.utils.mano import load_mano_params, mano_file, mano_from_sample  # noqa: E402
from src.utils.objects import is_valid_pose, ycb_surface_points  # noqa: E402

MAX_OBJECTS = 8


def first_valid_view(data_root, subject, sequence, serials, frame):
    """load_frame() of the first camera where the hand is annotated (None if none)."""
    for serial in serials:
        sample = load_frame(data_root, subject, FrameKey(sequence, serial, frame), load_rgb=False)
        if sample["hand_valid"]:
            return sample
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute the active object of every frame")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--threshold", type=float, default=None, help="mm (default: config)")
    parser.add_argument("--output", default=None, help="output .npz (default: config)")
    parser.add_argument("--max-sequences", type=int, default=None, help="quick test")
    args = parser.parse_args()

    config = OmegaConf.create(OmegaConf.to_container(OmegaConf.load(args.config), resolve=True))
    threshold = args.threshold if args.threshold is not None else float(config.active_object.threshold_mm)
    n_samples = int(config.active_object.surface_samples)
    output = Path(args.output or config.active_object.output)
    data_root, subject = config.data_root, config.dexycb.subject

    mano = {side: load_mano_params(mano_file(config.mano_dir, side))
            for side in ("right", "left") if mano_file(config.mano_dir, side).exists()}
    if "right" not in mano:
        sys.exit(f"MANO_RIGHT not found in {config.mano_dir}: run scripts/convert_mano.py first")

    surfaces: dict[int, ObjectSurface] = {}  # one KD-tree per YCB object, built once

    def surface(ycb_id: int) -> ObjectSurface:
        if ycb_id not in surfaces:
            surfaces[ycb_id] = ObjectSurface(ycb_surface_points(data_root, YCB_CLASSES[ycb_id], n_samples))
        return surfaces[ycb_id]

    rows = {k: [] for k in ("sequence", "frame", "serial", "hand_valid", "ycb_ids",
                            "obj_dist_mm", "min_dist_mm", "active_ycb_id", "grasped_id")}
    start = time.time()
    for seq in tqdm(list_sequences(data_root, subject)[: args.max_sequences], desc="sequences"):
        meta = load_meta(data_root, subject, seq)
        side = meta["mano_sides"][0]
        if side not in mano:
            sys.exit(f"Sequence {seq} has a {side} hand: upload MANO_{side.upper()}.pkl")
        ycb_ids = np.asarray(meta["ycb_ids"], dtype=np.int64)
        padded_ids = np.full(MAX_OBJECTS, -1, dtype=np.int64)
        padded_ids[: len(ycb_ids)] = ycb_ids

        for frame in range(meta["num_frames"]):
            sample = first_valid_view(data_root, subject, seq, meta["serials"], frame)
            dist = np.full(MAX_OBJECTS, np.nan, dtype=np.float32)
            if sample is None:
                active, closest = NO_OBJECT, np.nan
            else:
                verts, _ = mano_from_sample(mano[side], sample)
                # objects without a pose in this frame (all zeros in DexYCB) -> distance unknown
                d = np.array([
                    surface(int(oid)).distance(verts, pose) if is_valid_pose(pose) else np.nan
                    for oid, pose in zip(ycb_ids, sample["obj_poses"], strict=True)
                ])
                dist[: len(d)] = d
                active, closest = select_active_object(d, ycb_ids, threshold)

            rows["sequence"].append(seq)
            rows["frame"].append(frame)
            rows["serial"].append(sample["key"].serial if sample else "")
            rows["hand_valid"].append(sample is not None)
            rows["ycb_ids"].append(padded_ids)
            rows["obj_dist_mm"].append(dist)
            rows["min_dist_mm"].append(closest)
            rows["active_ycb_id"].append(active)
            rows["grasped_id"].append(int(ycb_ids[meta["ycb_grasp_ind"]]))

    table = {
        "sequence": np.asarray(rows["sequence"]),
        "frame": np.asarray(rows["frame"], dtype=np.int64),
        "serial": np.asarray(rows["serial"]),
        "hand_valid": np.asarray(rows["hand_valid"], dtype=bool),
        "ycb_ids": np.stack(rows["ycb_ids"]),
        "obj_dist_mm": np.stack(rows["obj_dist_mm"]),
        "min_dist_mm": np.asarray(rows["min_dist_mm"], dtype=np.float32),
        "active_ycb_id": np.asarray(rows["active_ycb_id"], dtype=np.int64),
        "grasped_id": np.asarray(rows["grasped_id"], dtype=np.int64),
        "threshold_mm": np.asarray(threshold),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **table)

    stats = contact_statistics(table)
    print(f"\nSaved {output} ({len(table['frame'])} frames, {(time.time() - start) / 60:.1f} min)")
    for k, v in stats.items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
