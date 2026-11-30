#!/usr/bin/env python3
"""
Step 0 - Make the MANO model loadable on recent Python (run once).

The official MANO_RIGHT.pkl / MANO_LEFT.pkl contain `chumpy` objects; chumpy does not
install on Python >= 3.11 (Colab uses 3.13). This script reads them without chumpy and
saves NumPy-only copies next to them, in config.mano_dir (your Drive):

    MANO_RIGHT.pkl -> MANO_RIGHT_clean.pkl
    MANO_LEFT.pkl  -> MANO_LEFT_clean.pkl

Usage (from the repository root):
    python scripts/convert_mano.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf  # noqa: E402

from src.utils.mano import load_mano_params, mano_forward_np, save_clean_params  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Save chumpy-free copies of the MANO models")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--force", action="store_true", help="Overwrite existing clean files")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    mano_dir = Path(OmegaConf.to_container(config, resolve=True)["mano_dir"])

    converted = 0
    for side in ("RIGHT", "LEFT"):
        src = mano_dir / f"MANO_{side}.pkl"
        dst = mano_dir / f"MANO_{side}_clean.pkl"
        if not src.exists():
            print(f"[mano] {src.name} not found in {mano_dir} (skipped)")
            continue
        if dst.exists() and not args.force:
            print(f"[mano] {dst.name} already exists")
        else:
            save_clean_params(src, dst)
            print(f"[mano] {src.name} -> {dst.name}")

        # sanity check: the clean copy loads with plain pickle and gives a valid hand
        verts, joints = mano_forward_np(load_mano_params(dst), [0.0] * 48, [0.0] * 10)
        length_mm = float(((joints[12] - joints[0]) ** 2).sum() ** 0.5 * 1000)
        print(f"       check: {verts.shape[0]} vertices, wrist->middle fingertip {length_mm:.0f} mm")
        converted += 1

    if converted == 0:
        sys.exit("[mano] no MANO file found: upload MANO_RIGHT.pkl (and MANO_LEFT.pkl) first")


if __name__ == "__main__":
    main()
