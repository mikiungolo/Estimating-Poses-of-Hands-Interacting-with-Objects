"""
Install the official pretrained HaMeR (github.com/geopavlakos/hamer) for Task 2 (notebook cell 3.1).

    python scripts/setup_hamer.py --config configs/config.yaml

Only what the model needs is installed (no hand detector, no demo, no training code):
1. the official code is cloned into config.hamer.code_dir (Colab local disk);
2. its Python dependencies: pytorch-lightning, smplx 0.1.28, yacs, timm, einops, pyrender, trimesh;
3. the pretrained weights (hamer_demo_data.tar.gz, ~6 GB) are downloaded ONCE into
   config.hamer.weights_archive (your Drive) and extracted into code_dir at every session;
4. HaMeR loads MANO with smplx, which unpickles the original MANO_RIGHT.pkl and would need
   `chumpy` (does not install on recent Python, as in Part 1): a copy with plain NumPy
   arrays and the original keys is written where HaMeR looks for it.
Every step is skipped when already done.
"""
from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.utils.mano import _chumpy_stub, _to_numpy  # noqa: E402

PACKAGES = ["pytorch-lightning", "smplx==0.1.28", "yacs", "timm", "einops", "pyrender", "trimesh"]


def run(cmd: str) -> None:
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


def mano_without_chumpy(src: Path, dst: Path) -> None:
    """Original MANO pickle -> same dict (same keys, as smplx expects) with NumPy arrays."""
    with _chumpy_stub(), src.open("rb") as f:
        raw = pickle.load(f, encoding="latin1")
    clean = {k: v if isinstance(v, (str, int, float)) or hasattr(v, "toarray") else _to_numpy(v)
             for k, v in raw.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        pickle.dump(clean, f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", default="configs/config.yaml")
    config = load_config(parser.parse_args().config)
    hcfg = config.hamer
    code_dir, archive = Path(hcfg.code_dir), Path(hcfg.weights_archive)

    if not (code_dir / "hamer").exists():
        run(f"git clone -q --depth 1 {hcfg.repo_url} {code_dir}")
    run(f"{sys.executable} -m pip install -q " + " ".join(f"'{p}'" for p in PACKAGES))

    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        run(f"wget -q -O {archive}.part {hcfg.weights_url} && mv {archive}.part {archive}")
    if not Path(hcfg.pretrained_path).exists():
        run(f"cd {code_dir} && tar --warning=no-unknown-keyword --exclude='.*' -xzf {archive}")

    mano_dst = code_dir / "_DATA" / "data" / "mano" / "MANO_RIGHT.pkl"
    if not mano_dst.exists():
        mano_src = Path(config.mano_dir) / "MANO_RIGHT.pkl"
        if not mano_src.exists():
            # the ORIGINAL file is needed: smplx expects its original keys, which the
            # MANO_RIGHT_clean.pkl copy of Part 1 (scripts/convert_mano.py) renames
            sys.exit(f"{mano_src} not found: upload the original MANO_RIGHT.pkl "
                     "(mano.is.tue.mpg.de) into your Drive, folder HOI_Project/mano")
        mano_without_chumpy(mano_src, mano_dst)

    print(f"HaMeR ready: code {code_dir}, weights {hcfg.pretrained_path} "
          f"(archive in your Drive: {archive.stat().st_size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
