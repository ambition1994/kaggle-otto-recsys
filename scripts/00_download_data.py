"""Download optimized OTTO Parquet dataset from Kaggle."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from otto_recsys.config import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OTTO Parquet dataset via Kaggle CLI.")
    parser.add_argument("--dataset", type=str, default=None, help="Kaggle dataset slug")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset or cfg["data"]["kaggle_dataset"]

    kaggle_bin = Path(sys.executable).parent / "kaggle"
    kaggle_cmd = str(kaggle_bin) if kaggle_bin.exists() else (shutil.which("kaggle") or "kaggle")

    cmd = [
        kaggle_cmd,
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"Done. Files in {raw_dir}:")
    for p in sorted(raw_dir.iterdir()):
        if p.name != ".gitkeep":
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  - {p.name} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
