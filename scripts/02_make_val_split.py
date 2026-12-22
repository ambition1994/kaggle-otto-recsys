"""Stage 0: Build leakage-free local validation split (dev or full mode)."""

from __future__ import annotations

import argparse
import time

from otto_recsys.config import load_config, resolve_path
from otto_recsys.data.split import build_local_validation_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local validation split for Kaggle OTTO.")
    parser.add_argument(
        "--mode",
        choices=["dev", "full"],
        default="dev",
        help="dev: subsample val sessions for fast iteration; full: all week-4 sessions",
    )
    parser.add_argument(
        "--val-sessions",
        type=int,
        default=None,
        help="Override number of validation sessions in dev mode",
    )
    args = parser.parse_args()

    cfg = load_config()
    raw_train = resolve_path(cfg["paths"]["raw_dir"]) / "train.parquet"
    if not raw_train.exists():
        raise FileNotFoundError(f"Missing {raw_train}. Run scripts/00_download_data.py first.")

    out_dir = resolve_path(cfg["paths"]["processed_dir"]) / args.mode
    max_val = None
    if args.mode == "dev":
        max_val = args.val_sessions or cfg["data"]["dev_val_sessions"]

    t0 = time.perf_counter()
    print(f"Building '{args.mode}' validation split -> {out_dir} (max_val_sessions={max_val}) ...")
    summary = build_local_validation_split(
        raw_train_path=raw_train,
        out_dir=out_dir,
        val_days=int(cfg["data"]["val_days"]),
        seed=int(cfg["data"]["seed"]),
        max_val_sessions=max_val,
    )
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s:")
    for k, v in summary.items():
        print(f"  {k}: {v:,}")


if __name__ == "__main__":
    main()
