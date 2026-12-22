"""Stage 1: Run history re-visit + popularity baseline and evaluate Recall@20."""

from __future__ import annotations

import argparse
import time

import polars as pl

from otto_recsys.config import load_config, resolve_path
from otto_recsys.metrics.recall import evaluate_predictions
from otto_recsys.recall.baseline import (
    compute_popular_aids,
    generate_history_baseline_predictions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 baseline on local validation.")
    parser.add_argument("--mode", choices=["dev", "full"], default="dev")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config()
    split_dir = resolve_path(cfg["paths"]["processed_dir"]) / args.mode
    train_path = split_dir / "train.parquet"
    val_sessions_path = split_dir / "val_sessions.parquet"
    val_labels_path = split_dir / "val_labels.parquet"

    if not val_sessions_path.exists():
        raise FileNotFoundError(
            f"Missing {val_sessions_path}. Run `python scripts/02_make_val_split.py --mode {args.mode}` first."
        )

    t0 = time.perf_counter()
    print(f"[1/3] Computing recent top-{args.top_k} popular items from {train_path.name} ...")
    popular_aids = compute_popular_aids(pl.scan_parquet(train_path), top_k=args.top_k)

    print(f"[2/3] Generating weighted session-history baseline predictions ({args.mode}) ...")
    val_sessions = pl.read_parquet(val_sessions_path)
    preds = generate_history_baseline_predictions(
        sessions_df=val_sessions,
        popular_aids=popular_aids,
        top_k=args.top_k,
    )

    print("[3/3] Evaluating official weighted Recall@K ...")
    val_labels = pl.read_parquet(val_labels_path)
    res = evaluate_predictions(
        preds=preds,
        labels=val_labels,
        top_k=args.top_k,
        weights=cfg["eval"]["weights"],
    )
    elapsed = time.perf_counter() - t0
    print(f"\n>>> Stage 1 Baseline ({args.mode}, {elapsed:.1f}s)")
    print(f">>> {res.pretty()}\n")


if __name__ == "__main__":
    main()
