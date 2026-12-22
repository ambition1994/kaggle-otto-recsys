"""Leakage-free time-based local validation split for Kaggle OTTO.

Protocol (matching Kaggle test distribution):
1. Split the 4-week training data at `split_ts = max_ts - val_days`.
2. Training fold (`train.parquet`): all events with `ts < split_ts` (weeks 1-3).
3. Validation sessions: sessions whose *first* event occurs at `ts >= split_ts`
   (week 4, completely unseen session IDs) and have at least 2 events.
4. For each validation session of length n >= 2, sample a random cut point
   k in [1, n - 1]:
   - Input (`val_sessions.parquet`): events [0 .. k-1]
   - Ground truth (`val_labels.parquet`) from events [k .. n-1]:
     * clicks: first clicked aid after cut (at most 1 aid)
     * carts:  unique carted aids after cut
     * orders: unique ordered aids after cut
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from otto_recsys.config import TYPE_TO_ID


def ts_seconds_factor(max_ts: int) -> int:
    """Return 1000 if timestamps are in milliseconds, else 1 (seconds)."""
    return 1000 if max_ts > 10**11 else 1


def normalize_type_column(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Ensure `type` column is UInt8 (0=clicks, 1=carts, 2=orders)."""
    schema = lf.collect_schema()
    if schema["type"] == pl.Utf8 or schema["type"] == pl.String:
        return lf.with_columns(
            pl.col("type").replace_strict(TYPE_TO_ID, return_dtype=pl.UInt8)
        )
    return lf.with_columns(pl.col("type").cast(pl.UInt8))


def build_local_validation_split(
    raw_train_path: Path,
    out_dir: Path,
    val_days: int = 7,
    seed: int = 42,
    max_val_sessions: int | None = None,
) -> dict[str, int]:
    """Create train / val_sessions / val_labels parquet files in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lf = normalize_type_column(pl.scan_parquet(raw_train_path))

    stats = lf.select(
        pl.col("ts").min().alias("min_ts"),
        pl.col("ts").max().alias("max_ts"),
    ).collect()
    min_ts = int(stats["min_ts"][0])
    max_ts = int(stats["max_ts"][0])
    factor = ts_seconds_factor(max_ts)
    split_ts = max_ts - val_days * 86400 * factor

    # 1. Weeks 1-3 training events
    train_out = out_dir / "train.parquet"
    (
        lf.filter(pl.col("ts") < split_ts)
        .sort(["session", "ts"])
        .sink_parquet(train_out)
    )

    # 2. Week 4 pure unseen sessions (min_ts >= split_ts and length >= 2)
    session_bounds = (
        lf.group_by("session")
        .agg(
            pl.col("ts").min().alias("first_ts"),
            pl.len().alias("n_events"),
        )
        .filter((pl.col("first_ts") >= split_ts) & (pl.col("n_events") >= 2))
        .sort("session")
        .collect()
    )

    rng = np.random.default_rng(seed)
    if max_val_sessions is not None and session_bounds.height > max_val_sessions:
        chosen_idx = np.sort(
            rng.choice(session_bounds.height, size=max_val_sessions, replace=False)
        )
        session_bounds = session_bounds[chosen_idx]

    n_events_arr = session_bounds["n_events"].to_numpy()
    cut_points = rng.integers(1, n_events_arr, dtype=np.int32)
    session_cuts = session_bounds.select("session").with_columns(
        pl.Series("cut", cut_points)
    )

    # Filter week-4 events for selected validation sessions and assign 0-based event rank
    val_events = (
        lf.filter(pl.col("ts") >= split_ts)
        .join(session_cuts.lazy(), on="session", how="inner")
        .sort(["session", "ts"])
        .with_columns(pl.int_range(0, pl.len()).over("session").alias("event_idx"))
        .collect()
    )

    val_sessions = val_events.filter(pl.col("event_idx") < pl.col("cut")).select(
        ["session", "aid", "ts", "type"]
    )
    val_future = val_events.filter(pl.col("event_idx") >= pl.col("cut")).select(
        ["session", "aid", "ts", "type"]
    )

    # Build ground-truth labels per target type
    click_labels = (
        val_future.filter(pl.col("type") == TYPE_TO_ID["clicks"])
        .group_by("session")
        .agg(pl.col("aid").first().alias("aid"))
        .select(
            pl.col("session"),
            pl.lit("clicks").alias("type"),
            pl.concat_list(pl.col("aid")).alias("ground_truth"),
        )
    )

    cart_labels = (
        val_future.filter(pl.col("type") == TYPE_TO_ID["carts"])
        .group_by("session")
        .agg(pl.col("aid").unique(maintain_order=True).alias("ground_truth"))
        .select(
            pl.col("session"),
            pl.lit("carts").alias("type"),
            pl.col("ground_truth"),
        )
    )

    order_labels = (
        val_future.filter(pl.col("type") == TYPE_TO_ID["orders"])
        .group_by("session")
        .agg(pl.col("aid").unique(maintain_order=True).alias("ground_truth"))
        .select(
            pl.col("session"),
            pl.lit("orders").alias("type"),
            pl.col("ground_truth"),
        )
    )

    val_labels = pl.concat([click_labels, cart_labels, order_labels]).sort(
        ["session", "type"]
    )

    val_sessions_out = out_dir / "val_sessions.parquet"
    val_labels_out = out_dir / "val_labels.parquet"
    val_sessions.write_parquet(val_sessions_out)
    val_labels.write_parquet(val_labels_out)

    return {
        "min_ts": min_ts,
        "max_ts": max_ts,
        "split_ts": split_ts,
        "n_val_sessions": session_cuts.height,
        "n_val_input_events": val_sessions.height,
        "n_val_label_rows": val_labels.height,
        "n_click_labels": click_labels.height,
        "n_cart_labels": cart_labels.height,
        "n_order_labels": order_labels.height,
    }
