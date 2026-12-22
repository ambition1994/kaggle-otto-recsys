"""Stage 0: Fast Polars EDA on Kaggle OTTO Parquet files."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl

from otto_recsys.config import ID_TO_TYPE, load_config, resolve_path
from otto_recsys.data.split import normalize_type_column, ts_seconds_factor


def summarize_split(name: str, path) -> None:
    print(f"\n==================== {name} ({path.name}) ====================")
    lf = normalize_type_column(pl.scan_parquet(path))
    schema = lf.collect_schema()
    print(f"Schema: {dict(schema)}")

    basic = lf.select(
        pl.len().alias("n_events"),
        pl.col("session").n_unique().alias("n_sessions"),
        pl.col("aid").n_unique().alias("n_aids"),
        pl.col("ts").min().alias("min_ts"),
        pl.col("ts").max().alias("max_ts"),
    ).collect()

    n_events = int(basic["n_events"][0])
    n_sessions = int(basic["n_sessions"][0])
    n_aids = int(basic["n_aids"][0])
    min_ts = int(basic["min_ts"][0])
    max_ts = int(basic["max_ts"][0])
    factor = ts_seconds_factor(max_ts)

    t_start = datetime.fromtimestamp(min_ts / factor, tz=timezone.utc)
    t_end = datetime.fromtimestamp(max_ts / factor, tz=timezone.utc)
    span_days = (max_ts - min_ts) / (86400 * factor)

    print(f"Events:   {n_events:,}")
    print(f"Sessions: {n_sessions:,} (avg {n_events / n_sessions:.2f} events/session)")
    print(f"Items:    {n_aids:,} unique aids")
    print(f"Time:     {t_start:%Y-%m-%d %H:%M} UTC -> {t_end:%Y-%m-%d %H:%M} UTC ({span_days:.2f} days)")

    type_dist = (
        lf.group_by("type")
        .len()
        .sort("type")
        .collect()
    )
    print("\nEvent Type Distribution:")
    for row in type_dist.iter_rows(named=True):
        t_name = ID_TO_TYPE.get(int(row["type"]), str(row["type"]))
        cnt = int(row["len"])
        print(f"  {row['type']} ({t_name:6s}): {cnt:>13,} ({cnt / n_events * 100:5.2f}%)")

    sess_lens = (
        lf.group_by("session")
        .len()
        .select(
            pl.col("len").min().alias("min"),
            pl.col("len").quantile(0.25).alias("p25"),
            pl.col("len").median().alias("p50"),
            pl.col("len").quantile(0.75).alias("p75"),
            pl.col("len").quantile(0.95).alias("p95"),
            pl.col("len").max().alias("max"),
        )
        .collect()
    )
    print("\nSession Length Quantiles:")
    print(sess_lens)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    for name, fname in [("TRAIN", "train.parquet"), ("TEST", "test.parquet")]:
        fpath = raw_dir / fname
        if fpath.exists():
            summarize_split(name, fpath)
        else:
            print(f"[SKIP] {fpath} not found.")


if __name__ == "__main__":
    main()
