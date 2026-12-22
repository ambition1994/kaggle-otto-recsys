"""Stage 1 Baseline: Session History Re-visit + Recent Popularity Fallback.

For each session, rank already-interacted items by a combination of:
- recency (exponential/linear position decay within the session)
- event type weight (orders > carts > clicks, configurable per objective)
If fewer than `top_k` unique items exist in the session, pad with the most
popular items from the training period for each objective.
"""

from __future__ import annotations

import polars as pl

from otto_recsys.config import TYPE_TO_ID

# Action weights tuned per target objective (intuitive starting point for Stage 1)
DEFAULT_ACTION_WEIGHTS: dict[str, dict[int, float]] = {
    # Clicks favor the most recent clicks/carts
    "clicks": {0: 1.0, 1: 1.5, 2: 1.0},
    # Carts strongly favor items clicked/carted recently
    "carts": {0: 1.0, 1: 4.0, 2: 2.0},
    # Orders strongly favor items already carted or ordered
    "orders": {0: 1.0, 1: 6.0, 2: 3.0},
}


def compute_popular_aids(
    train_path_or_df: pl.LazyFrame | pl.DataFrame,
    top_k: int = 20,
    recent_days: int = 7,
) -> dict[str, list[int]]:
    """Compute recent top-K popular items for clicks, carts, and orders."""
    lf = (
        train_path_or_df.lazy()
        if isinstance(train_path_or_df, pl.DataFrame)
        else train_path_or_df
    )
    max_ts = int(lf.select(pl.col("ts").max()).collect().item())
    factor = 1000 if max_ts > 10**11 else 1
    cutoff_ts = max_ts - recent_days * 86400 * factor
    recent_lf = lf.filter(pl.col("ts") >= cutoff_ts)

    popular: dict[str, list[int]] = {}
    for target_type, type_id in TYPE_TO_ID.items():
        top_df = (
            recent_lf.filter(pl.col("type") == type_id)
            .group_by("aid")
            .len()
            .sort("len", descending=True)
            .head(top_k)
            .collect()
        )
        popular[target_type] = top_df["aid"].to_list()
    return popular


def generate_history_baseline_predictions(
    sessions_df: pl.DataFrame,
    popular_aids: dict[str, list[int]],
    top_k: int = 20,
    action_weights: dict[str, dict[int, float]] | None = None,
) -> pl.DataFrame:
    """Predict Top-K aids per (session, type) using weighted session history + popularity."""
    weights_map = action_weights or DEFAULT_ACTION_WEIGHTS

    # Assign reverse position (0 = most recent event in session) for recency decay
    ranked = sessions_df.sort(["session", "ts"]).with_columns(
        pl.int_range(pl.len() - 1, -1, -1).over("session").alias("rev_pos"),
        pl.len().over("session").alias("sess_len"),
    )
    # Exponential recency decay: most recent event gets weight 1.0
    ranked = ranked.with_columns(
        (0.85 ** pl.col("rev_pos").cast(pl.Float64)).alias("recency_w")
    )

    all_preds: list[pl.DataFrame] = []
    unique_sessions = sessions_df.select("session").unique().sort("session")

    for target_type in ("clicks", "carts", "orders"):
        w_dict = weights_map[target_type]
        pop_list = popular_aids[target_type]

        scored = (
            ranked.with_columns(
                (
                    pl.col("recency_w")
                    * pl.col("type").replace_strict(w_dict, return_dtype=pl.Float64)
                ).alias("score")
            )
            .group_by(["session", "aid"])
            .agg(pl.col("score").sum().alias("score"))
            .sort(["session", "score"], descending=[False, True])
            .group_by("session", maintain_order=True)
            .agg(pl.col("aid").head(top_k).alias("hist_preds"))
        )

        merged = unique_sessions.join(scored, on="session", how="left")
        sessions_out: list[int] = merged["session"].to_list()
        hist_lists: list[list[int] | None] = merged["hist_preds"].to_list()

        padded_preds: list[list[int]] = []
        for hist in hist_lists:
            preds = list(hist) if hist else []
            if len(preds) < top_k:
                existing = set(preds)
                for aid in pop_list:
                    if aid not in existing:
                        preds.append(aid)
                        existing.add(aid)
                        if len(preds) == top_k:
                            break
            padded_preds.append(preds)

        all_preds.append(
            pl.DataFrame(
                {
                    "session": pl.Series(sessions_out, dtype=pl.Int32),
                    "type": pl.Series([target_type] * len(sessions_out), dtype=pl.Utf8),
                    "preds": pl.Series(padded_preds, dtype=pl.List(pl.Int32)),
                }
            )
        )

    return pl.concat(all_preds)
