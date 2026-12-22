"""Official Kaggle OTTO weighted Recall@K metric.

Score = 0.10 * Recall@K(clicks) + 0.30 * Recall@K(carts) + 0.60 * Recall@K(orders)

For each objective type t:
    Recall@K(t) = sum_s |pred_s[:K] ∩ gt_s| / sum_s min(K, |gt_s|)
where sums run over all sessions that have at least one ground-truth item for type t.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from otto_recsys.config import METRIC_WEIGHTS


@dataclass(frozen=True)
class RecallResult:
    top_k: int
    clicks: float
    carts: float
    orders: float
    weighted: float

    def pretty(self) -> str:
        return (
            f"Recall@{self.top_k} | "
            f"clicks: {self.clicks:.5f} | "
            f"carts: {self.carts:.5f} | "
            f"orders: {self.orders:.5f} | "
            f"weighted: {self.weighted:.5f}"
        )


def evaluate_predictions(
    preds: pl.DataFrame,
    labels: pl.DataFrame,
    top_k: int = 20,
    weights: dict[str, float] | None = None,
) -> RecallResult:
    """Compute official OTTO Recall@K.

    Args:
        preds: DataFrame with columns ["session", "type", "preds"] where
            `type` is in {"clicks", "carts", "orders"} and `preds` is list[int].
        labels: DataFrame with columns ["session", "type", "ground_truth"] where
            `ground_truth` is list[int].
        top_k: Cutoff K (20 for final ranking; e.g. 50/100/150 for recall stage).
    """
    w = weights or METRIC_WEIGHTS

    joined = labels.join(preds, on=["session", "type"], how="left").with_columns(
        pl.col("preds").fill_null(pl.lit([], dtype=pl.List(pl.Int32)))
    )

    scores: dict[str, float] = {}
    for target_type in ("clicks", "carts", "orders"):
        sub = joined.filter(pl.col("type") == target_type)
        if sub.is_empty():
            scores[target_type] = 0.0
            continue

        total_hits = 0
        total_denom = 0
        for gt_list, pred_list in zip(
            sub["ground_truth"].to_list(),
            sub["preds"].to_list(),
        ):
            if not gt_list:
                continue
            gt_set = set(gt_list)
            denom = min(top_k, len(gt_set))
            if pred_list:
                # Deduplicate predictions preserving order, then truncate to top_k
                seen: set[int] = set()
                top_preds: list[int] = []
                for aid in pred_list:
                    if aid not in seen:
                        seen.add(aid)
                        top_preds.append(aid)
                        if len(top_preds) == top_k:
                            break
                hits = sum(1 for aid in top_preds if aid in gt_set)
            else:
                hits = 0
            total_hits += hits
            total_denom += denom

        scores[target_type] = total_hits / total_denom if total_denom > 0 else 0.0

    weighted = (
        w["clicks"] * scores["clicks"]
        + w["carts"] * scores["carts"]
        + w["orders"] * scores["orders"]
    )
    return RecallResult(
        top_k=top_k,
        clicks=scores["clicks"],
        carts=scores["carts"],
        orders=scores["orders"],
        weighted=weighted,
    )
