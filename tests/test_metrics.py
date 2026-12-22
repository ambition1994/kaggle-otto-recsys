"""Unit tests for Kaggle OTTO weighted Recall@K evaluator."""

import polars as pl
import pytest

from otto_recsys.metrics.recall import evaluate_predictions


def test_weighted_recall_exact_computation() -> None:
    labels = pl.DataFrame(
        {
            "session": [1, 1, 1, 2, 2],
            "type": ["clicks", "carts", "orders", "clicks", "orders"],
            "ground_truth": [
                [10],          # click hit
                [10, 20, 30],  # 2/3 hits
                [10, 40],      # 1/2 hits
                [99],          # click miss
                [50],          # 1/1 hit
            ],
        }
    )
    preds = pl.DataFrame(
        {
            "session": [1, 1, 1, 2, 2],
            "type": ["clicks", "carts", "orders", "clicks", "orders"],
            "preds": [
                [10, 11],
                [20, 30, 99],
                [40, 41],
                [1, 2],
                [50, 51],
            ],
        }
    )
    res = evaluate_predictions(preds=preds, labels=labels, top_k=20)
    # clicks: 1 / 2 = 0.5
    # carts:  2 / 3
    # orders: (1 + 1) / (2 + 1) = 2 / 3
    assert res.clicks == pytest.approx(0.5)
    assert res.carts == pytest.approx(2 / 3)
    assert res.orders == pytest.approx(2 / 3)
    assert res.weighted == pytest.approx(0.10 * 0.5 + 0.30 * (2 / 3) + 0.60 * (2 / 3))
