"""Tests for held-out walk-forward permutation importance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aicrops.importance import walk_forward_permutation_importance
from aicrops.walk_forward import evaluate_feature_sets


def test_walk_forward_importance_ranks_predictive_signal_above_noise() -> None:
    random = np.random.default_rng(4)
    rows = 120
    dates = pd.date_range("2018-01-05", periods=rows, freq="7D", tz="UTC")
    signal = random.normal(size=rows)
    frame = pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=5),
            "signal": signal,
            "noise": random.normal(size=rows),
            "target_return": signal * 0.1 + random.normal(scale=0.005, size=rows),
        }
    )

    result = walk_forward_permutation_importance(
        frame,
        ["signal", "noise"],
        min_train_rows=60,
        test_rows=20,
        repetitions=5,
        seed=11,
    )

    means = result.groupby("feature")["rmse_increase"].mean()
    assert means["signal"] > means["noise"]
    assert set(result["fold"]) == {1, 2, 3}


def test_importance_uses_same_random_forest_realization_as_evaluation() -> None:
    random = np.random.default_rng(9)
    rows = 100
    dates = pd.date_range("2018-01-05", periods=rows, freq="7D", tz="UTC")
    frame = pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=5),
            "signal": random.normal(size=rows),
            "target_return": random.normal(scale=0.02, size=rows),
        }
    )

    importance = walk_forward_permutation_importance(
        frame,
        ["signal"],
        min_train_rows=60,
        test_rows=20,
        repetitions=2,
        seed=17,
        random_forest_estimators=25,
    )
    evaluation = evaluate_feature_sets(
        frame,
        {"features": ["signal"]},
        min_train_rows=60,
        test_rows=20,
        model_seed=17,
        random_forest_estimators=25,
        random_forest_min_samples_leaf=3,
    )
    expected = (
        evaluation.metrics.loc[evaluation.metrics["model"].eq("random_forest")]
        .set_index("fold")["rmse"]
        .sort_index()
    )
    observed = importance.groupby("fold")["baseline_rmse"].first().sort_index()

    pd.testing.assert_series_equal(observed, expected, check_names=False)
    assert {"test_start_cutoff", "test_end_cutoff"}.issubset(importance.columns)
