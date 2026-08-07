"""TDD coverage for identical-row walk-forward feature-set comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aicrops.walk_forward import evaluate_feature_sets, write_walk_forward_artifacts


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2022-01-03", periods=24, freq="7D", tz="UTC")
    conventional = np.linspace(-1.0, 1.0, len(dates))
    satellite = np.sin(np.linspace(0.0, 4.0, len(dates)))
    return pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=5),
            "conventional": conventional,
            "satellite_index": satellite,
            "target_return": conventional * 0.1 + satellite * 0.02,
        }
    )


def test_walk_forward_compares_feature_sets_on_identical_folds() -> None:
    result = evaluate_feature_sets(
        _panel(),
        feature_sets={
            "conventional": ["conventional"],
            "indices_only": ["satellite_index"],
            "conventional_plus_indices": ["conventional", "satellite_index"],
        },
        min_train_rows=8,
        test_rows=4,
    )
    assert set(result.metrics["feature_set"]) == {
        "conventional", "indices_only", "conventional_plus_indices"
    }
    cutoffs_by_set = result.predictions.groupby("feature_set")["feature_cutoff"].apply(tuple)
    assert cutoffs_by_set.nunique() == 1
    assert result.metrics["fold"].nunique() == 4


def test_walk_forward_artifacts_persist_fold_predictions_and_metrics(tmp_path) -> None:
    result = evaluate_feature_sets(
        _panel(), {"conventional": ["conventional"]}, min_train_rows=8, test_rows=4
    )
    paths = write_walk_forward_artifacts(result, tmp_path)
    assert paths["predictions"].is_file()
    assert paths["metrics"].is_file()
