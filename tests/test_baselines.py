"""TDD coverage for leakage-safe price-return baseline comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aicrops.baselines import (
    BaselineError,
    evaluate_baselines,
    fit_baseline_models,
    write_baseline_artifacts,
)


def _dataset() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=16, freq="7D", tz="UTC")
    signal = np.linspace(-1.0, 1.0, len(dates))
    return pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=5),
            "signal": signal,
            "lagged_return": signal * 0.1,
            "target_return": signal * 0.2 + 0.01,
        }
    )


def test_baselines_emit_identical_test_rows_and_metrics() -> None:
    result = evaluate_baselines(
        _dataset(), feature_columns=["signal", "lagged_return"], test_rows=4
    )
    assert set(result.metrics["model"]) == {"naive_zero", "ridge", "lasso", "random_forest"}
    assert result.predictions.groupby("model")["feature_cutoff"].nunique().eq(4).all()
    assert {"mae", "rmse", "correlation", "direction_accuracy", "oos_r2"}.issubset(
        result.metrics.columns
    )


def test_baselines_reject_unknown_feature_and_leaky_frame() -> None:
    with pytest.raises(BaselineError, match="missing"):
        evaluate_baselines(_dataset(), feature_columns=["missing"], test_rows=4)

    leaky = _dataset()
    leaky.loc[0, "availability_time"] = leaky.loc[0, "feature_cutoff"] + pd.Timedelta(days=1)
    with pytest.raises(BaselineError, match="leakage"):
        evaluate_baselines(leaky, feature_columns=["signal"], test_rows=4)


def test_baseline_artifacts_save_predictions_and_metrics(tmp_path) -> None:
    result = evaluate_baselines(_dataset(), feature_columns=["signal"], test_rows=4)
    paths = write_baseline_artifacts(result, tmp_path)
    assert paths["predictions"].is_file()
    assert paths["metrics"].is_file()


def test_linear_baselines_are_invariant_to_feature_units() -> None:
    original = _dataset()
    rescaled = original.copy()
    rescaled["signal"] *= 1_000_000

    first = evaluate_baselines(original, ["signal", "lagged_return"], test_rows=4)
    second = evaluate_baselines(rescaled, ["signal", "lagged_return"], test_rows=4)

    for model in ("ridge", "lasso"):
        first_values = first.predictions.loc[first.predictions["model"] == model, "prediction"]
        second_values = second.predictions.loc[
            second.predictions["model"] == model, "prediction"
        ]
        np.testing.assert_allclose(first_values, second_values, rtol=1e-6, atol=1e-8)


def test_fit_baseline_models_returns_trained_reusable_estimators() -> None:
    models = fit_baseline_models(
        _dataset(),
        ["signal", "lagged_return"],
        model_seed=17,
        random_forest_jobs=2,
        random_forest_estimators=20,
        random_forest_min_samples_leaf=2,
    )

    assert set(models) == {"ridge", "lasso", "random_forest"}
    for model in models.values():
        predictions = model.predict(_dataset()[["signal", "lagged_return"]])
        assert np.isfinite(predictions).all()
