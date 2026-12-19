"""Leakage-safe classical price-return baseline comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .leakage import LeakageError, assert_leakage_safe, chronological_holdout


class BaselineError(ValueError):
    """Raised when a baseline comparison cannot satisfy its data contract."""


@dataclass(frozen=True)
class BaselineResult:
    """Comparable predictions and metrics from one chronological final holdout."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame


def write_baseline_artifacts(result: BaselineResult, output_directory: Path) -> dict[str, Path]:
    """Persist comparable predictions and metrics without silently overwriting files."""
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output_directory / "baseline_predictions.csv",
        "metrics": output_directory / "baseline_metrics.csv",
    }
    if any(path.exists() for path in paths.values()):
        raise BaselineError(f"baseline artifacts already exist in {output_directory}")
    result.predictions.to_csv(paths["predictions"], index=False)
    result.metrics.to_csv(paths["metrics"], index=False)
    return paths


def evaluate_baselines(
    frame: pd.DataFrame,
    feature_columns: list[str],
    test_rows: int,
    *,
    model_seed: int = 0,
    random_forest_jobs: int = 1,
    random_forest_estimators: int = 100,
    random_forest_min_samples_leaf: int = 1,
) -> BaselineResult:
    """Compare fixed classical models on identical embargoed chronological test rows."""
    missing = set(feature_columns).difference(frame.columns)
    if missing:
        raise BaselineError(f"baseline features missing from frame: {sorted(missing)}")
    if "target_return" not in frame.columns:
        raise BaselineError("baseline frame missing target_return")
    _validate_model_options(
        model_seed,
        random_forest_jobs,
        random_forest_estimators,
        random_forest_min_samples_leaf,
    )
    try:
        assert_leakage_safe(frame)
        train, test = chronological_holdout(frame, test_rows)
    except LeakageError as error:
        raise BaselineError(f"leakage guard rejected baseline frame: {error}") from error
    values = pd.concat(
        [train[[*feature_columns, "target_return"]], test[[*feature_columns, "target_return"]]]
    )
    if values.isna().any().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise BaselineError("baseline model values must be finite and nonmissing")
    models: dict[str, Any | None] = {"naive_zero": None}
    models.update(
        _model_definitions(
            model_seed,
            random_forest_jobs,
            random_forest_estimators,
            random_forest_min_samples_leaf,
        )
    )
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, float | int | str]] = []
    actual = test["target_return"].astype(float).to_numpy()
    for name, model in models.items():
        predicted = np.zeros(len(test), dtype=float)
        if model is not None:
            model.fit(train[feature_columns], train["target_return"])
            predicted = model.predict(test[feature_columns])
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": name,
                    "feature_cutoff": test["feature_cutoff"].to_numpy(),
                    "target_return": actual,
                    "prediction": predicted,
                }
            )
        )
        metric_rows.append(_metric_row(name, actual, predicted))
    return BaselineResult(
        predictions=pd.concat(prediction_frames, ignore_index=True),
        metrics=pd.DataFrame(metric_rows),
    )


def fit_baseline_models(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    model_seed: int = 0,
    random_forest_jobs: int = 1,
    random_forest_estimators: int = 100,
    random_forest_min_samples_leaf: int = 1,
) -> dict[str, Any]:
    """Fit reusable Ridge, Lasso, and Random Forest estimators on all supplied rows."""
    missing = {*feature_columns, "target_return"}.difference(frame.columns)
    if missing:
        raise BaselineError(f"training columns missing from frame: {sorted(missing)}")
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise BaselineError("training features must be nonempty and unique")
    _validate_model_options(
        model_seed,
        random_forest_jobs,
        random_forest_estimators,
        random_forest_min_samples_leaf,
    )
    try:
        assert_leakage_safe(frame)
    except LeakageError as error:
        raise BaselineError(f"leakage guard rejected training frame: {error}") from error
    values = frame[[*feature_columns, "target_return"]]
    if values.isna().any().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise BaselineError("training model values must be finite and nonmissing")
    models = _model_definitions(
        model_seed,
        random_forest_jobs,
        random_forest_estimators,
        random_forest_min_samples_leaf,
    )
    for model in models.values():
        model.fit(frame[feature_columns], frame["target_return"])
    return models


def _model_definitions(
    model_seed: int,
    random_forest_jobs: int,
    random_forest_estimators: int,
    random_forest_min_samples_leaf: int,
) -> dict[str, Any]:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.001, max_iter=10_000)),
        "random_forest": RandomForestRegressor(
            n_estimators=random_forest_estimators,
            min_samples_leaf=random_forest_min_samples_leaf,
            random_state=model_seed,
            n_jobs=random_forest_jobs,
        ),
    }


def _validate_model_options(
    model_seed: int,
    random_forest_jobs: int,
    random_forest_estimators: int,
    random_forest_min_samples_leaf: int,
) -> None:
    if model_seed < 0:
        raise BaselineError("model_seed must be non-negative")
    if random_forest_jobs == 0:
        raise BaselineError("random_forest_jobs cannot be zero")
    if random_forest_estimators <= 0 or random_forest_min_samples_leaf <= 0:
        raise BaselineError("random-forest dimensions must be positive")


def _metric_row(
    name: str, actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float | int | str]:
    """Compute deterministic comparable forecast metrics for one model."""
    error = actual - predicted
    zero_error = actual
    correlation = float("nan")
    if len(actual) > 1 and np.std(actual) > 0 and np.std(predicted) > 0:
        correlation = float(np.corrcoef(actual, predicted)[0, 1])
    return {
        "model": name,
        "test_rows": len(actual),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "oos_r2": float(1 - np.sum(error**2) / np.sum(zero_error**2))
        if np.sum(zero_error**2) > 0
        else float("nan"),
        "correlation": correlation,
        "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
    }
