"""Walk-forward, identical-row feature-set comparisons for return forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .baselines import BaselineError, evaluate_baselines
from .leakage import LeakageError, assert_leakage_safe


class WalkForwardError(ValueError):
    """Raised when expanding-window model evaluation cannot honor its contracts."""


@dataclass(frozen=True)
class WalkForwardResult:
    """Predictions and metrics indexed by feature set and chronological fold."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame


def write_walk_forward_artifacts(
    result: WalkForwardResult, output_directory: Path
) -> dict[str, Path]:
    """Persist fold-level predictions and metrics without overwriting an existing run."""
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output_directory / "walk_forward_predictions.csv",
        "metrics": output_directory / "walk_forward_metrics.csv",
    }
    if any(path.exists() for path in paths.values()):
        raise WalkForwardError(f"walk-forward artifacts already exist in {output_directory}")
    result.predictions.to_csv(paths["predictions"], index=False)
    result.metrics.to_csv(paths["metrics"], index=False)
    return paths


def evaluate_feature_sets(
    frame: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    min_train_rows: int,
    test_rows: int,
    *,
    model_seed: int = 0,
    random_forest_jobs: int = 1,
    random_forest_estimators: int = 100,
    random_forest_min_samples_leaf: int = 1,
) -> WalkForwardResult:
    """Evaluate fixed feature sets across identical expanding chronological folds."""
    if min_train_rows < 2 or test_rows <= 0:
        raise WalkForwardError("min_train_rows must be at least two and test_rows must be positive")
    if not feature_sets:
        raise WalkForwardError("at least one feature set is required")
    try:
        assert_leakage_safe(frame)
    except LeakageError as error:
        raise WalkForwardError(f"leakage guard rejected walk-forward frame: {error}") from error
    ordered = frame.sort_values("feature_cutoff").reset_index(drop=True)
    fold_starts = range(min_train_rows, len(ordered) - test_rows + 1, test_rows)
    prediction_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    for fold, test_start in enumerate(fold_starts, start=1):
        fold_frame = ordered.iloc[: test_start + test_rows].copy()
        for feature_set, columns in feature_sets.items():
            try:
                result = evaluate_baselines(
                    fold_frame,
                    columns,
                    test_rows=test_rows,
                    model_seed=model_seed,
                    random_forest_jobs=random_forest_jobs,
                    random_forest_estimators=random_forest_estimators,
                    random_forest_min_samples_leaf=random_forest_min_samples_leaf,
                )
            except BaselineError as error:
                raise WalkForwardError(
                    f"walk-forward fold {fold} failed for feature set {feature_set}: {error}"
                ) from error
            predictions = result.predictions.copy()
            predictions.insert(0, "fold", fold)
            predictions.insert(1, "feature_set", feature_set)
            prediction_frames.append(predictions)
            metrics = result.metrics.copy()
            metrics.insert(0, "fold", fold)
            metrics.insert(1, "feature_set", feature_set)
            metric_frames.append(metrics)
    if not prediction_frames:
        raise WalkForwardError("not enough rows for one walk-forward fold")
    return WalkForwardResult(
        predictions=pd.concat(prediction_frames, ignore_index=True),
        metrics=pd.concat(metric_frames, ignore_index=True),
    )
