"""Held-out walk-forward permutation importance for predictive interpretation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from .leakage import LeakageError, assert_leakage_safe, chronological_holdout


class ImportanceError(ValueError):
    """Raised when held-out permutation importance cannot satisfy its contract."""


def walk_forward_permutation_importance(
    frame: pd.DataFrame,
    feature_columns: list[str],
    min_train_rows: int,
    test_rows: int,
    repetitions: int,
    seed: int,
    *,
    random_forest_jobs: int = 1,
    random_forest_estimators: int = 200,
    random_forest_min_samples_leaf: int = 3,
) -> pd.DataFrame:
    """Estimate RMSE increases from test-only permutations on expanding folds."""
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ImportanceError("feature columns must be nonempty and unique")
    if missing := set(feature_columns).difference(frame.columns):
        raise ImportanceError(f"importance features missing from frame: {sorted(missing)}")
    if min_train_rows < 2 or test_rows <= 0:
        raise ImportanceError("invalid walk-forward dimensions")
    if repetitions <= 0 or seed < 0:
        raise ImportanceError("repetitions must be positive and seed non-negative")
    if random_forest_jobs == 0:
        raise ImportanceError("random_forest_jobs cannot be zero")
    if random_forest_estimators <= 0 or random_forest_min_samples_leaf <= 0:
        raise ImportanceError("random-forest dimensions must be positive")
    try:
        assert_leakage_safe(frame)
    except LeakageError as error:
        raise ImportanceError(f"leakage guard rejected importance frame: {error}") from error
    ordered = frame.sort_values("feature_cutoff").reset_index(drop=True)
    if ordered[[*feature_columns, "target_return"]].isna().any().any():
        raise ImportanceError("importance frame contains missing model values")
    random = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    fold_starts = range(min_train_rows, len(ordered) - test_rows + 1, test_rows)
    for fold, test_start in enumerate(fold_starts, start=1):
        fold_frame = ordered.iloc[: test_start + test_rows].copy()
        try:
            train, test = chronological_holdout(fold_frame, test_rows)
        except LeakageError as error:
            raise ImportanceError(f"fold {fold} embargo failed: {error}") from error
        model = RandomForestRegressor(
            n_estimators=random_forest_estimators,
            min_samples_leaf=random_forest_min_samples_leaf,
            random_state=seed,
            n_jobs=random_forest_jobs,
        )
        model.fit(train[feature_columns], train["target_return"])
        actual = test["target_return"].astype(float).to_numpy()
        baseline = float(mean_squared_error(actual, model.predict(test[feature_columns])) ** 0.5)
        for feature in feature_columns:
            for repetition in range(repetitions):
                permuted = test[feature_columns].copy()
                permuted[feature] = random.permutation(permuted[feature].to_numpy())
                permuted_rmse = float(
                    mean_squared_error(actual, model.predict(permuted)) ** 0.5
                )
                rows.append(
                    {
                        "fold": fold,
                        "test_start_cutoff": str(test["feature_cutoff"].iloc[0]),
                        "test_end_cutoff": str(test["feature_cutoff"].iloc[-1]),
                        "feature": feature,
                        "repetition": repetition,
                        "baseline_rmse": baseline,
                        "permuted_rmse": permuted_rmse,
                        "rmse_increase": permuted_rmse - baseline,
                    }
                )
    if not rows:
        raise ImportanceError("not enough rows for one importance fold")
    return pd.DataFrame(rows)
