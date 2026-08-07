"""Reusable explainability and one-factor robustness contracts."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


class RobustnessError(ValueError):
    """Raised when explanation inputs or ablation designs are not comparable."""


def evaluate_permutation_importance(
    frame: pd.DataFrame,
    target: pd.Series,
    predictor: Callable[[pd.DataFrame], np.ndarray],
    feature_columns: Sequence[str],
    repeats: int,
    random_seed: int,
) -> pd.DataFrame:
    """Compute deterministic MAE degradation from within-column permutations.

    This function is model-agnostic. Callers are responsible for supplying only
    a held-out, fixed-fold evaluation frame and recording its run lineage.
    """
    _validate_feature_columns(feature_columns)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise RobustnessError("repeats must be a positive integer")
    if (
        not isinstance(random_seed, int)
        or isinstance(random_seed, bool)
        or random_seed < 0
    ):
        raise RobustnessError("random_seed must be a non-negative integer")
    if frame.columns.has_duplicates:
        raise RobustnessError("permutation frame cannot contain duplicate column labels")
    missing = set(feature_columns).difference(frame.columns)
    if missing:
        raise RobustnessError(f"permutation frame missing columns: {sorted(missing)}")
    if len(frame) != len(target) or frame.empty:
        raise RobustnessError("frame and target must be non-empty and have identical lengths")
    if not frame.index.equals(target.index):
        raise RobustnessError("frame and target indexes must be identical")
    target_values = pd.to_numeric(target, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise RobustnessError("target must contain only finite numeric values")
    baseline = _mae(target_values, _predict(predictor, frame, len(target_values)))
    generator = np.random.default_rng(random_seed)
    rows: list[dict[str, float | str]] = []
    for feature in feature_columns:
        deltas: list[float] = []
        for _ in range(repeats):
            permuted = frame.copy()
            permuted[feature] = generator.permutation(permuted[feature].to_numpy())
            permuted_mae = _mae(
                target_values, _predict(predictor, permuted, len(target_values))
            )
            deltas.append(permuted_mae - baseline)
        rows.append(
            {
                "feature": feature,
                "baseline_mae": baseline,
                "mean_mae_delta": float(np.mean(deltas)),
                "std_mae_delta": float(np.std(deltas, ddof=0)),
                "repeats": repeats,
            }
        )
    return pd.DataFrame(rows)


def validate_one_factor_ablations(
    baseline: Mapping[str, Any], variants: Mapping[str, Mapping[str, Any]]
) -> pd.DataFrame:
    """Validate that each named robustness variant changes exactly one baseline factor."""
    if not baseline:
        raise RobustnessError("baseline ablation configuration cannot be empty")
    if not variants:
        raise RobustnessError("at least one ablation variant is required")
    baseline_keys = set(baseline)
    rows: list[dict[str, str]] = []
    for name, variant in variants.items():
        if not name.strip():
            raise RobustnessError("ablation variant names must be non-empty")
        if set(variant) != baseline_keys:
            raise RobustnessError(f"ablation variant {name} must have exactly the baseline factors")
        changed = [key for key in baseline if baseline[key] != variant[key]]
        if len(changed) != 1:
            raise RobustnessError(f"ablation variant {name} must change exactly one factor")
        factor = changed[0]
        rows.append(
            {
                "variant": name,
                "changed_factor": factor,
                "baseline_value": str(baseline[factor]),
                "variant_value": str(variant[factor]),
            }
        )
    return pd.DataFrame(rows)


def validate_comparison_lineage(
    manifests: Mapping[str, Mapping[str, Any]], baseline_run: str
) -> pd.DataFrame:
    """Require all comparative runs to share data and fold-plan identities.

    Metrics from runs with different data snapshots or chronological folds are
    not comparable, even when their feature configurations differ by one factor.
    """
    if baseline_run not in manifests:
        raise RobustnessError("baseline_run must be present in comparison manifests")
    if len(manifests) < 2:
        raise RobustnessError("comparison lineage requires a baseline and at least one variant")
    required = ("data_manifest_sha256", "fold_plan_sha256")
    baseline_values = _lineage_values(baseline_run, manifests[baseline_run], required)
    rows: list[dict[str, str]] = []
    for run_id, manifest in manifests.items():
        values = _lineage_values(run_id, manifest, required)
        for field in required:
            if values[field] != baseline_values[field]:
                raise RobustnessError(
                    f"comparison run {run_id} differs from baseline on {field}"
                )
        rows.append({"run_id": run_id, **values})
    return pd.DataFrame(rows)


def _predict(
    predictor: Callable[[pd.DataFrame], np.ndarray], frame: pd.DataFrame, expected_rows: int
) -> np.ndarray:
    """Validate a model-agnostic prediction callable without swallowing model errors."""
    predicted = np.asarray(predictor(frame), dtype=float)
    if predicted.shape != (expected_rows,) or not np.isfinite(predicted).all():
        raise RobustnessError("predictor must return one finite prediction per frame row")
    return predicted


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute MAE without binding the analysis contract to a model library."""
    return float(np.mean(np.abs(actual - predicted)))


def _lineage_values(
    run_id: str, manifest: Mapping[str, Any], required: Sequence[str]
) -> dict[str, str]:
    """Extract non-empty comparison identities from one run manifest."""
    values: dict[str, str] = {}
    for field in required:
        value = manifest.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise RobustnessError(f"comparison manifest {run_id} requires a SHA-256 {field}")
        values[field] = value
    return values


def _validate_feature_columns(feature_columns: Sequence[str]) -> None:
    """Require an unambiguous, non-empty list of unique dataframe column names."""
    if isinstance(feature_columns, str) or not feature_columns:
        raise RobustnessError("feature_columns must be a non-empty sequence of unique strings")
    if any(not isinstance(column, str) or not column for column in feature_columns):
        raise RobustnessError("feature_columns must be a non-empty sequence of unique strings")
    if len(set(feature_columns)) != len(feature_columns):
        raise RobustnessError("feature_columns must be unique")
