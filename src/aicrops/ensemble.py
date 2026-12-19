"""Leakage-safe expert features, stacking, and decision-policy evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baselines import evaluate_baselines
from .leakage import assert_leakage_safe
from .walk_forward import WalkForwardResult


class EnsembleError(ValueError):
    """Raised when an expert-mixture contract cannot be satisfied."""


FINANCIAL_DYNAMICS = (
    "finance_return_1w",
    "finance_momentum_2w",
    "finance_momentum_4w",
    "finance_volatility_4w",
)


@dataclass(frozen=True)
class StackedResult:
    """Nested development predictions, final predictions, and fitted expert weights."""

    development_predictions: pd.DataFrame
    final_predictions: pd.DataFrame
    weights: pd.DataFrame


@dataclass(frozen=True)
class DecisionResult:
    """Per-opportunity decisions and non-annualized cost-sensitivity metrics."""

    opportunities: pd.DataFrame
    metrics: dict[str, float | int]


def add_financial_dynamics(panel: pd.DataFrame, weekly_history: pd.DataFrame) -> pd.DataFrame:
    """Attach cutoff-safe weekly price dynamics derived only through each cutoff."""
    required = {"feature_cutoff", "finance_close", "availability_time"}
    if missing := required.difference(weekly_history.columns):
        raise EnsembleError(f"weekly financial history is missing columns: {sorted(missing)}")
    if "feature_cutoff" not in panel.columns or panel.empty:
        raise EnsembleError("panel requires nonempty feature_cutoff values")

    history = weekly_history.loc[
        :, ["feature_cutoff", "finance_close", "availability_time"]
    ].copy()
    history["feature_cutoff"] = pd.to_datetime(
        history["feature_cutoff"], utc=True, errors="coerce"
    )
    history["availability_time"] = pd.to_datetime(
        history["availability_time"], utc=True, errors="coerce"
    )
    if history[["feature_cutoff", "availability_time"]].isna().any().any():
        raise EnsembleError("weekly financial history has invalid availability timestamps")
    if history["availability_time"].gt(history["feature_cutoff"]).any():
        raise EnsembleError("finance close is available after its feature cutoff")
    if history["feature_cutoff"].duplicated().any():
        raise EnsembleError("weekly financial history cutoffs must be unique")
    close = pd.to_numeric(history["finance_close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise EnsembleError("weekly finance closes must be finite and positive")
    history["finance_close"] = close
    history = history.sort_values("feature_cutoff").reset_index(drop=True)
    season = history["feature_cutoff"].dt.year
    grouped_close = history.groupby(season, sort=False)["finance_close"]
    grouped_cutoff = history.groupby(season, sort=False)["feature_cutoff"]

    for weeks, name in (
        (1, "finance_return_1w"),
        (2, "finance_momentum_2w"),
        (4, "finance_momentum_4w"),
    ):
        prior_close = grouped_close.shift(weeks)
        prior_cutoff = grouped_cutoff.shift(weeks)
        contiguous = history["feature_cutoff"].sub(prior_cutoff).eq(
            pd.Timedelta(days=7 * weeks)
        )
        ratio = history["finance_close"].div(prior_close)
        log_return = pd.Series(np.log(ratio.to_numpy(dtype=float)), index=history.index)
        history[name] = log_return.where(contiguous)

    history["finance_volatility_4w"] = (
        history["finance_return_1w"]
        .groupby(season, sort=False)
        .rolling(window=4, min_periods=4)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    features = history.loc[:, ["feature_cutoff", *FINANCIAL_DYNAMICS]]

    result = panel.copy()
    result["feature_cutoff"] = pd.to_datetime(
        result["feature_cutoff"], utc=True, errors="coerce"
    )
    if result["feature_cutoff"].isna().any():
        raise EnsembleError("panel has invalid feature cutoffs")
    result["_ensemble_row_order"] = np.arange(len(result))
    result = result.merge(features, on="feature_cutoff", how="left", validate="many_to_one")
    result = result.sort_values("_ensemble_row_order").drop(columns="_ensemble_row_order")
    return result.reset_index(drop=True)


def evaluate_feature_sets_purged(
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
    """Evaluate folds after purging training labels unavailable at each test cutoff."""
    if min_train_rows < 2 or test_rows <= 0:
        raise EnsembleError("purged walk-forward row counts are invalid")
    if not feature_sets:
        raise EnsembleError("at least one feature set is required")
    assert_leakage_safe(frame)
    ordered = frame.copy()
    ordered["feature_cutoff"] = pd.to_datetime(ordered["feature_cutoff"], utc=True)
    ordered["target_end"] = pd.to_datetime(ordered["target_end"], utc=True)
    ordered = ordered.sort_values("feature_cutoff").reset_index(drop=True)
    prediction_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    fold_starts = range(min_train_rows, len(ordered) - test_rows + 1, test_rows)
    for fold, test_start in enumerate(fold_starts, start=1):
        test = ordered.iloc[test_start : test_start + test_rows].copy()
        test_cutoff = test["feature_cutoff"].min()
        candidate_train = ordered.iloc[:test_start]
        train = candidate_train.loc[candidate_train["target_end"].lt(test_cutoff)]
        if len(train) < 2:
            raise EnsembleError(f"purging leaves fewer than two training rows in fold {fold}")
        fold_frame = pd.concat([train, test], ignore_index=True)
        training_target_end_max = train["target_end"].max()
        target_end_by_cutoff = test.set_index("feature_cutoff")["target_end"]
        for feature_set, columns in feature_sets.items():
            result = evaluate_baselines(
                fold_frame,
                columns,
                test_rows=len(test),
                model_seed=model_seed,
                random_forest_jobs=random_forest_jobs,
                random_forest_estimators=random_forest_estimators,
                random_forest_min_samples_leaf=random_forest_min_samples_leaf,
            )
            predictions = result.predictions.copy()
            parsed_cutoffs = pd.to_datetime(predictions["feature_cutoff"], utc=True)
            predictions.insert(0, "fold", fold)
            predictions.insert(1, "feature_set", feature_set)
            predictions["target_end"] = parsed_cutoffs.map(target_end_by_cutoff)
            predictions["training_rows"] = len(train)
            predictions["training_target_end_max"] = training_target_end_max
            predictions["test_cutoff_min"] = test_cutoff
            prediction_frames.append(predictions)
            metrics = result.metrics.copy()
            metrics.insert(0, "fold", fold)
            metrics.insert(1, "feature_set", feature_set)
            metrics["training_rows"] = len(train)
            metrics["training_target_end_max"] = training_target_end_max
            metrics["test_cutoff_min"] = test_cutoff
            metric_frames.append(metrics)
    if not prediction_frames:
        raise EnsembleError("not enough rows for one purged walk-forward fold")
    return WalkForwardResult(
        predictions=pd.concat(prediction_frames, ignore_index=True),
        metrics=pd.concat(metric_frames, ignore_index=True),
    )


def stack_expert_predictions(
    development_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    *,
    expert_feature_sets: tuple[str, ...],
    base_models: tuple[str, ...],
) -> StackedResult:
    """Fit nonnegative unit-sum expert weights without meta-level look-ahead."""
    if len(expert_feature_sets) < 2 or len(set(expert_feature_sets)) != len(
        expert_feature_sets
    ):
        raise EnsembleError("expert feature sets must be unique and contain at least two experts")
    if not base_models or len(set(base_models)) != len(base_models):
        raise EnsembleError("base models must be nonempty and unique")
    development = _expert_table(
        development_predictions, expert_feature_sets, base_models, "development"
    )
    final = _expert_table(final_predictions, expert_feature_sets, base_models, "final")

    development_rows: list[pd.DataFrame] = []
    weight_rows: list[dict[str, float | int | str]] = []
    folds = sorted(int(value) for value in development["fold"].unique())
    for fold in folds[1:]:
        meta_test = development.loc[development["fold"].eq(fold)]
        test_cutoff = pd.to_datetime(meta_test["feature_cutoff"], utc=True).min()
        meta_train = development.loc[
            development["fold"].lt(fold)
            & pd.to_datetime(development["target_end"], utc=True).lt(test_cutoff)
        ]
        if meta_train.empty:
            continue
        weights = _constrained_weights(
            meta_train.loc[:, expert_feature_sets].to_numpy(dtype=float),
            meta_train["target_return"].to_numpy(dtype=float),
        )
        predicted = meta_test.loc[:, expert_feature_sets].to_numpy(dtype=float) @ weights
        frame = meta_test.loc[
            :, ["fold", "feature_cutoff", "target_end", "target_return"]
        ].copy()
        frame["prediction"] = predicted
        development_rows.append(frame)
        for expert, weight in zip(expert_feature_sets, weights, strict=True):
            weight_rows.append(
                {
                    "scope": "development",
                    "fold": fold,
                    "expert": expert,
                    "weight": float(weight),
                }
            )
    if not development_rows:
        raise EnsembleError("at least two development folds are required for stacking")

    final_cutoff = pd.to_datetime(final["feature_cutoff"], utc=True).min()
    final_meta_train = development.loc[
        pd.to_datetime(development["target_end"], utc=True).lt(final_cutoff)
    ]
    if final_meta_train.empty:
        raise EnsembleError("no development meta-training labels precede final cutoffs")
    final_weights = _constrained_weights(
        final_meta_train.loc[:, expert_feature_sets].to_numpy(dtype=float),
        final_meta_train["target_return"].to_numpy(dtype=float),
    )
    final_frame = final.loc[
        :, ["fold", "feature_cutoff", "target_end", "target_return"]
    ].copy()
    final_frame["prediction"] = (
        final.loc[:, expert_feature_sets].to_numpy(dtype=float) @ final_weights
    )
    for expert, weight in zip(expert_feature_sets, final_weights, strict=True):
        weight_rows.append(
            {
                "scope": "final",
                "fold": 1,
                "expert": expert,
                "weight": float(weight),
            }
        )
    return StackedResult(
        development_predictions=pd.concat(development_rows, ignore_index=True),
        final_predictions=final_frame.reset_index(drop=True),
        weights=pd.DataFrame(weight_rows),
    )


def evaluate_decision_policy(
    predictions: pd.DataFrame, *, round_trip_cost_bps: float
) -> DecisionResult:
    """Apply a long/flat/short threshold as an overlapping-opportunity sensitivity."""
    required = {"feature_cutoff", "target_return", "prediction"}
    if missing := required.difference(predictions.columns):
        raise EnsembleError(f"decision predictions are missing columns: {sorted(missing)}")
    if (
        isinstance(round_trip_cost_bps, bool)
        or not np.isfinite(round_trip_cost_bps)
        or round_trip_cost_bps < 0
    ):
        raise EnsembleError("round-trip cost must be a finite non-negative number")
    frame = predictions.copy()
    numeric = frame.loc[:, ["target_return", "prediction"]].to_numpy(dtype=float)
    if frame.empty or not np.isfinite(numeric).all():
        raise EnsembleError("decision predictions must be finite and nonempty")
    cost_rate = float(round_trip_cost_bps) / 10_000.0
    predicted = frame["prediction"].to_numpy(dtype=float)
    position = np.where(predicted > cost_rate, 1, np.where(predicted < -cost_rate, -1, 0))
    target = frame["target_return"].to_numpy(dtype=float)
    gross = position * target
    net = gross - cost_rate * np.abs(position)
    frame["round_trip_cost_bps"] = float(round_trip_cost_bps)
    frame["position"] = position
    frame["gross_opportunity_return"] = gross
    frame["net_opportunity_return"] = net
    traded = position != 0
    trades = int(traded.sum())
    hit_rate = float(np.mean(gross[traded] > 0)) if trades else float("nan")
    return DecisionResult(
        opportunities=frame,
        metrics={
            "opportunities": len(frame),
            "trades": trades,
            "trade_rate": float(np.mean(traded)),
            "mean_gross_opportunity_return": float(np.mean(gross)),
            "mean_net_opportunity_return": float(np.mean(net)),
            "total_net_opportunity_return": float(np.sum(net)),
            "hit_rate_when_traded": hit_rate,
            "worst_net_opportunity_return": float(np.min(net)),
        },
    )


def seal_ensemble_run(run_directory: Path) -> Path:
    """Create an exact non-self-referential checksum inventory for an ensemble run."""
    root = run_directory.resolve(strict=True)
    inventory = root / "manifests/artifact_inventory.json"
    if inventory.exists():
        raise EnsembleError("ensemble artifact inventory already exists")
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and path != inventory
    )
    if not files:
        raise EnsembleError("ensemble run has no artifacts to seal")
    rows = [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_text(
        json.dumps({"schema_version": 1, "artifacts": rows}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return inventory


def verify_ensemble_run(run_directory: Path) -> dict[str, Any]:
    """Fail closed on changed, missing, duplicate, escaping, or unlisted run artifacts."""
    if run_directory.is_symlink():
        raise EnsembleError("ensemble run directory must not be a symlink")
    root = run_directory.resolve(strict=True)
    inventory = root / "manifests/artifact_inventory.json"
    try:
        document = json.loads(inventory.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EnsembleError("ensemble artifact inventory is missing or invalid") from error
    if not isinstance(document, dict):
        raise EnsembleError("ensemble artifact inventory schema is invalid")
    rows = document.get("artifacts")
    if document.get("schema_version") != 1 or not isinstance(rows, list) or not rows:
        raise EnsembleError("ensemble artifact inventory schema is invalid")
    recorded_paths: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            raise EnsembleError("ensemble artifact inventory row is invalid")
        relative, byte_count, digest = row.get("path"), row.get("bytes"), row.get("sha256")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(byte_count, int)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise EnsembleError("ensemble artifact identity is invalid")
        path = (root / relative).resolve(strict=False)
        if root not in path.parents or not path.is_file() or path.is_symlink():
            raise EnsembleError(f"ensemble artifact is missing: {relative}")
        if path.stat().st_size != byte_count or _sha256(path) != digest:
            raise EnsembleError(f"ensemble artifact checksum changed: {relative}")
        recorded_paths.append(relative)
    if len(recorded_paths) != len(set(recorded_paths)):
        raise EnsembleError("ensemble artifact inventory contains duplicate paths")
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != inventory
    }
    if set(recorded_paths) != actual_paths:
        raise EnsembleError("ensemble artifact inventory does not exactly cover run files")
    summary_path = root / "research_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EnsembleError("ensemble research summary is missing or invalid") from error
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "completed_checksum_sealed"
        or summary.get("scientific_status") != "posthoc_exploratory_extension"
        or summary.get("parent_run") != "experiments/final-exploratory-proxy-v8"
        or summary.get("horizons_trading_days") != [1, 3, 5, 10, 20]
    ):
        raise EnsembleError("ensemble research summary contract is invalid")
    return {"status": "verified", "verified_artifacts": len(rows)}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expert_table(
    predictions: pd.DataFrame,
    expert_feature_sets: tuple[str, ...],
    base_models: tuple[str, ...],
    label: str,
) -> pd.DataFrame:
    required = {
        "fold",
        "feature_set",
        "model",
        "feature_cutoff",
        "target_end",
        "target_return",
        "prediction",
    }
    if missing := required.difference(predictions.columns):
        raise EnsembleError(f"{label} predictions are missing columns: {sorted(missing)}")
    selected = predictions.loc[
        predictions["feature_set"].isin(expert_feature_sets)
        & predictions["model"].isin(base_models)
    ].copy()
    if selected.empty:
        raise EnsembleError(f"{label} predictions contain no requested experts")
    key = ["fold", "feature_cutoff"]
    coverage = selected.groupby([*key, "feature_set"], sort=False)["model"].agg(set)
    expected_models = set(base_models)
    if any(models != expected_models for models in coverage):
        raise EnsembleError(f"{label} expert rows do not have identical base-model coverage")
    groups_per_key = coverage.groupby(level=key).size()
    if (groups_per_key != len(expert_feature_sets)).any():
        raise EnsembleError(f"{label} expert rows do not have identical row coverage")
    targets = selected.groupby(key, sort=False)[["target_return", "target_end"]].nunique(
        dropna=False
    )
    if (targets != 1).any().any():
        raise EnsembleError(f"{label} expert target mismatch")
    selected["target_end"] = pd.to_datetime(selected["target_end"], utc=True, errors="coerce")
    averaged = (
        selected.groupby([*key, "feature_set"], sort=False, as_index=False)
        .agg(
            target_return=("target_return", "first"),
            target_end=("target_end", "first"),
            prediction=("prediction", "mean"),
        )
    )
    table = averaged.pivot(index=key, columns="feature_set", values="prediction")
    table = table.reindex(columns=list(expert_feature_sets))
    target_table = averaged.groupby(key, sort=False)["target_return"].first()
    target_end_table = averaged.groupby(key, sort=False)["target_end"].first()
    table = table.join(target_table).join(target_end_table).reset_index()
    numeric = table.loc[:, [*expert_feature_sets, "target_return"]].to_numpy(dtype=float)
    if table.isna().any().any() or not np.isfinite(numeric).all():
        raise EnsembleError(f"{label} expert table must be finite and complete")
    return table.sort_values(["fold", "feature_cutoff"]).reset_index(drop=True)


def _constrained_weights(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    if features.ndim != 2 or target.ndim != 1 or len(features) != len(target):
        raise EnsembleError("stacking arrays are not aligned")
    if len(target) < 2 or features.shape[1] < 2:
        raise EnsembleError("stacking requires at least two rows and two experts")
    expert_count = features.shape[1]
    if expert_count > 12:
        raise EnsembleError("simplex stacking supports at most twelve experts")
    best_weights: np.ndarray | None = None
    best_loss = float("inf")
    for active_count in range(1, expert_count + 1):
        for active in combinations(range(expert_count), active_count):
            selected = features[:, active]
            gram = selected.T @ selected
            kkt = np.block(
                [
                    [gram, np.ones((active_count, 1))],
                    [np.ones((1, active_count)), np.zeros((1, 1))],
                ]
            )
            right = np.concatenate([selected.T @ target, np.ones(1)])
            solution = np.linalg.lstsq(kkt, right, rcond=None)[0][:-1]
            if (solution < -1e-10).any():
                continue
            candidate = np.zeros(expert_count)
            candidate[list(active)] = np.clip(solution, 0.0, None)
            candidate /= candidate.sum()
            loss = float(np.mean((target - features @ candidate) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_weights = candidate
    if best_weights is None:
        raise EnsembleError("constrained stacking could not find simplex weights")
    return best_weights
