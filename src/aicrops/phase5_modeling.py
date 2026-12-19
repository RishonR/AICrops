"""Frozen, leakage-safe Phase 5 modeling-readiness pipeline.

The module proves the engineering contract on synthetic or fixture data. It does not
turn synthetic scores into empirical evidence and defaults to a development-only target
read boundary that cannot open the 2025 target file.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .leakage import LeakageError, assert_leakage_safe


class ModelingReadinessError(ValueError):
    """Raised when frozen Phase 5 design or read-boundary contracts are violated."""


M0_MIN_PRIOR_SEASONS = 3


@dataclass(frozen=True)
class Phase5Design:
    model_families: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5")
    satellite_lags: tuple[str, ...] = ("1d", "1w", "2w", "4w")
    horizons_weeks: tuple[int, ...] = (1, 2, 4)
    initial_train_years: tuple[int, ...] = (2017, 2018, 2019, 2020)
    development_years: tuple[int, ...] = (2021, 2022, 2023, 2024)
    terminal_year: int = 2025
    primary_horizon_weeks: int = 1
    primary_model: str = "elastic_net"
    robustness_models: tuple[str, ...] = ("hist_gradient_boosting",)
    primary_estimand: str = "delta_mae_M2_minus_M3_GLOBAL"


PHASE5_DESIGN = Phase5Design()
_INDEX_NAMES = ("ndvi", "evi", "ndmi", "nbr2")
_REQUIRED = {
    "row_id",
    "season",
    "feature_cutoff",
    "availability_time",
    "target_start",
    "target_end",
    "horizon_weeks",
    "crop_stage",
    "target_return",
}


@dataclass(frozen=True)
class DieboldMarianoResult:
    loss: str
    mean_loss_differential: float
    hac_lag: int
    hac_variance: float
    dm_statistic: float
    hln_statistic: float
    p_value: float
    observations: int


def validate_phase5_panel(frame: pd.DataFrame, *, allow_terminal: bool = True) -> None:
    """Validate exact horizons, unique pairing keys, causal timing, and terminal isolation."""
    missing = _REQUIRED.difference(frame.columns)
    if missing:
        raise ModelingReadinessError(f"Phase 5 panel missing columns: {sorted(missing)}")
    if frame.empty:
        raise ModelingReadinessError("Phase 5 panel cannot be empty")
    if frame["row_id"].isna().any() or frame["row_id"].astype(str).duplicated().any():
        raise ModelingReadinessError("row_id must be nonmissing and unique")
    horizons = set(pd.to_numeric(frame["horizon_weeks"], errors="coerce"))
    if horizons != set(PHASE5_DESIGN.horizons_weeks):
        raise ModelingReadinessError("panel must contain all frozen 1, 2, and 4 week horizons")
    if not allow_terminal and (pd.to_numeric(frame["season"]) == 2025).any():
        raise ModelingReadinessError("terminal 2025 outcomes are sealed in development mode")
    try:
        assert_leakage_safe(frame)
    except LeakageError as error:
        raise ModelingReadinessError(f"leakage guard rejected Phase 5 panel: {error}") from error
    numeric = pd.to_numeric(frame["target_return"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ModelingReadinessError("target_return must be finite")


def load_phase5_dataset(
    dataset_directory: Path,
    *,
    open_terminal: bool = False,
    frozen_authority_gate: Path | None = None,
) -> pd.DataFrame:
    """Load target-free features then only the explicitly authorized target partition.

    In development mode the terminal path is neither stat'ed nor opened. This is an input
    boundary, not a downstream filter.
    """
    features_path = dataset_directory / "features.csv"
    development_path = dataset_directory / "targets" / "development.csv"
    features = pd.read_csv(features_path)
    development = pd.read_csv(development_path)
    targets = [development]
    if open_terminal:
        _validate_frozen_authority_gate(frozen_authority_gate)
        targets.append(pd.read_csv(dataset_directory / "targets" / "terminal_2025.csv"))
    target_frame = pd.concat(targets, ignore_index=True)
    if target_frame["row_id"].duplicated().any():
        raise ModelingReadinessError("target partitions contain duplicate row_id values")
    allowed_features = features if open_terminal else features.loc[features["season"] != 2025]
    merged = allowed_features.merge(target_frame, on="row_id", how="inner", validate="one_to_one")
    validate_phase5_panel(merged, allow_terminal=open_terminal)
    return merged


def _validate_frozen_authority_gate(path: Path | None) -> None:
    if path is None:
        raise ModelingReadinessError(
            "a frozen-authority gate is required to open terminal outcomes"
        )
    try:
        gate = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelingReadinessError("frozen-authority gate is missing or invalid") from error
    if gate != {"status": "frozen", "terminal_year": PHASE5_DESIGN.terminal_year}:
        raise ModelingReadinessError("frozen-authority gate does not authorize terminal year 2025")


def build_fold_safe_satellite_features(
    frame: pd.DataFrame,
    *,
    satellite_columns: list[str],
    training_seasons: tuple[int, ...],
    test_season: int,
) -> pd.DataFrame:
    """Build raw, expected-condition and anomaly values from outer-training seasons only."""
    if len(training_seasons) < 3 or test_season in training_seasons:
        raise ModelingReadinessError("fold-safe normals need >=3 prior training seasons")
    missing = set(satellite_columns).difference(frame.columns)
    if missing:
        raise ModelingReadinessError(f"satellite columns missing: {sorted(missing)}")
    result = frame.copy()
    if result["crop_stage"].isna().any():
        raise ModelingReadinessError("crop_stage must be present for fold-safe expectations")
    training = result.loc[result["season"].isin(training_seasons)]
    for column in satellite_columns:
        expected = pd.Series(np.nan, index=result.index, dtype=float)
        for season in training_seasons:
            leave_one_out = training.loc[training["season"] != season]
            normal = leave_one_out.groupby("crop_stage", sort=False)[column].mean()
            mask = result["season"] == season
            expected.loc[mask] = result.loc[mask, "crop_stage"].map(normal)
        held_out_normal = training.groupby("crop_stage", sort=False)[column].mean()
        held_out_mask = result["season"] == test_season
        expected.loc[held_out_mask] = result.loc[held_out_mask, "crop_stage"].map(held_out_normal)
        result[f"{column}_expected"] = expected
        result[f"{column}_anomaly"] = result[column] - result[f"{column}_expected"]
    result.attrs["normal_training_seasons"] = tuple(training_seasons)
    result.attrs["held_out_season"] = test_season
    return result


def diebold_mariano_absolute_loss(
    actual: np.ndarray,
    control_prediction: np.ndarray,
    augmented_prediction: np.ndarray,
    *,
    hac_lag: int,
    forecast_horizon: int = 1,
) -> DieboldMarianoResult:
    """Paired absolute-loss DM test with Newey-West HAC and HLN small-sample correction."""
    y, control, augmented = (
        np.asarray(v, dtype=float) for v in (actual, control_prediction, augmented_prediction)
    )
    if y.ndim != 1 or len(y) < 3 or len(y) != len(control) or len(y) != len(augmented):
        raise ModelingReadinessError("DM arrays must be paired one-dimensional samples")
    if not all(np.isfinite(v).all() for v in (y, control, augmented)):
        raise ModelingReadinessError("DM arrays must be finite")
    if hac_lag < 0 or hac_lag >= len(y):
        raise ModelingReadinessError("HAC lag must be non-negative and below sample size")
    differential = np.abs(y - control) - np.abs(y - augmented)
    centered = differential - differential.mean()
    n = len(y)
    gamma0 = float(np.dot(centered, centered) / n)
    variance = gamma0
    for lag in range(1, hac_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        variance += 2 * (1 - lag / (hac_lag + 1)) * covariance
    variance = max(variance, np.finfo(float).eps)
    statistic = float(differential.mean() / math.sqrt(variance / n))
    correction_term = (
        n + 1 - 2 * forecast_horizon + forecast_horizon * (forecast_horizon - 1) / n
    ) / n
    hln = statistic * math.sqrt(max(correction_term, 0.0))
    p_value = float(2 * (1 - NormalDist().cdf(abs(hln))))
    return DieboldMarianoResult(
        "absolute", float(differential.mean()), hac_lag, variance, statistic, hln, p_value, n
    )


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm step-down multiplicity-adjusted p-values in original order."""
    if not p_values or any(not np.isfinite(p) or p < 0 or p > 1 for p in p_values):
        raise ModelingReadinessError("Holm p-values must be a nonempty finite [0,1] list")
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def historical_seasonal_mean_predictions(
    train: pd.DataFrame, test: pd.DataFrame, *, minimum_prior_seasons: int = M0_MIN_PRIOR_SEASONS
) -> np.ndarray:
    """Return the frozen M0 historical week-of-year mean with zero fallback."""
    required = {"season", "feature_cutoff", "target_return"}
    missing = required.difference(train.columns).union(required.difference(test.columns))
    if missing:
        raise ModelingReadinessError(f"M0 seasonal frames missing columns: {sorted(missing)}")
    if minimum_prior_seasons < M0_MIN_PRIOR_SEASONS:
        raise ModelingReadinessError("M0 seasonal mean requires at least three prior seasons")
    train_weeks = (
        pd.to_datetime(train["feature_cutoff"], utc=True).dt.isocalendar().week.astype(int)
    )
    test_weeks = pd.to_datetime(test["feature_cutoff"], utc=True).dt.isocalendar().week.astype(int)
    train_years = pd.to_numeric(train["season"], errors="raise").astype(int)
    test_years = pd.to_numeric(test["season"], errors="raise").astype(int)
    target = pd.to_numeric(train["target_return"], errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ModelingReadinessError("M0 seasonal training targets must be finite")
    predictions = np.zeros(len(test), dtype=float)
    for position, (year, week) in enumerate(zip(test_years, test_weeks, strict=True)):
        eligible = train.loc[(train_years < year) & (train_weeks == week)].copy()
        eligible["_season"] = train_years.loc[eligible.index]
        eligible = eligible.drop_duplicates("_season")
        if eligible["_season"].nunique() >= minimum_prior_seasons:
            predictions[position] = float(eligible["target_return"].mean())
    return predictions


def _feature_families(frame: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric = set(frame.select_dtypes(include="number").columns)
    market = sorted(c for c in numeric if c.startswith(("market_", "price_", "return_")))
    controls = sorted(c for c in numeric if c.startswith(("usda_", "control_")))
    satellite = sorted(
        c
        for c in numeric
        if c.lower().startswith(_INDEX_NAMES)
        and "global" in c.lower()
        and not c.endswith(("_expected", "_anomaly"))
    )
    if not market or not controls or not satellite:
        raise ModelingReadinessError("M1/M2/M3 require market, USDA/control, and GLOBAL indices")
    required_indices = {name for name in _INDEX_NAMES if any(c.startswith(name) for c in satellite)}
    if required_indices != set(_INDEX_NAMES):
        raise ModelingReadinessError("M3 requires GLOBAL NDVI, EVI, NDMI, and NBR2")
    return market, controls, satellite


def _satellite_scopes(frame: pd.DataFrame) -> dict[str, list[str]]:
    numeric = set(frame.select_dtypes(include="number").columns)
    scopes: dict[str, list[str]] = {}
    for scope in ("global", "us", "foreign"):
        columns = sorted(
            column
            for column in numeric
            if column.lower().startswith(_INDEX_NAMES)
            and f"_{scope}" in column.lower()
            and not column.endswith(("_expected", "_anomaly"))
        )
        present = {name for name in _INDEX_NAMES if any(c.startswith(name) for c in columns)}
        if present != set(_INDEX_NAMES):
            raise ModelingReadinessError(
                f"{scope.upper()} decomposition requires NDVI, EVI, NDMI, and NBR2"
            )
        scopes[scope] = columns
    return scopes


def _add_lags(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.sort_values(["season", "feature_cutoff"]).copy()
    cutoffs = pd.to_datetime(result["feature_cutoff"], utc=True)
    lagged: dict[str, list[Any]] = {}
    for lag in PHASE5_DESIGN.satellite_lags:
        for column in columns:
            lookup = {
                (season, cutoff): value
                for season, cutoff, value in zip(
                    result["season"], cutoffs, result[column], strict=True
                )
            }
            lagged[f"{column}_lag{lag}"] = [
                lookup.get(
                    (
                        season,
                        cutoff - pd.Timedelta(days={"1d": 1, "1w": 7, "2w": 14, "4w": 28}[lag]),
                    ),
                    np.nan,
                )
                for season, cutoff in zip(result["season"], cutoffs, strict=True)
            ]
    return pd.concat([result, pd.DataFrame(lagged, index=result.index)], axis=1)


def _metric(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    denominator = float(np.sum(actual**2))
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
        "oos_r2": float(1 - np.sum((actual - prediction) ** 2) / denominator)
        if denominator
        else float("nan"),
        "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(prediction))),
    }


def _fit_predict(
    model_name: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str], seed: int
) -> tuple[np.ndarray, Any]:
    if model_name == "elastic_net":
        estimator: Any = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20_000, random_state=seed),
        )
    elif model_name == "hist_gradient_boosting":
        estimator = make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                max_iter=50, max_depth=3, learning_rate=0.05, random_state=seed
            ),
        )
    else:
        raise ModelingReadinessError(f"unknown model: {model_name}")
    target_scaled = TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler())
    target_scaled.fit(train[features], train["target_return"])
    return np.asarray(target_scaled.predict(test[features]), dtype=float), target_scaled


def _bootstrap_mae_delta(
    actual: np.ndarray,
    control: np.ndarray,
    augmented: np.ndarray,
    seasons: np.ndarray,
    *,
    block_size: int,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    starts = [
        i
        for i in range(len(actual) - block_size + 1)
        if np.all(seasons[i : i + block_size] == seasons[i])
    ]
    if not starts:
        raise ModelingReadinessError("no non-circular within-season bootstrap block exists")
    count = math.ceil(len(actual) / block_size)
    values = []
    for _ in range(repetitions):
        idx = np.concatenate([np.arange(s, s + block_size) for s in rng.choice(starts, count)])[
            : len(actual)
        ]
        values.append(
            mean_absolute_error(actual[idx], control[idx])
            - mean_absolute_error(actual[idx], augmented[idx])
        )
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def run_phase5(
    frame: pd.DataFrame,
    output_directory: Path,
    *,
    synthetic: bool = False,
    seed: int = 1729,
    bootstrap_repetitions: int = 1000,
) -> dict[str, Any]:
    """Run the frozen expanding development evaluation and publish readiness artifacts."""
    if not synthetic:
        raise ModelingReadinessError(
            "legacy fixture runner has no approved real satellite executor authority; "
            "use replayed M0/M1/M2 artifacts until an exact real satellite panel is sealed"
        )
    final_output = output_directory
    staging = final_output.with_name(f".{final_output.name}.staging")
    if final_output.exists() or staging.exists():
        raise ModelingReadinessError("output directory must not already exist")
    validate_phase5_panel(frame)
    if bootstrap_repetitions < 100:
        raise ModelingReadinessError("at least 100 bootstrap repetitions are required")
    market, controls, _ = _feature_families(frame)
    satellite_scopes = _satellite_scopes(frame)
    all_satellite = sorted({column for columns in satellite_scopes.values() for column in columns})
    ordered = frame.copy()
    for column in ("feature_cutoff", "availability_time", "target_start", "target_end"):
        ordered[column] = pd.to_datetime(ordered[column], utc=True)
    ordered = ordered.sort_values(["feature_cutoff", "horizon_weeks"]).reset_index(drop=True)
    if not set(PHASE5_DESIGN.initial_train_years).issubset(set(ordered["season"])):
        raise ModelingReadinessError("initial 2017-2020 training seasons are required")
    output_directory = staging
    output_directory.mkdir(parents=True)
    tables = output_directory / "tables"
    figures = output_directory / "figures"
    tables.mkdir()
    figures.mkdir()
    prediction_rows: list[pd.DataFrame] = []
    performance_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    models = (PHASE5_DESIGN.primary_model, *PHASE5_DESIGN.robustness_models)
    for horizon in PHASE5_DESIGN.horizons_weeks:
        horizon_frame = ordered.loc[ordered["horizon_weeks"] == horizon].copy()
        if horizon_frame.empty:
            continue
        for test_year in PHASE5_DESIGN.development_years:
            train_years = tuple(range(2017, test_year))
            available = horizon_frame.loc[
                horizon_frame["season"].isin((*train_years, test_year))
            ].copy()
            transformed = build_fold_safe_satellite_features(
                available,
                satellite_columns=all_satellite,
                training_seasons=train_years,
                test_season=test_year,
            )
            transformed_scopes = {
                scope: columns
                + [f"{c}_expected" for c in columns]
                + [f"{c}_anomaly" for c in columns]
                for scope, columns in satellite_scopes.items()
            }
            transformed = _add_lags(
                transformed,
                sorted({column for columns in transformed_scopes.values() for column in columns}),
            )
            test = transformed.loc[transformed["season"] == test_year].copy()
            if test.empty:
                continue
            test_start = test["feature_cutoff"].min()
            train = transformed.loc[
                transformed["season"].isin(train_years) & (transformed["target_end"] < test_start)
            ].copy()
            if train.empty:
                raise ModelingReadinessError(
                    f"overlap purge removes fold training rows for {test_year}"
                )
            fold_rows.append(
                {
                    "horizon_weeks": horizon,
                    "test_season": test_year,
                    "train_seasons": list(train_years),
                    "train_rows_after_purge": len(train),
                    "test_rows": len(test),
                    "test_start": str(test_start),
                }
            )
            for model_name in models:
                for family, lag, features, matched_features in _family_variants(
                    market, controls, transformed_scopes
                ):
                    valid_train = train.dropna(subset=matched_features)
                    valid_test = test.dropna(subset=matched_features)
                    if valid_train.empty or valid_test.empty:
                        continue
                    if family == "M0_ZERO":
                        prediction = np.zeros(len(valid_test))
                        fitted = None
                    elif family == "M0_SEASONAL":
                        prediction = historical_seasonal_mean_predictions(valid_train, valid_test)
                        fitted = None
                    else:
                        prediction, fitted = _fit_predict(
                            model_name, valid_train, valid_test, features, seed
                        )
                    actual = valid_test["target_return"].to_numpy(dtype=float)
                    row = valid_test[["row_id", "season", "feature_cutoff", "target_return"]].copy()
                    row["horizon_weeks"] = horizon
                    row["test_season"] = test_year
                    row["model"] = model_name
                    row["model_family"] = family
                    row["satellite_lag"] = lag
                    row["prediction"] = prediction
                    prediction_rows.append(row)
                    performance_rows.append(
                        {
                            "horizon_weeks": horizon,
                            "test_season": test_year,
                            "model": model_name,
                            "model_family": family,
                            "satellite_lag": lag,
                            "rows": len(row),
                            **_metric(actual, prediction),
                        }
                    )
                    if family == "M3" and model_name == "elastic_net" and fitted is not None:
                        _append_coefficients(
                            coefficient_rows, fitted, features, horizon, test_year, lag
                        )
    if not prediction_rows:
        raise ModelingReadinessError("no development fold produced predictions")
    predictions = pd.concat(prediction_rows, ignore_index=True)
    performance = pd.DataFrame(performance_rows)
    uncertainty = _uncertainty_table(predictions, bootstrap_repetitions, seed)
    lag_response = uncertainty.loc[
        :,
        [
            "horizon_weeks",
            "model",
            "satellite_lag",
            "delta_mae_M2_minus_M3",
            "ci_low",
            "ci_high",
            "dm_hln_statistic",
            "dm_p_value",
            "holm_p_value",
        ],
    ]
    coefficients = pd.DataFrame(coefficient_rows)
    geography_decomposition = performance.loc[
        performance["model_family"].isin(("M3", "M3_US", "M3_FOREIGN"))
    ].copy()
    geography_decomposition["geography"] = geography_decomposition["model_family"].map(
        {"M3": "GLOBAL", "M3_US": "US", "M3_FOREIGN": "FOREIGN"}
    )
    predictions.to_csv(tables / "predictions.csv", index=False)
    performance.to_csv(tables / "oos_performance.csv", index=False)
    lag_response.to_csv(tables / "lag_response.csv", index=False)
    coefficients.to_csv(tables / "coefficients.csv", index=False)
    uncertainty.to_csv(tables / "uncertainty.csv", index=False)
    geography_decomposition.to_csv(tables / "geography_decomposition.csv", index=False)
    (output_directory / "folds.json").write_text(
        json.dumps(fold_rows, indent=2) + "\n", encoding="utf-8"
    )
    evidence = "synthetic_non_confirmatory" if synthetic else "development_only_non_confirmatory"
    _write_figures(performance, lag_response, coefficients, figures, evidence)
    readiness = {
        "schema_version": 1,
        "status": "implemented",
        "evidence_status": evidence,
        "implemented": [
            "M0-M3",
            "expanding_2021_2024",
            "overlap_purge",
            "fold_safe_transforms",
            "DM_HAC_HLN_Holm",
            "within_season_block_CI",
            "US_FOREIGN_decomposition",
            "tables_and_figures",
        ],
        "missing": [],
        "broken": [],
        "blocked_on_final_data": [
            "authoritative Phase 4B handcrafted dataset is not frozen in this worktree",
            "M4/M5 require authorized Prithvi embeddings",
            "terminal 2025 requires explicit frozen-authority gate",
        ],
        "model_families": {
            "M0": "implemented: M0_ZERO and M0_SEASONAL",
            "M1": "implemented",
            "M2": "implemented",
            "M3": "implemented",
            "M4": "blocked_on_final_data",
            "M5": "blocked_on_final_data",
        },
        "design": asdict(PHASE5_DESIGN),
    }
    (output_directory / "readiness_report.json").write_text(
        json.dumps(readiness, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = _write_manifest(output_directory, evidence)
    output_directory.rename(final_output)
    return {"status": "implemented", "readiness": readiness, "manifest": manifest}


def _family_variants(
    market: list[str], controls: list[str], satellite: dict[str, list[str]]
) -> list[tuple[str, str, list[str], list[str]]]:
    variants: list[tuple[str, str, list[str], list[str]]] = [
        ("M0_ZERO", "NOT_APPLICABLE", [], []),
        ("M0_SEASONAL", "NOT_APPLICABLE", [], []),
    ]
    for lag in PHASE5_DESIGN.satellite_lags:
        m3 = market + controls + [f"{c}_lag{lag}" for c in satellite["global"]]
        variants.extend(
            (
                ("M1", lag, market, m3),
                ("M2", lag, market + controls, m3),
                ("M3", lag, m3, m3),
                (
                    "M3_US",
                    lag,
                    market + controls + [f"{c}_lag{lag}" for c in satellite["us"]],
                    market + controls + [f"{c}_lag{lag}" for c in satellite["us"]],
                ),
                (
                    "M3_FOREIGN",
                    lag,
                    market + controls + [f"{c}_lag{lag}" for c in satellite["foreign"]],
                    market + controls + [f"{c}_lag{lag}" for c in satellite["foreign"]],
                ),
            )
        )
    return variants


def _append_coefficients(
    rows: list[dict[str, Any]],
    fitted: Any,
    features: list[str],
    horizon: int,
    test_year: int,
    lag: str,
) -> None:
    pipeline = fitted.regressor_
    estimator = pipeline.named_steps["elasticnet"]
    for feature, coefficient in zip(features, estimator.coef_, strict=True):
        rows.append(
            {
                "horizon_weeks": horizon,
                "test_season": test_year,
                "satellite_lag": lag,
                "feature": feature,
                "standardized_coefficient": float(coefficient),
            }
        )


def _uncertainty_table(predictions: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, model), group in predictions.groupby(["horizon_weeks", "model"], sort=True):
        lag_rows: list[dict[str, Any]] = []
        for lag in PHASE5_DESIGN.satellite_lags:
            m2 = group.loc[group["model_family"] == "M2"]
            m3 = group.loc[(group["model_family"] == "M3") & (group["satellite_lag"] == lag)]
            m2 = m2.loc[m2["satellite_lag"] == lag]
            pair_keys = [
                "row_id",
                "season",
                "feature_cutoff",
                "horizon_weeks",
                "test_season",
                "model",
            ]
            if set(map(tuple, m2[pair_keys].to_numpy())) != set(
                map(tuple, m3[pair_keys].to_numpy())
            ):
                raise ModelingReadinessError("M2/M3 paired prediction keys differ")
            paired = m2.merge(
                m3,
                on=[
                    "row_id",
                    "season",
                    "feature_cutoff",
                    "target_return",
                    "horizon_weeks",
                    "test_season",
                    "model",
                ],
                suffixes=("_m2", "_m3"),
                validate="one_to_one",
            )
            if paired.empty:
                continue
            actual = paired["target_return"].to_numpy(dtype=float)
            control = paired["prediction_m2"].to_numpy(dtype=float)
            augmented = paired["prediction_m3"].to_numpy(dtype=float)
            horizon_number = int(str(horizon))
            dm = diebold_mariano_absolute_loss(
                actual,
                control,
                augmented,
                hac_lag=min(
                    max(horizon_number, {"1d": 1, "1w": 1, "2w": 2, "4w": 4}[lag]), len(paired) - 1
                ),
                forecast_horizon=horizon_number,
            )
            low, high = _bootstrap_mae_delta(
                actual,
                control,
                augmented,
                paired["season"].to_numpy(),
                block_size=min(2, int(paired.groupby("season").size().max())),
                repetitions=repetitions,
                seed=seed + {"1d": 1, "1w": 7, "2w": 14, "4w": 28}[lag],
            )
            lag_rows.append(
                {
                    "horizon_weeks": horizon_number,
                    "model": str(model),
                    "satellite_lag": lag,
                    "paired_rows": len(paired),
                    "m2_mae": float(mean_absolute_error(actual, control)),
                    "m3_mae": float(mean_absolute_error(actual, augmented)),
                    "delta_mae_M2_minus_M3": float(
                        mean_absolute_error(actual, control)
                        - mean_absolute_error(actual, augmented)
                    ),
                    "ci_low": low,
                    "ci_high": high,
                    "dm_hac_lag": dm.hac_lag,
                    "dm_hln_statistic": dm.hln_statistic,
                    "dm_p_value": dm.p_value,
                }
            )
        adjusted = holm_adjust([float(row["dm_p_value"]) for row in lag_rows]) if lag_rows else []
        for row, value in zip(lag_rows, adjusted, strict=True):
            row["holm_p_value"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def _write_figures(
    performance: pd.DataFrame,
    lag_response: pd.DataFrame,
    coefficients: pd.DataFrame,
    directory: Path,
    evidence: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ModelingReadinessError(
            "publication figures require the 'viz' extra (matplotlib)"
        ) from error
    status = evidence.replace("_", " ").title()
    primary = performance.loc[
        (performance["horizon_weeks"] == PHASE5_DESIGN.primary_horizon_weeks)
        & (performance["model"] == PHASE5_DESIGN.primary_model)
    ]
    series = primary.groupby("model_family")["mae"].mean()
    figure, axis = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    series.rename(index={"M3_US": "M3 US", "M3_FOREIGN": "M3 Foreign"}).plot(
        kind="bar", ax=axis, color="#2b6f8a"
    )
    axis.set_xlabel("Model family")
    axis.set_ylabel("Mean absolute error")
    axis.set_title(f"One-week development performance â€” {status}")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(directory / "oos_performance.png", dpi=300)
    plt.close(figure)

    primary_lag = lag_response.loc[
        (lag_response["horizon_weeks"] == PHASE5_DESIGN.primary_horizon_weeks)
        & (lag_response["model"] == PHASE5_DESIGN.primary_model)
    ].sort_values("satellite_lag")
    figure, axis = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    axis.plot(
        primary_lag["satellite_lag"],
        primary_lag["delta_mae_M2_minus_M3"],
        marker="o",
        color="#2b6f8a",
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(PHASE5_DESIGN.satellite_lags)
    axis.set_xlabel("Satellite information lag")
    axis.set_ylabel("MAE(M2) âˆ’ MAE(M3 GLOBAL)")
    axis.set_title(f"One-week satellite lag response â€” {status}")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(directory / "lag_response.png", dpi=300)
    plt.close(figure)

    importance = (
        coefficients.groupby("feature")["standardized_coefficient"].mean().abs().nlargest(15)
    )
    figure, axis = plt.subplots(figsize=(8.2, 5.5), layout="constrained")
    importance.sort_values().plot(kind="barh", ax=axis, color="#2b6f8a")
    axis.set_xlabel("Mean absolute standardized coefficient")
    axis.set_ylabel("Feature")
    axis.set_title(f"Elastic Net coefficient interpretation â€” {status}")
    axis.grid(axis="x", alpha=0.25)
    figure.savefig(directory / "feature_interpretation.png", dpi=300)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for horizon, rows in lag_response.loc[
        lag_response["model"] == PHASE5_DESIGN.primary_model
    ].groupby("horizon_weeks"):
        rows = rows.sort_values("satellite_lag")
        point = rows["delta_mae_M2_minus_M3"].to_numpy()
        errors = np.maximum(0, np.vstack((point - rows["ci_low"], rows["ci_high"] - point)))
        axis.errorbar(
            rows["satellite_lag"],
            point,
            yerr=errors,
            marker="o",
            capsize=3,
            label=f"{horizon}-week horizon",
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(PHASE5_DESIGN.satellite_lags)
    axis.set_xlabel("Satellite information lag")
    axis.set_ylabel("MAE(M2) âˆ’ MAE(M3 GLOBAL), paired 95% CI")
    axis.set_title(f"Paired within-season block uncertainty â€” {status}")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(directory / "uncertainty_ci.png", dpi=300)
    plt.close(figure)


def _write_manifest(root: Path, evidence: str) -> dict[str, Any]:
    paths = sorted(
        path for path in root.rglob("*") if path.is_file() and path.name != "manifest.json"
    )
    hashes = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths
    }
    manifest = {
        "schema_version": 1,
        "evidence_status": evidence,
        "checksum_algorithm": "sha256",
        "artifact_sha256": hashes,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def replay_phase5_run(run_directory: Path) -> dict[str, Any]:
    """Replay every persisted artifact checksum and readiness status."""
    try:
        manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelingReadinessError("Phase 5 manifest is missing or invalid") from error
    hashes = manifest.get("artifact_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ModelingReadinessError("Phase 5 manifest inventory is empty")
    present = {
        path.relative_to(run_directory).as_posix()
        for path in run_directory.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if present != set(hashes):
        raise ModelingReadinessError("Phase 5 artifact inventory has missing or extra files")
    for relative, expected in hashes.items():
        path = (run_directory / relative).resolve()
        try:
            path.relative_to(run_directory.resolve())
        except ValueError as error:
            raise ModelingReadinessError("manifest path escapes the run directory") from error
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ModelingReadinessError(f"artifact replay failed: {relative}")
    return {
        "status": "pass",
        "artifact_count": len(hashes),
        "evidence_status": manifest["evidence_status"],
    }
