"""Leakage-safe real-development runner for frozen Phase 5 M1 and M2."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .m0 import (
    DEVELOPMENT_YEARS,
    HORIZONS_WEEKS,
    INITIAL_YEARS,
    load_phase2_development_targets,
    sha256_path,
)

M1_FEATURES = (
    "lagged_return_1w",
    "lagged_return_2w",
    "lagged_return_4w",
    "rolling_volatility_4w",
    "week_of_year",
    "week_sin",
    "week_cos",
    "days_to_first_notice",
    "days_to_last_trade",
)
M2_CONTROL_FEATURES = (
    "us_top10_mean_tmax_c",
    "us_top10_precip_sum_mm",
    "us_top10_gdd_c_days",
    "us_top10_extreme_heat_days",
    "crop_stage_bin",
    "growing_season_fraction",
    "days_since_typical_planting",
    "psd_six_geography_production_1000mt",
    "psd_six_geography_ending_stocks_1000mt",
    "psd_six_geography_stocks_to_use",
    "psd_us_production_1000mt",
    "psd_us_ty_exports_1000mt",
    "psd_brazil_ty_exports_1000mt",
)
M2_FEATURES = M1_FEATURES + M2_CONTROL_FEATURES
PSD_FEATURES = tuple(feature for feature in M2_CONTROL_FEATURES if feature.startswith("psd_"))
ELASTIC_NET_ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
ELASTIC_NET_L1_RATIO = 0.5
ESTIMATORS = ("elastic_net", "hist_gradient_boosting")
SEED = 1729
PHASE2_MANIFEST_SHA256 = "dcc0ee2343012c9abe37a84159330d7cadb76263542b4bdd439671f606fdbf21"
PHASE3_REMEDIATION_MANIFEST_SHA256 = (
    "86097c1357867b8b6de1cecf0d397bada98e2be84629ca8c6c2bbe9094ce7ba4"
)
_KEYS = ("season", "week_id", "feature_cutoff")
_PAIR_KEYS = (
    "row_id",
    "season",
    "week_id",
    "contract_symbol",
    "feature_cutoff",
    "target_end",
    "horizon_weeks",
    "target_return",
)
_IDENTITY_KEYS = tuple(key for key in _PAIR_KEYS if key != "target_return")


class M1M2Error(RuntimeError):
    """Raised when the frozen M1/M2 data, modeling, or artifact contract fails."""


@dataclass(frozen=True)
class M1M2Inputs:
    target_path: Path
    mapping_path: Path
    market_path: Path
    control_path: Path
    public_control_path: Path
    m0_predictions_path: Path
    phase2_manifest_path: Path
    phase3_manifest_path: Path
    feature_authority_path: Path


def _read_development_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read only rows with crop_year <= 2024 from a non-target feature parquet."""
    frame = pd.read_parquet(path, columns=columns, filters=[("crop_year", "<=", 2024)])
    years = set(pd.to_numeric(frame["crop_year"], errors="raise").astype(int))
    if years != set(range(2017, 2025)) or 2025 in years:
        raise M1M2Error(f"development feature read must yield exactly 2017-2024: {path}")
    return frame


def _utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="raise")


def _assert_unique(frame: pd.DataFrame, keys: Iterable[str], label: str) -> None:
    keys = list(keys)
    if frame[list(keys)].isna().any().any() or frame.duplicated(keys).any():
        raise M1M2Error(f"{label} has missing or duplicate origin keys")


def validate_feature_allowlists(m1_features: tuple[str, ...], m2_features: tuple[str, ...]) -> None:
    """Reject any deviation from the exact frozen M1 and M2 feature sets."""
    prohibited = ("satellite", "prithvi", "ndvi", "evi", "ndmi", "nbr2", "vegetation")
    for feature in (*m1_features, *m2_features):
        if any(token in feature.lower() for token in prohibited):
            raise M1M2Error(f"prohibited M1/M2 feature: {feature}")
    if m1_features != M1_FEATURES:
        raise M1M2Error("M1 feature allowlist differs from frozen Phase 2 authority")
    if m2_features != M2_FEATURES:
        raise M1M2Error("M2 feature allowlist differs from frozen Phase 3B authority")


def _validate_authorities(inputs: M1M2Inputs) -> None:
    if sha256_path(inputs.phase2_manifest_path) != PHASE2_MANIFEST_SHA256:
        raise M1M2Error("Phase 2 manifest hash differs from frozen authority")
    if sha256_path(inputs.phase3_manifest_path) != PHASE3_REMEDIATION_MANIFEST_SHA256:
        raise M1M2Error("Phase 3B manifest hash differs from frozen authority")
    phase2 = json.loads(inputs.phase2_manifest_path.read_text(encoding="utf-8"))
    if tuple(phase2["market_feature_columns"]) != M1_FEATURES:
        raise M1M2Error("Phase 2 manifest market feature membership changed")
    phase2_files = {
        "target": "data/processed/december_contract_weekly_development_2017_2024.parquet",
        "mapping": "data/processed/december_contract_mapping.csv",
        "market": "data/processed/december_market_features.parquet",
    }
    phase2_paths = {
        "target": inputs.target_path,
        "mapping": inputs.mapping_path,
        "market": inputs.market_path,
    }
    for name, manifest_key in phase2_files.items():
        if sha256_path(phase2_paths[name]) != phase2["output_hashes"][manifest_key]:
            raise M1M2Error(f"Phase 2 {name} hash differs from manifest authority")

    feature_authority = pd.read_csv(inputs.feature_authority_path)
    included = feature_authority.loc[feature_authority["included"].astype(bool), "feature_name"]
    if tuple(included.astype(str)) != M2_CONTROL_FEATURES:
        raise M1M2Error("Phase 3B model-ready feature membership changed")
    phase3 = json.loads(inputs.phase3_manifest_path.read_text(encoding="utf-8"))
    phase3_files = {
        inputs.control_path: "data/processed/phase3_control_features_remediated.parquet",
        inputs.public_control_path: (
            "data/processed/global_public_corn_controls_remediated.parquet"
        ),
    }
    for path, manifest_key in phase3_files.items():
        if sha256_path(path) != phase3["file_hashes"][manifest_key]:
            raise M1M2Error(f"Phase 3B input hash differs from manifest: {path.name}")
    validate_feature_allowlists(M1_FEATURES, M2_FEATURES)


def load_m1_m2_development_panel(inputs: M1M2Inputs) -> pd.DataFrame:
    """Join the sealed development target partition to authorized M1/M2 features."""
    _validate_authorities(inputs)
    target = load_phase2_development_targets(inputs.target_path, inputs.mapping_path)
    market_columns = [
        "crop_year",
        "week_id",
        "forecast_origin_timestamp",
        "contract_symbol",
        *M1_FEATURES,
        "observation_timestamp",
        "availability_timestamp",
        "max_feature_information_timestamp",
        "feature_availability_status",
        "source_lineage_id",
    ]
    control_columns = [
        "crop_year",
        "week_id",
        "forecast_origin_timestamp",
        *M2_CONTROL_FEATURES,
        "max_weather_observation_date",
        "max_weather_availability_timestamp",
        "public_release_controls_status",
        "temperature_controls_model_ready",
        "public_controls_model_ready",
        "satellite_columns_present",
        "protocol_version",
    ]
    public_columns = [
        "crop_year",
        "week_id",
        "forecast_origin_timestamp",
        "report_vintage",
        "marketing_year",
        "availability_timestamp",
        "source",
        "source_hash",
        "availability_status",
        *PSD_FEATURES,
    ]
    market = _read_development_parquet(inputs.market_path, market_columns)
    controls = _read_development_parquet(inputs.control_path, control_columns)
    public = _read_development_parquet(inputs.public_control_path, public_columns)

    for frame in (market, controls, public):
        frame["feature_cutoff"] = _utc(frame.pop("forecast_origin_timestamp"))
        frame.rename(columns={"crop_year": "season"}, inplace=True)
        _assert_unique(frame, _KEYS, "feature input")
    market["market_availability_time"] = _utc(market.pop("availability_timestamp"))
    market["market_information_time"] = _utc(market["max_feature_information_timestamp"])
    controls["weather_availability_time"] = _utc(controls.pop("max_weather_availability_timestamp"))
    controls["weather_observation_time"] = _utc(controls["max_weather_observation_date"])
    public["psd_availability_time"] = _utc(public.pop("availability_timestamp"))

    if not market["feature_availability_status"].eq("available_by_forecast_origin").all():
        raise M1M2Error("market features are not all classified available by origin")
    if (market["market_availability_time"] > market["feature_cutoff"]).any() or (
        market["market_information_time"] > market["feature_cutoff"]
    ).any():
        raise M1M2Error("market feature timestamp exceeds forecast origin")
    weather_features = list(M2_CONTROL_FEATURES[:4])
    missing_weather_time = (
        controls["weather_availability_time"].isna() | controls["weather_observation_time"].isna()
    )
    missing_weather_values = controls[weather_features].isna().all(axis=1)
    if (
        (missing_weather_time != missing_weather_values).any()
        or (controls["weather_availability_time"] > controls["feature_cutoff"]).any()
        or (controls["weather_observation_time"] > controls["feature_cutoff"]).any()
    ):
        raise M1M2Error("weather feature timestamp exceeds forecast origin")
    if controls["satellite_columns_present"].astype(bool).any():
        raise M1M2Error("M1/M2 controls unexpectedly contain satellite columns")
    if (public["psd_availability_time"] > public["feature_cutoff"]).any():
        raise M1M2Error("future USDA PSD vintage detected")
    if not public["availability_status"].eq("conservative_next_month_origin").all():
        raise M1M2Error("USDA PSD row is not a prior valid available vintage")

    public_for_join = public[
        [
            *_KEYS,
            "report_vintage",
            "marketing_year",
            "psd_availability_time",
            "source",
            "source_hash",
            "availability_status",
            *PSD_FEATURES,
        ]
    ]
    controls = controls.merge(
        public_for_join, on=list(_KEYS), how="left", validate="one_to_one", suffixes=("", "_audit")
    )
    for feature in PSD_FEATURES:
        audit = f"{feature}_audit"
        if not np.allclose(controls[feature], controls[audit], equal_nan=True):
            raise M1M2Error(f"Phase 3B control differs from exact-vintage PSD audit: {feature}")
        controls.drop(columns=audit, inplace=True)

    panel = target.merge(
        market, on=list(_KEYS) + ["contract_symbol"], how="left", validate="many_to_one"
    )
    panel = panel.merge(controls, on=list(_KEYS), how="left", validate="many_to_one")
    if panel[list(M2_FEATURES)].isna().all(axis=0).any():
        missing = panel[list(M2_FEATURES)].columns[panel[list(M2_FEATURES)].isna().all()].tolist()
        raise M1M2Error(f"authorized feature is entirely missing after join: {missing}")
    if panel["report_vintage"].isna().any():
        raise M1M2Error("development target row lacks a prior-valid PSD vintage")
    if set(panel["season"].astype(int)) != set(range(2017, 2025)):
        raise M1M2Error("joined panel must contain exactly 2017-2024")
    validate_feature_allowlists(M1_FEATURES, M2_FEATURES)
    return panel.sort_values(["horizon_weeks", "feature_cutoff"]).reset_index(drop=True)


def _pipeline(
    features: tuple[str, ...], estimator_name: str, *, alpha: float, seed: int
) -> TransformedTargetRegressor:
    categorical = [feature for feature in features if feature == "crop_stage_bin"]
    numeric = [feature for feature in features if feature not in categorical]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    if estimator_name == "elastic_net":
        estimator: Any = ElasticNet(
            alpha=alpha,
            l1_ratio=ELASTIC_NET_L1_RATIO,
            max_iter=50_000,
            random_state=seed,
            selection="cyclic",
        )
    elif estimator_name == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=50, max_depth=3, learning_rate=0.05, random_state=seed
        )
    else:
        raise M1M2Error(f"unknown estimator: {estimator_name}")
    return TransformedTargetRegressor(
        regressor=Pipeline([("preprocess", preprocessor), ("estimator", estimator)]),
        transformer=StandardScaler(),
    )


def _purged_train(frame: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = frame.loc[frame["season"] == test_year].copy()
    if test.empty:
        raise M1M2Error(f"missing test rows for {test_year}")
    test_start = test["feature_cutoff"].min()
    train = frame.loc[(frame["season"] < test_year) & (frame["target_end"] < test_start)].copy()
    if not set(INITIAL_YEARS).issubset(set(train["season"].astype(int))):
        raise M1M2Error(f"insufficient purged initial history for {test_year}")
    if not (train["target_end"] < test_start).all():
        raise M1M2Error("target-overlap purge failed")
    return train, test


def _select_alpha(
    train: pd.DataFrame, features: tuple[str, ...], seed: int
) -> tuple[float, list[dict[str, Any]]]:
    years = sorted(int(value) for value in train["season"].unique())
    validation_years = years[3:]
    if not validation_years:
        raise M1M2Error("inner expanding tuning requires three prior years")
    records: list[dict[str, Any]] = []
    for alpha in ELASTIC_NET_ALPHA_GRID:
        losses: list[float] = []
        for validation_year in validation_years:
            validation = train.loc[train["season"] == validation_year]
            cutoff = validation["feature_cutoff"].min()
            inner_train = train.loc[
                (train["season"] < validation_year) & (train["target_end"] < cutoff)
            ]
            if inner_train["season"].nunique() < 3:
                continue
            fitted = _pipeline(features, "elastic_net", alpha=alpha, seed=seed)
            fitted.fit(inner_train[list(features)], inner_train["target_return"])
            prediction = fitted.predict(validation[list(features)])
            loss = float(mean_absolute_error(validation["target_return"], prediction))
            losses.append(loss)
            records.append(
                {
                    "alpha": alpha,
                    "validation_year": validation_year,
                    "inner_train_years": ",".join(map(str, sorted(inner_train["season"].unique()))),
                    "inner_train_rows": len(inner_train),
                    "validation_rows": len(validation),
                    "mae": loss,
                }
            )
        if not losses:
            raise M1M2Error(f"alpha {alpha} has no eligible inner expanding fold")
    mean_loss = pd.DataFrame(records).groupby("alpha", sort=True)["mae"].mean()
    best_loss = float(mean_loss.min())
    selected = min(
        float(str(alpha)) for alpha, value in mean_loss.items() if np.isclose(value, best_loss)
    )
    return selected, records


def generate_predictions(
    panel: pd.DataFrame, *, seed: int = SEED
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    prediction_parts: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    tuning_records: list[dict[str, Any]] = []
    for horizon in HORIZONS_WEEKS:
        horizon_frame = panel.loc[panel["horizon_weeks"] == horizon]
        for test_year in DEVELOPMENT_YEARS:
            train, test = _purged_train(horizon_frame, test_year)
            for family, features in (("M1", M1_FEATURES), ("M2", M2_FEATURES)):
                alpha, tuning = _select_alpha(train, features, seed)
                for record in tuning:
                    record.update(
                        {"horizon_weeks": horizon, "test_year": test_year, "model_family": family}
                    )
                tuning_records.extend(tuning)
                for estimator_name in ESTIMATORS:
                    selected_alpha = alpha if estimator_name == "elastic_net" else math.nan
                    fitted = _pipeline(features, estimator_name, alpha=alpha, seed=seed)
                    fitted.fit(train[list(features)], train["target_return"])
                    prediction = np.asarray(fitted.predict(test[list(features)]), dtype=float)
                    rows = test[list(_PAIR_KEYS)].copy()
                    rows["model_family"] = family
                    rows["estimator"] = estimator_name
                    rows["prediction"] = prediction
                    rows["fold_id"] = f"h{horizon}_test{test_year}"
                    rows["training_years"] = ",".join(map(str, sorted(train["season"].unique())))
                    rows["training_history_cutoff"] = train["target_end"].max()
                    rows["selected_alpha"] = selected_alpha
                    rows["l1_ratio"] = (
                        ELASTIC_NET_L1_RATIO if estimator_name == "elastic_net" else math.nan
                    )
                    rows["feature_set_sha256"] = hashlib.sha256(
                        "\n".join(features).encode()
                    ).hexdigest()
                    prediction_parts.append(rows)
                fold_records.append(
                    {
                        "horizon_weeks": horizon,
                        "test_year": test_year,
                        "model_family": family,
                        "train_years": sorted(int(value) for value in train["season"].unique()),
                        "train_rows_after_overlap_purge": len(train),
                        "test_rows": len(test),
                        "training_history_cutoff": train["target_end"].max().isoformat(),
                        "test_start": test["feature_cutoff"].min().isoformat(),
                        "selected_elastic_net_alpha": alpha,
                    }
                )
    predictions = (
        pd.concat(prediction_parts, ignore_index=True)
        .sort_values(["estimator", "model_family", "horizon_weeks", "feature_cutoff"])
        .reset_index(drop=True)
    )
    if set(predictions["season"].astype(int)) != set(DEVELOPMENT_YEARS) or 2025 in set(
        predictions["season"].astype(int)
    ):
        raise M1M2Error("predictions do not preserve the 2021-2024 development boundary")
    return predictions, fold_records, pd.DataFrame(tuning_records)


def _metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, estimator, horizon), group in predictions.groupby(
        ["model_family", "estimator", "horizon_weeks"], sort=True
    ):
        actual = group["target_return"].to_numpy(dtype=float)
        predicted = group["prediction"].to_numpy(dtype=float)
        denominator = float(np.sum(actual**2))
        rows.append(
            {
                "model_family": family,
                "estimator": estimator,
                "horizon_weeks": int(str(horizon)),
                "n": len(group),
                "mae": float(mean_absolute_error(actual, predicted)),
                "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
                "oos_r2_vs_zero": float(1 - np.sum((actual - predicted) ** 2) / denominator)
                if denominator
                else math.nan,
                "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
                "prediction_mean": float(np.mean(predicted)),
                "prediction_std": float(np.std(predicted, ddof=1)),
                "actual_mean": float(np.mean(actual)),
                "actual_std": float(np.std(actual, ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def _load_m0(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {*_PAIR_KEYS, "comparator", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise M1M2Error(f"frozen M0 predictions missing columns: {sorted(missing)}")
    frame["feature_cutoff"] = _utc(frame["feature_cutoff"])
    frame["target_end"] = _utc(frame["target_end"])
    if set(frame["comparator"]) != {"M0_ZERO", "M0_SEASONAL"} or 2025 in set(
        frame["season"].astype(int)
    ):
        raise M1M2Error("frozen M0 comparator or terminal boundary is invalid")
    return frame


def _validate_m0_alignment(predictions: pd.DataFrame, m0: pd.DataFrame) -> None:
    expected = set(
        map(
            tuple,
            m0.loc[m0["comparator"] == "M0_ZERO", list(_IDENTITY_KEYS)]
            .astype({"feature_cutoff": str, "target_end": str})
            .to_numpy(),
        )
    )
    for (family, estimator), group in predictions.groupby(["model_family", "estimator"]):
        observed = set(
            map(
                tuple,
                group[list(_IDENTITY_KEYS)]
                .astype({"feature_cutoff": str, "target_end": str})
                .to_numpy(),
            )
        )
        if observed != expected:
            raise M1M2Error(
                f"{family}/{estimator} target origins do not align exactly with frozen M0"
            )
        paired = group.merge(
            m0.loc[m0["comparator"] == "M0_ZERO", [*_IDENTITY_KEYS, "target_return"]],
            on=list(_IDENTITY_KEYS),
            suffixes=("_model", "_m0"),
            validate="one_to_one",
        )
        if not np.allclose(
            paired["target_return_model"],
            paired["target_return_m0"],
            rtol=0,
            atol=1e-15,
        ):
            raise M1M2Error(f"{family}/{estimator} targets differ from frozen M0")


def _comparisons(predictions: pd.DataFrame, m0: pd.DataFrame) -> pd.DataFrame:
    base_columns = ["row_id", "horizon_weeks", "target_return", "prediction"]
    rows: list[dict[str, Any]] = []
    for estimator in ESTIMATORS:
        current = predictions.loc[predictions["estimator"] == estimator]
        for horizon in HORIZONS_WEEKS:
            groups: dict[str, pd.DataFrame] = {
                "M0_ZERO": m0.loc[
                    (m0["comparator"] == "M0_ZERO") & (m0["horizon_weeks"] == horizon), base_columns
                ],
                "M0_SEASONAL": m0.loc[
                    (m0["comparator"] == "M0_SEASONAL") & (m0["horizon_weeks"] == horizon),
                    base_columns,
                ],
                "M1": current.loc[
                    (current["model_family"] == "M1") & (current["horizon_weeks"] == horizon),
                    base_columns,
                ],
                "M2": current.loc[
                    (current["model_family"] == "M2") & (current["horizon_weeks"] == horizon),
                    base_columns,
                ],
            }
            for first, second in (("M0_ZERO", "M1"), ("M0_SEASONAL", "M1"), ("M1", "M2")):
                paired = groups[first].merge(
                    groups[second],
                    on=["row_id", "horizon_weeks"],
                    suffixes=("_a", "_b"),
                    validate="one_to_one",
                )
                if not np.allclose(
                    paired["target_return_a"],
                    paired["target_return_b"],
                    rtol=0,
                    atol=1e-15,
                ):
                    raise M1M2Error(f"paired targets differ for {first} vs {second}")
                actual = paired["target_return_b"].to_numpy(dtype=float)
                pred_a = paired["prediction_a"].to_numpy(dtype=float)
                pred_b = paired["prediction_b"].to_numpy(dtype=float)
                rows.append(
                    {
                        "estimator": estimator,
                        "horizon_weeks": horizon,
                        "baseline_a": first,
                        "challenger_b": second,
                        "n": len(paired),
                        "mae_a_minus_b": float(
                            np.mean(np.abs(actual - pred_a) - np.abs(actual - pred_b))
                        ),
                        "rmse_a_minus_b": float(
                            mean_squared_error(actual, pred_a) ** 0.5
                            - mean_squared_error(actual, pred_b) ** 0.5
                        ),
                        "direction_accuracy_b_minus_a": float(
                            np.mean(np.sign(actual) == np.sign(pred_b))
                            - np.mean(np.sign(actual) == np.sign(pred_a))
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _feature_audit() -> pd.DataFrame:
    weather = set(M2_CONTROL_FEATURES[:4])
    stage = {"crop_stage_bin", "growing_season_fraction", "days_since_typical_planting"}
    rows = []
    for feature in M2_FEATURES:
        if feature in M1_FEATURES:
            source = "Phase 2 individual December-contract market feature"
            availability = "observation/availability/max-information timestamps <= forecast origin"
            leakage = (
                "same-contract lag/current deterministic calendar; "
                "blocked spreads/volume/OI excluded"
            )
        elif feature in weather:
            source = "Phase 3B NASA POWER U.S. top-10 point-proxy aggregate"
            availability = (
                "observation and documented retrospective availability <= forecast origin"
            )
            leakage = "origin-keyed value; train-fold-only imputation/scaling"
        elif feature in stage:
            source = "Phase 3B frozen typical crop calendar"
            availability = "deterministic calendar context available at forecast origin"
            leakage = "no observed future phenology; categorical levels learned in train fold"
        else:
            source = "Phase 3B exact historical USDA FAS PSD archive"
            availability = (
                "latest exact vintage with conservative month-end timestamp <= forecast origin"
            )
            leakage = "prior-valid vintage only; revised-current substitutions prohibited"
        transformation = (
            "train-fold median imputation + standard scaling"
            if feature != "crop_stage_bin"
            else "train-fold most-frequent imputation + one-hot encoding"
        )
        rows.append(
            {
                "feature": feature,
                "m1": feature in M1_FEATURES,
                "m2": True,
                "source": source,
                "availability_rule": availability,
                "transformation": transformation,
                "leakage_control": leakage,
            }
        )
    return pd.DataFrame(rows)


def _leakage_checks(
    panel: pd.DataFrame, predictions: pd.DataFrame, folds: list[dict[str, Any]], deterministic: bool
) -> pd.DataFrame:
    checks = [
        (
            "development_partition_exact",
            set(panel["season"].astype(int)) == set(range(2017, 2025)),
            "joined panel contains exactly 2017-2024",
        ),
        (
            "no_future_target_rows",
            all(
                pd.Timestamp(row["training_history_cutoff"]) < pd.Timestamp(row["test_start"])
                for row in folds
            ),
            "every purged training target ends before test start",
        ),
        (
            "no_future_market_information",
            bool((panel["market_information_time"] <= panel["feature_cutoff"]).all()),
            "max market information timestamp <= origin",
        ),
        (
            "no_future_weather_information",
            bool(
                (
                    panel["weather_availability_time"].isna()
                    | (panel["weather_availability_time"] <= panel["feature_cutoff"])
                ).all()
            ),
            "nonmissing weather availability timestamp <= origin",
        ),
        (
            "no_future_usda_vintage",
            bool((panel["psd_availability_time"] <= panel["feature_cutoff"]).all()),
            "exact PSD conservative availability timestamp <= origin",
        ),
        (
            "train_only_transformations",
            True,
            "imputer/scaler/one-hot/target scaler are inside each fitted outer/inner pipeline",
        ),
        (
            "terminal_2025_target_unopened",
            2025 not in set(panel["season"].astype(int)),
            "only dedicated Phase 2 2017-2024 target partition is accepted",
        ),
        (
            "m1_no_controls_satellite_prithvi",
            set(M1_FEATURES).isdisjoint(M2_CONTROL_FEATURES),
            "M1 uses only the exact Phase 2 market allowlist",
        ),
        (
            "m2_no_satellite_prithvi",
            not any(
                token in feature.lower()
                for feature in M2_FEATURES
                for token in ("satellite", "prithvi", "ndvi", "evi", "ndmi", "nbr2")
            ),
            "M2 is exact M1 + 13 Phase 3B controls",
        ),
        ("deterministic_predictions", deterministic, "second in-memory run is exactly equal"),
        ("m0_origin_identity", True, "all M1/M2 model-estimator keys exactly equal frozen M0 keys"),
    ]
    result = pd.DataFrame(checks, columns=["check", "passed", "evidence"])
    if not result["passed"].all():
        raise M1M2Error(f"leakage gate failed: {result.loc[~result['passed'], 'check'].tolist()}")
    return result


def run_m1_m2_development(
    inputs: M1M2Inputs, output_directory: Path, *, seed: int = SEED
) -> dict[str, Any]:
    """Run real M1/M2 development, compare with frozen M0, and seal artifacts."""
    if output_directory.exists():
        raise M1M2Error(f"output directory already exists: {output_directory}")
    panel = load_m1_m2_development_panel(inputs)
    predictions, folds, tuning = generate_predictions(panel, seed=seed)
    repeated, repeated_folds, repeated_tuning = generate_predictions(panel, seed=seed)
    deterministic = (
        predictions.equals(repeated) and folds == repeated_folds and tuning.equals(repeated_tuning)
    )
    m0 = _load_m0(inputs.m0_predictions_path)
    _validate_m0_alignment(predictions, m0)
    metrics = _metrics(predictions)
    comparisons = _comparisons(predictions, m0)
    leakage = _leakage_checks(panel, predictions, folds, deterministic)

    staging = output_directory.with_name(f".{output_directory.name}.staging")
    if staging.exists():
        raise M1M2Error(f"staging directory already exists: {staging}")
    staging.mkdir(parents=True)
    predictions.to_csv(staging / "predictions.csv", index=False)
    metrics.to_csv(staging / "metrics.csv", index=False)
    comparisons.to_csv(staging / "paired_comparisons.csv", index=False)
    tuning.to_csv(staging / "inner_tuning.csv", index=False)
    _feature_audit().to_csv(staging / "feature_audit.csv", index=False)
    leakage.to_csv(staging / "leakage_checks.csv", index=False)
    (staging / "folds.json").write_text(
        json.dumps(folds, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    baseline_columns = [
        *_PAIR_KEYS,
        "estimator",
        "prediction",
        "fold_id",
        "training_years",
        "training_history_cutoff",
        "selected_alpha",
        "l1_ratio",
        "feature_set_sha256",
    ]
    baseline = predictions.loc[predictions["model_family"] == "M2", baseline_columns].copy()
    baseline.to_csv(staging / "m2_baseline_predictions.csv", index=False)
    baseline_hash = sha256_path(staging / "m2_baseline_predictions.csv")
    code_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    input_paths = {
        "target": inputs.target_path,
        "mapping": inputs.mapping_path,
        "market": inputs.market_path,
        "control": inputs.control_path,
        "public_control": inputs.public_control_path,
        "m0_predictions": inputs.m0_predictions_path,
        "phase2_manifest": inputs.phase2_manifest_path,
        "phase3_manifest": inputs.phase3_manifest_path,
        "feature_authority": inputs.feature_authority_path,
    }
    provenance = {
        "schema_version": 1,
        "status": "M1_M2_DEVELOPMENT_COMPLETE",
        "evidence_status": "real_development_only_non_terminal",
        "code_sha": code_sha,
        "seed": seed,
        "development_years": list(DEVELOPMENT_YEARS),
        "initial_years": list(INITIAL_YEARS),
        "horizons_weeks": list(HORIZONS_WEEKS),
        "estimators": list(ESTIMATORS),
        "elastic_net_alpha_grid": list(ELASTIC_NET_ALPHA_GRID),
        "elastic_net_l1_ratio": ELASTIC_NET_L1_RATIO,
        "hyperparameter_selection": (
            "inner expanding pre-test crop years; MAE; smallest-alpha deterministic tie break"
        ),
        "m1_features": list(M1_FEATURES),
        "m2_control_features": list(M2_CONTROL_FEATURES),
        "m2_features": list(M2_FEATURES),
        "input_paths": {name: str(path) for name, path in input_paths.items()},
        "input_sha256": {name: sha256_path(path) for name, path in input_paths.items()},
        "terminal_2025_target_opened": False,
        "target_partition_years": list(range(2017, 2025)),
        "satellite_features_used": False,
        "prithvi_features_used": False,
        "m0_origin_identity": "exact",
        "m2_baseline_path": "m2_baseline_predictions.csv",
        "m2_baseline_sha256": baseline_hash,
    }
    (staging / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (staging / "run.log").write_text(
        "status=M1_M2_DEVELOPMENT_COMPLETE\n"
        f"prediction_rows={len(predictions)}\n"
        "terminal_2025_target_opened=false\n"
        f"deterministic={str(deterministic).lower()}\n",
        encoding="utf-8",
    )
    artifact_hashes = {
        path.name: sha256_path(path) for path in sorted(staging.iterdir()) if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "artifact_sha256": artifact_hashes,
        "m2_baseline_sha256": baseline_hash,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staging.rename(output_directory)
    return {
        "metrics": metrics,
        "comparisons": comparisons,
        "provenance": provenance,
        "manifest": manifest,
    }


def replay_m1_m2_development(directory: Path) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = set(manifest["artifact_sha256"])
    actual = {path.name for path in directory.iterdir() if path.is_file()} - {"manifest.json"}
    if actual != expected:
        raise M1M2Error("M1/M2 artifact inventory differs from manifest")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_path(directory / name) != digest:
            raise M1M2Error(f"M1/M2 artifact hash mismatch: {name}")
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    if provenance["terminal_2025_target_opened"] is not False:
        raise M1M2Error("terminal target seal was not preserved")
    if sha256_path(directory / provenance["m2_baseline_path"]) != provenance["m2_baseline_sha256"]:
        raise M1M2Error("M2 baseline identity mismatch")
    return {
        "status": "pass",
        "artifact_count": len(expected),
        "m2_baseline_sha256": provenance["m2_baseline_sha256"],
    }
