"Development-only frozen M0 baselines for individual December Corn contracts."

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .futures.phase2 import AUTHORIZED_CLOSE, DECEMBER_CONTRACTS
from .phase5_modeling import historical_seasonal_mean_predictions

HORIZONS_WEEKS = (1, 2, 4)
DEVELOPMENT_YEARS = (2021, 2022, 2023, 2024)
INITIAL_YEARS = (2017, 2018, 2019, 2020)
COMPARATORS = ("M0_ZERO", "M0_SEASONAL")


class M0Error(RuntimeError):
    """Raised when M0 cannot preserve its frozen data and evaluation contract."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_phase2_development_targets(target_path: Path, mapping_path: Path) -> pd.DataFrame:
    """Load only the dedicated 2017-2024 Phase 2 partition and validate authority."""
    frame = pd.read_parquet(target_path)
    mapping = pd.read_csv(mapping_path)
    required = {
        "crop_year",
        "week_id",
        "forecast_origin_timestamp",
        "target_start_timestamp",
        "contract_symbol",
    }
    for horizon in HORIZONS_WEEKS:
        required.update(
            {
                f"return_{horizon}w",
                f"valid_target_{horizon}w",
                f"target_endpoint_{horizon}w_timestamp",
            }
        )
    missing = required.difference(frame.columns)
    if missing:
        raise M0Error(f"Phase 2 development targets missing columns: {sorted(missing)}")
    years = set(pd.to_numeric(frame["crop_year"], errors="raise").astype(int))
    if years != set(range(2017, 2025)) or 2025 in years:
        raise M0Error("development target partition must contain exactly 2017-2024")
    expected_mapping = {year: symbol for year, symbol in DECEMBER_CONTRACTS.items() if year <= 2024}
    observed_mapping = dict(
        zip(
            pd.to_numeric(mapping["crop_year"], errors="raise").astype(int),
            mapping["contract_symbol"].astype(str),
            strict=True,
        )
    )
    if {year: observed_mapping.get(year) for year in expected_mapping} != expected_mapping:
        raise M0Error("mapping is not the frozen individual December contract mapping")
    if frame.duplicated(["crop_year", "week_id"]).any():
        raise M0Error("duplicate crop-year/week forecast origins")
    expected_symbols = frame["crop_year"].map(expected_mapping)
    if not frame["contract_symbol"].astype(str).eq(expected_symbols).all():
        raise M0Error("development row contract does not match its crop-year December contract")
    return _long_targets(frame)


def _long_targets(frame: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for horizon in HORIZONS_WEEKS:
        valid = frame[f"valid_target_{horizon}w"].astype(bool)
        part = frame.loc[
            valid,
            [
                "crop_year",
                "week_id",
                "forecast_origin_timestamp",
                "target_start_timestamp",
                "contract_symbol",
                f"return_{horizon}w",
                f"target_endpoint_{horizon}w_timestamp",
            ],
        ].copy()
        part = part.rename(
            columns={
                "crop_year": "season",
                "forecast_origin_timestamp": "feature_cutoff",
                f"return_{horizon}w": "target_return",
                f"target_endpoint_{horizon}w_timestamp": "target_end",
            }
        )
        part["horizon_weeks"] = horizon
        part["row_id"] = (
            part["season"].astype(str)
            + "|"
            + part["week_id"].astype(str)
            + "|"
            + part["contract_symbol"].astype(str)
            + f"|{horizon}w"
        )
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    for column in ("feature_cutoff", "target_start_timestamp", "target_end"):
        result[column] = pd.to_datetime(result[column], utc=True)
    result["target_return"] = pd.to_numeric(result["target_return"], errors="coerce")
    if (
        result["target_return"].isna().any()
        or not np.isfinite(result["target_return"].to_numpy(dtype=float)).all()
    ):
        raise M0Error("development target returns must be finite")
    if result["row_id"].duplicated().any():
        raise M0Error("M0 target row_id must be unique")
    return result.sort_values(["horizon_weeks", "feature_cutoff"]).reset_index(drop=True)


def run_m0_development(
    target_path: Path,
    mapping_path: Path,
    output_directory: Path,
    *,
    phase2_manifest_path: Path,
) -> dict[str, Any]:
    """Run deterministic expanding 2021-2024 M0 development evaluation."""
    if output_directory.exists():
        raise M0Error(f"output directory already exists: {output_directory}")
    frame = load_phase2_development_targets(target_path, mapping_path)
    prediction_parts: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    for horizon in HORIZONS_WEEKS:
        horizon_frame = frame.loc[frame["horizon_weeks"] == horizon]
        for test_year in DEVELOPMENT_YEARS:
            test = horizon_frame.loc[horizon_frame["season"] == test_year].copy()
            if test.empty:
                raise M0Error(f"missing development targets for {test_year} horizon {horizon}")
            test_start = test["feature_cutoff"].min()
            train = horizon_frame.loc[
                (horizon_frame["season"] < test_year) & (horizon_frame["target_end"] < test_start)
            ].copy()
            train_years = tuple(int(value) for value in sorted(pd.unique(train["season"])))
            if not set(INITIAL_YEARS).issubset(set(train_years)):
                raise M0Error(f"insufficient initial history for {test_year} horizon {horizon}")
            seasonal = historical_seasonal_mean_predictions(train, test)
            history_counts = _history_counts(train, test)
            history_cutoff = train["target_end"].max()
            fold_records.append(
                {
                    "horizon_weeks": horizon,
                    "test_year": test_year,
                    "test_rows": len(test),
                    "train_years": list(train_years),
                    "train_rows_after_overlap_purge": len(train),
                    "training_history_cutoff": history_cutoff.isoformat(),
                    "test_start": test_start.isoformat(),
                }
            )
            for comparator, prediction in (
                ("M0_ZERO", np.zeros(len(test), dtype=float)),
                ("M0_SEASONAL", seasonal),
            ):
                rows = test[
                    [
                        "row_id",
                        "season",
                        "week_id",
                        "contract_symbol",
                        "feature_cutoff",
                        "target_end",
                        "horizon_weeks",
                        "target_return",
                    ]
                ].copy()
                rows["comparator"] = comparator
                rows["prediction"] = prediction
                rows["training_years"] = ",".join(map(str, train_years))
                rows["training_history_cutoff"] = history_cutoff
                rows["eligible_prior_seasons"] = history_counts
                rows["zero_fallback"] = history_counts < 3 if comparator == "M0_SEASONAL" else False
                prediction_parts.append(rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    if set(predictions["season"]) != set(DEVELOPMENT_YEARS):
        raise M0Error("development predictions must contain exactly 2021-2024")
    if 2025 in set(predictions["season"]):
        raise M0Error("terminal 2025 leaked into M0 predictions")
    metrics = _metrics(predictions)
    staging = output_directory.with_name(f".{output_directory.name}.staging")
    if staging.exists():
        raise M0Error(f"staging directory already exists: {staging}")
    staging.mkdir(parents=True)
    predictions.to_csv(staging / "predictions.csv", index=False)
    metrics.to_csv(staging / "metrics.csv", index=False)
    (staging / "folds.json").write_text(
        json.dumps(fold_records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    code_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    provenance = {
        "schema_version": 1,
        "status": "development_complete",
        "evidence_status": "real_development_only_non_terminal",
        "code_sha": code_sha,
        "authorized_close": AUTHORIZED_CLOSE,
        "contracts": [DECEMBER_CONTRACTS[year] for year in range(2017, 2025)],
        "comparators": list(COMPARATORS),
        "horizons_weeks": list(HORIZONS_WEEKS),
        "initial_years": list(INITIAL_YEARS),
        "development_years": list(DEVELOPMENT_YEARS),
        "terminal_year_2025_opened": False,
        "target_path": str(target_path),
        "target_sha256": sha256_path(target_path),
        "mapping_path": str(mapping_path),
        "mapping_sha256": sha256_path(mapping_path),
        "phase2_manifest_path": str(phase2_manifest_path),
        "phase2_manifest_sha256": sha256_path(phase2_manifest_path),
        "split": "expanding crop-year folds with target-end overlap purge",
        "m0_seasonal": "same ISO week; strictly prior crop years; >=3 years; else zero",
        "prohibited_features": ["USDA", "satellite", "Prithvi"],
    }
    (staging / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (staging / "run.log").write_text(
        f"status=development_complete\nprediction_rows={len(predictions)}\n"
        f"terminal_2025_opened=false\n",
        encoding="utf-8",
    )
    manifest = _write_manifest(staging)
    staging.rename(output_directory)
    return {"metrics": metrics, "provenance": provenance, "manifest": manifest}


def _history_counts(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    train_week = train["feature_cutoff"].dt.isocalendar().week.astype(int)
    test_week = test["feature_cutoff"].dt.isocalendar().week.astype(int)
    counts = []
    for year, week in zip(test["season"].astype(int), test_week, strict=True):
        counts.append(
            train.loc[(train["season"] < year) & (train_week == week), "season"].nunique()
        )
    return np.asarray(counts, dtype=int)


def _metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (comparator, horizon), group in predictions.groupby(
        ["comparator", "horizon_weeks"], sort=True
    ):
        actual = group["target_return"].to_numpy(dtype=float)
        predicted = group["prediction"].to_numpy(dtype=float)
        denominator = float(np.sum(actual**2))
        rows.append(
            {
                "comparator": comparator,
                "horizon_weeks": int(str(horizon)),
                "prediction_count": len(group),
                "development_years": ",".join(map(str, sorted(group["season"].unique()))),
                "mae": float(mean_absolute_error(actual, predicted)),
                "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
                "oos_r2_vs_zero": (
                    float(1 - np.sum((actual - predicted) ** 2) / denominator)
                    if denominator
                    else math.nan
                ),
                "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
                "prediction_mean": float(np.mean(predicted)),
                "prediction_std": float(np.std(predicted, ddof=1)),
                "actual_mean": float(np.mean(actual)),
                "actual_std": float(np.std(actual, ddof=1)),
                "missing_predictions": int(np.isnan(predicted).sum()),
                "zero_fallback_predictions": int(group["zero_fallback"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _write_manifest(directory: Path) -> dict[str, Any]:
    files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        "schema_version": 1,
        "artifact_sha256": {path.name: sha256_path(path) for path in files},
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def replay_m0_development(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = set(manifest["artifact_sha256"])
    actual = {path.name for path in directory.iterdir() if path.is_file()} - {"manifest.json"}
    if expected != actual:
        raise M0Error("M0 artifact set differs from manifest")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_path(directory / name) != digest:
            raise M0Error(f"M0 artifact hash mismatch: {name}")
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    if provenance["terminal_year_2025_opened"] is not False:
        raise M0Error("M0 provenance does not preserve the terminal seal")
    return {"status": "pass", "artifact_count": len(expected)}
