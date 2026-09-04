"""Fail-closed executable contracts and synthetic validation for confirmatory AICrops."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm  # type: ignore[import-untyped]
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ConfirmatoryError(ValueError):
    """Raised when an input violates the frozen confirmatory contract."""


LAGS = (0, 1, 2, 4)
INDICES = ("ndvi", "evi", "ndmi", "nbr2")
FINAL_YEAR = 2025
DEVELOPMENT_YEARS = (2021, 2022, 2023, 2024)
INITIAL_TRAIN_YEARS = (2017, 2018, 2019, 2020)
SATELLITE_TOKENS = ("satellite", "ndvi", "evi", "ndmi", "nbr2", "ndwi", "red_edge", "prithvi")


@dataclass(frozen=True)
class ConfirmatoryContract:
    protocol_bundle_sha256: str
    target_artifact: Path
    market_controls_artifact: Path
    usda_controls_artifact: Path
    satellite_artifact: Path
    crop_mask_authority: Path
    geography_manifest: Path
    aggregation_contract: Path


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def require_confirmatory_authorities(contract: ConfirmatoryContract) -> dict[str, str]:
    paths = {
        "target_artifact": contract.target_artifact,
        "market_controls": contract.market_controls_artifact,
        "usda_controls": contract.usda_controls_artifact,
        "satellite_artifact": contract.satellite_artifact,
        "crop_mask_authority": contract.crop_mask_authority,
        "geography_manifest": contract.geography_manifest,
        "global_aggregation_contract": contract.aggregation_contract,
    }
    result = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ConfirmatoryError(f"missing required confirmatory authority: {name}: {path}")
        if "yahoo" in path.as_posix().lower() or "zc=f" in path.as_posix().lower():
            raise ConfirmatoryError("Yahoo ZC=F is prohibited from the confirmatory path")
        result[name] = file_sha256(path)
    return result


def validate_target_identity(frame: pd.DataFrame) -> None:
    required = {
        "contract_identity",
        "feature_cutoff",
        "target_start",
        "target_end",
        "target_return",
    }
    if required.difference(frame.columns):
        raise ConfirmatoryError("confirmatory target lacks required columns")
    allowed = {f"ZCZ{x}" for x in range(17, 26)}
    if frame.empty or not set(frame.contract_identity.astype(str)).issubset(allowed):
        raise ConfirmatoryError(
            "target must preserve individual December ZCZ17 through ZCZ25 identity"
        )


def partition_rows(frame: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(frame["feature_cutoff"], utc=True, errors="coerce")
    if (
        dates.isna().any()
        or not dates.dt.year.isin([*INITIAL_TRAIN_YEARS, *DEVELOPMENT_YEARS, FINAL_YEAR]).all()
    ):
        raise ConfirmatoryError("origins must belong exactly to research years 2017-2025")
    result = frame.copy()
    result["evaluation_partition"] = np.where(dates.dt.year.eq(FINAL_YEAR), "final", "development")
    return result


def purge_target_overlap(train: pd.DataFrame, first_test_origin: str) -> pd.DataFrame:
    ends = pd.to_datetime(train["target_end"], utc=True, errors="coerce")
    first = pd.to_datetime(first_test_origin, utc=True, errors="coerce")
    if ends.isna().any() or pd.isna(first):
        raise ConfirmatoryError("target-overlap purge requires valid timestamps")
    return train.loc[ends < first].copy()


def feature_sets(
    market: Iterable[str], controls: Iterable[str], columns: Iterable[str]
) -> dict[str, list[str]]:
    m1, control, available = list(market), list(controls), set(columns)
    if not set(m1 + control).issubset(available):
        raise ConfirmatoryError("M1/M2 contract features are missing")
    satellite = [x for x in available if any(t in x.lower() for t in SATELLITE_TOKENS)]
    if any("ndwi" in x.lower() or "red_edge" in x.lower() for x in satellite):
        raise ConfirmatoryError("NDWI/red-edge substitution is prohibited in confirmatory M3")
    exact: list[str] = []
    for index in INDICES:
        for lag in LAGS:
            match = [x for x in satellite if index in x.lower() and f"lag{lag}" in x.lower()]
            if not match:
                raise ConfirmatoryError(f"M3 requires {index} at lag {lag}")
            exact.extend(match)
    return {"M0": [], "M1": m1, "M2": [*m1, *control], "M3": [*m1, *control, *sorted(set(exact))]}


def causal_anomaly(
    training: pd.DataFrame, scoring: pd.DataFrame, value: str, season: str
) -> pd.Series:
    """Fold-local expected-condition anomaly from supplied outer-training history only."""
    if {value, season}.difference(training.columns) or {value, season}.difference(scoring.columns):
        raise ConfirmatoryError("causal anomaly requires value and season columns")
    return scoring[value] - scoring[season].map(training.groupby(season)[value].mean())


def global_aggregate(
    rows: pd.DataFrame, values: Iterable[str], *, coverage_gate: float
) -> pd.Series:
    values = list(values)
    required = {"country_id", "frozen_weight", "eligible", "exclusion_reason", *values}
    if required.difference(rows.columns):
        raise ConfirmatoryError("aggregation rows lack required fields")
    weights = pd.to_numeric(rows.frozen_weight, errors="coerce")
    eligible = rows.eligible.astype(bool) & rows[values].notna().all(axis=1)
    coverage = float(weights[eligible].sum() / weights.sum())
    if not np.isfinite(coverage) or coverage < coverage_gate:
        raise ConfirmatoryError("global aggregate is INELIGIBLE: frozen coverage gate not met")
    return rows.loc[eligible, values].mul(weights[eligible] / weights[eligible].sum(), axis=0).sum()


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    if len(p) != 4 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ConfirmatoryError("Holm family must contain four finite p-values")
    order, result, running = np.argsort(p), np.empty(4), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (4 - rank) * p[index]))
        result[index] = running
    return result


def diebold_mariano_absolute(
    y: Iterable[float], m2: Iterable[float], m3: Iterable[float], horizon_weeks: int
) -> dict[str, float]:
    actual, control, augmented = (np.asarray(list(x), dtype=float) for x in (y, m2, m3))
    if len(actual) < 3 or not (len(actual) == len(control) == len(augmented)):
        raise ConfirmatoryError("DM requires equal finite paired predictions")
    d = np.abs(actual - control) - np.abs(actual - augmented)
    lag = min(len(d) - 1, max(0, horizon_weeks - 1))
    centered = d - d.mean()
    long_run = float(np.mean(centered**2))
    for k in range(1, lag + 1):
        long_run += 2 * (1 - k / (lag + 1)) * float(np.mean(centered[k:] * centered[:-k]))
    if long_run <= 0:
        raise ConfirmatoryError("DM long-run variance is nonpositive")
    statistic = float(d.mean() / np.sqrt(long_run / len(d)))
    statistic *= float(
        np.sqrt(
            (len(d) + 1 - 2 * horizon_weeks + horizon_weeks * (horizon_weeks - 1) / len(d)) / len(d)
        )
    )
    return {
        "dm_statistic": statistic,
        "raw_p_value": float(2 * norm.sf(abs(statistic))),
        "hac_max_lag": float(lag),
    }


def paired_delta_mae_interval(
    y: Iterable[float],
    m2: Iterable[float],
    m3: Iterable[float],
    seasons: Iterable[int],
    *,
    block_size: int = 4,
    repetitions: int = 200,
    seed: int = 1729,
) -> dict[str, float | int]:
    """Paired non-circular within-season moving-block 95% Delta-MAE interval."""
    actual, control, augmented, labels = (np.asarray(list(x)) for x in (y, m2, m3, seasons))
    if len(actual) < 3 or not (len(actual) == len(control) == len(augmented) == len(labels)):
        raise ConfirmatoryError("Delta-MAE interval requires aligned paired rows")
    starts = np.array(
        [
            i
            for i in range(len(actual) - block_size + 1)
            if np.all(labels[i : i + block_size] == labels[i])
        ]
    )
    if not len(starts):
        raise ConfirmatoryError("Delta-MAE interval has no within-season block")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repetitions):
        ix = np.concatenate(
            [
                np.arange(i, i + block_size)
                for i in rng.choice(starts, int(np.ceil(len(actual) / block_size)), replace=True)
            ]
        )[: len(actual)]
        samples.append(
            float(np.mean(abs(actual[ix] - control[ix])) - np.mean(abs(actual[ix] - augmented[ix])))
        )
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "delta_mae": float(np.mean(abs(actual - control)) - np.mean(abs(actual - augmented))),
        "confidence_low": float(low),
        "confidence_high": float(high),
        "block_size": block_size,
        "repetitions": repetitions,
        "seed": seed,
    }


def run_confirmatory_toy(output: Path) -> dict[str, object]:
    """Synthetic-only end-to-end contract test; never consumes real predictive outcomes."""
    if output.exists():
        raise ConfirmatoryError("refusing to overwrite immutable synthetic run")
    (output / "tables").mkdir(parents=True)
    (output / "manifests").mkdir()
    rng = np.random.default_rng(44)
    dates = pd.date_range("2017-04-07", "2025-09-26", freq="7D", tz="UTC")
    frame = pd.DataFrame(
        {
            "feature_cutoff": dates,
            "contract_identity": [f"ZCZ{str(x)[-2:]}" for x in dates.year],
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=7),
            "market": rng.normal(size=len(dates)),
            "usda": rng.normal(size=len(dates)),
        }
    )
    for index in INDICES:
        for lag in LAGS:
            frame[f"satellite_{index}_lag{lag}_raw"] = rng.normal(size=len(frame))
    frame["target_return"] = (
        0.1 * frame.market
        + 0.15 * frame.usda
        + 0.08 * frame.satellite_ndvi_lag0_raw
        + rng.normal(scale=0.2, size=len(frame))
    )
    validate_target_identity(frame)
    frame = partition_rows(frame)
    sets = feature_sets(["market"], ["usda"], frame.columns)
    all_predictions = []
    for partition in ("development", "final"):
        years: tuple[int, ...]
        if partition == "development":
            test = frame[frame.feature_cutoff.dt.year.isin(DEVELOPMENT_YEARS)]
            years = INITIAL_TRAIN_YEARS
        else:
            test = frame[frame.evaluation_partition.eq(partition)]
            years = (*INITIAL_TRAIN_YEARS, *DEVELOPMENT_YEARS)
        train = purge_target_overlap(
            frame[frame.feature_cutoff.dt.year.isin(years)], str(test.feature_cutoff.min())
        )
        for name in ("M0", "M1", "M2", "M3"):
            prediction = (
                np.zeros(len(test))
                if name == "M0"
                else make_pipeline(
                    StandardScaler(),
                    ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=7, max_iter=5000),
                )
                .fit(train[sets[name]], train.target_return)
                .predict(test[sets[name]])
            )
            all_predictions.append(
                pd.DataFrame(
                    {
                        "feature_cutoff": test.feature_cutoff,
                        "target_return": test.target_return,
                        "prediction": prediction,
                        "model": name,
                        "evaluation_partition": partition,
                        "contract_identity": test.contract_identity,
                        "target_start": test.target_start,
                        "target_end": test.target_end,
                    }
                )
            )
    predictions = pd.concat(all_predictions)
    predictions.to_csv(output / "tables/predictions.csv", index=False)
    metric = []
    for (part, grouped_model), g in predictions.groupby(
        ["evaluation_partition", "model"]
    ):
        metric.append(
            {
                "evaluation_partition": str(part),
                "model": str(grouped_model),
                "mae": mean_absolute_error(g.target_return, g.prediction),
                "rmse": mean_squared_error(g.target_return, g.prediction) ** 0.5,
                "oos_r2_m2_relative": 1
                - np.sum((g.target_return - g.prediction) ** 2) / np.sum(g.target_return**2),
                "directional_accuracy": np.mean(np.sign(g.target_return) == np.sign(g.prediction)),
            }
        )
    pd.DataFrame(metric).to_csv(output / "tables/primary_mae.csv", index=False)
    paired = (
        predictions[predictions.evaluation_partition.eq("development")]
        .pivot(index=["feature_cutoff", "target_return"], columns="model", values="prediction")
        .reset_index()
    )
    rows = []
    for lag in LAGS:
        dm = diebold_mariano_absolute(paired.target_return, paired.M2, paired.M3, 1)
        interval = paired_delta_mae_interval(
            paired.target_return,
            paired.M2,
            paired.M3,
            pd.to_datetime(paired.feature_cutoff, utc=True).dt.year,
        )
        rows.append(
            {
                "lag_weeks": lag,
                **dm,
                **interval,
                "relative_mae_improvement": interval["delta_mae"]
                / np.mean(abs(paired.target_return - paired.M2)),
            }
        )
    table = pd.DataFrame(rows)
    table["holm_adjusted_p_value"] = holm_adjust(table.raw_p_value)
    table.to_csv(output / "tables/dm_holm.csv", index=False)
    table.to_csv(output / "tables/delta_mae_interval.csv", index=False)
    HistGradientBoostingRegressor(max_iter=10, random_state=7).fit(
        frame[frame.evaluation_partition.eq("development")][sets["M2"]],
        frame[frame.evaluation_partition.eq("development")].target_return,
    )
    provenance: dict[str, object] = {
        "scientific_status": "SYNTHETIC_TEST_ONLY",
        "models": ["M0", "M1", "M2", "M3"],
        "optional_models": ["M4", "M5"],
        "final_partitions": ["development", "final"],
        "holm_lags": list(LAGS),
        "input_sha256": {"synthetic_generator": "seed-44"},
    }
    (output / "manifests/provenance.json").write_text(
        json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    files = [p for p in output.rglob("*") if p.is_file()]
    inventory = {
        "artifacts": [
            {
                "path": p.relative_to(output).as_posix(),
                "sha256": file_sha256(p),
                "bytes": p.stat().st_size,
            }
            for p in files
        ]
    }
    (output / "manifests/artifact_inventory.json").write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return provenance
