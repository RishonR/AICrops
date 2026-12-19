"""Candidate development-only inference; never a replacement for frozen authority.

This module consumes real paired predictions, never creates predictions, and cannot
label its output confirmatory. Production activation needs an append-only methods
record binding its code/settings after review of the calendar and resampling policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd

from .research_design import StudyDesign, design_provenance

YEARS = (2021, 2022, 2023, 2024)
LAGS = ("1d", "1w", "2w", "4w")
HORIZONS = (1, 2, 4)
ESTIMATORS = ("elastic_net", "hist_gradient_boosting")
STATUS = "ENGINEERING_CANDIDATE_NOT_CONFIRMATORY"
IDENTITY = [
    "row_id",
    "crop_year",
    "contract_id",
    "forecast_origin",
    "target_start",
    "target_end",
    "horizon_weeks",
    "satellite_lag",
    "estimator",
    "candidate_model",
    "baseline_model",
]
VALUES = ["actual_target", "baseline_prediction", "candidate_prediction"]
STUDY_COLUMNS = ["study_id", "research_mode", "design_authority_sha256", "lag_semantics"]


class InferenceError(ValueError):
    """The paired forecast or method contract is not satisfied."""


@dataclass(frozen=True)
class Settings:
    block_size: int = 4
    repetitions: int = 10_000
    seed: int = 1729

    def validate(self) -> None:
        if self.block_size != 4:
            raise InferenceError("candidate specifies four-week blocks; change needs review")
        if self.repetitions < 10_000 or self.seed < 0:
            raise InferenceError("require >=10000 repetitions and a nonnegative fixed seed")


def _normalize(frame: pd.DataFrame, *, predictions: bool) -> pd.DataFrame:
    required = IDENTITY + (VALUES if predictions else [])
    if frame.empty or set(required).difference(frame.columns):
        raise InferenceError("nonempty paired/expected table with complete schema required")
    out = frame[required].copy()
    if out.isna().any().any():
        raise InferenceError("missing prediction or identity value")
    for column in ("forecast_origin", "target_start", "target_end"):
        out[column] = pd.to_datetime(out[column], utc=True, errors="raise")
    for column in ("crop_year", "horizon_weeks"):
        numeric = pd.to_numeric(out[column], errors="raise")
        if not np.isfinite(numeric).all() or not numeric.eq(numeric.round()).all():
            raise InferenceError("year and horizon must be finite integers")
        out[column] = numeric.astype(int)
    if out[IDENTITY].duplicated().any():
        raise InferenceError("duplicate paired identity")
    if (
        not out.crop_year.isin(YEARS).all()
        or not out.forecast_origin.dt.year.eq(out.crop_year).all()
    ):
        raise InferenceError("only development 2021-2024 origins permitted; 2025 remains sealed")
    if not out.contract_id.eq("ZCZ" + out.crop_year.astype(str).str[-2:]).all():
        raise InferenceError("individual December contract/year mismatch")
    if not out.baseline_model.eq("M2").all() or not out.candidate_model.eq("M3_GLOBAL").all():
        raise InferenceError("primary candidate requires matched M2/M3_GLOBAL")
    if (
        not out.target_start.ge(out.forecast_origin).all()
        or not out.target_end.gt(out.target_start).all()
    ):
        raise InferenceError("invalid target interval")
    for column, expected in (
        ("horizon_weeks", HORIZONS),
        ("satellite_lag", LAGS),
        ("estimator", ESTIMATORS),
    ):
        if set(out[column]) != set(expected):
            raise InferenceError(f"incomplete/unapproved {column} family")
    # ISO calendar-week bins accommodate exchange holidays without compressing
    # missing weeks into artificial adjacency. No more than one origin per week.
    origin = out.forecast_origin.dt.tz_localize(None).dt.normalize()
    out["week_start"] = origin - pd.to_timedelta(origin.dt.weekday, unit="D")
    keys = ["estimator", "horizon_weeks", "satellite_lag"]
    if out.duplicated([*keys, "week_start"]).any():
        raise InferenceError("multiple origins in one calendar week")
    for _, group in out.groupby(keys):
        if set(group.crop_year) != set(YEARS):
            raise InferenceError("every contrast must cover all four development seasons")
    expected_groups = len(ESTIMATORS) * len(HORIZONS) * len(LAGS)
    if out.groupby(keys).ngroups != expected_groups:
        raise InferenceError("missing estimator/horizon/lag contrast")
    if predictions:
        for column in VALUES:
            out[column] = pd.to_numeric(out[column], errors="raise")
        if not np.isfinite(out[VALUES].to_numpy(float)).all():
            raise InferenceError("nonfinite paired predictions")
    return out


def validate_study_identity(frame: pd.DataFrame, design: StudyDesign | None = None) -> None:
    """Validate study labels using identity columns before any outcome is loaded."""
    provenance = design_provenance(design)
    declared = set(STUDY_COLUMNS).intersection(frame)
    if design is not None or declared:
        if declared != set(STUDY_COLUMNS):
            raise InferenceError(
                "complete study identity required in pairs and expected population"
            )
        for column in STUDY_COLUMNS:
            matches = (
                frame[column].isna()
                if provenance[column] is None
                else frame[column].eq(provenance[column])
            )
            if not matches.all():
                raise InferenceError("mixed or incorrect study identity in paired inference")


def validate_pairs(
    pairs: pd.DataFrame,
    expected: pd.DataFrame,
    design: StudyDesign | None = None,
) -> pd.DataFrame:
    """Reconcile exact target-blind membership, complete families and matched targets."""
    for frame in (pairs, expected):
        validate_study_identity(frame, design)
    out, population = _normalize(pairs, predictions=True), _normalize(expected, predictions=False)
    membership = out[IDENTITY].merge(population[IDENTITY], on=IDENTITY, how="outer", indicator=True)
    if not membership._merge.eq("both").all():
        raise InferenceError("predictions do not match frozen expected OOS membership")
    base_key = [
        "row_id",
        "crop_year",
        "contract_id",
        "forecast_origin",
        "target_start",
        "target_end",
        "horizon_weeks",
        "estimator",
    ]
    count = out.groupby(base_key).satellite_lag.nunique()
    if not count.eq(4).all():
        raise InferenceError("four lags must use identical matched origins")
    if out.groupby(base_key)[["actual_target", "baseline_prediction"]].nunique().gt(1).any().any():
        raise InferenceError("targets/M2 predictions differ across satellite lags")
    if (
        out.groupby(["row_id", "horizon_weeks"])[
            [
                "actual_target",
                "crop_year",
                "contract_id",
                "forecast_origin",
                "target_start",
                "target_end",
            ]
        ]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise InferenceError("target identity/value differs across estimators or lags")
    return out.sort_values(["estimator", "horizon_weeks", "satellite_lag", "week_start"])


def calendar_hac(d: np.ndarray, weeks: pd.Series, seasons: np.ndarray, horizon: int) -> dict:
    """Bartlett HAC on exact within-season calendar lags, normalized by total n.

    Returns frozen-style HLN-scaled normal reference inference as a candidate.
    Small-season validity is not established by a computational unit test.
    """
    if horizon not in HORIZONS or len(d) < max(3, horizon + 1):
        raise InferenceError("unsupported horizon or too few paired errors")
    d = np.asarray(d, dtype=float)
    seasons = np.asarray(seasons)
    weeks = pd.DatetimeIndex(weeks)
    if (
        d.ndim != 1
        or len(d) != len(weeks)
        or len(d) != len(seasons)
        or not np.isfinite(d).all()
        or weeks.hasnans
        or weeks.has_duplicates
        or not weeks.is_monotonic_increasing
    ):
        raise InferenceError("HAC requires finite sorted unique aligned calendar rows")
    n, lag = len(d), horizon - 1
    centered = d - d.mean()
    long_run = float(centered @ centered / n)
    lookup = {
        (int(season), week): i for i, (season, week) in enumerate(zip(seasons, weeks, strict=True))
    }
    counts = {}
    for k in range(1, lag + 1):
        products = []
        for i, (season, week) in enumerate(zip(seasons, weeks, strict=True)):
            j = lookup.get((int(season), week - pd.Timedelta(weeks=k)))
            if j is not None:
                products.append(centered[i] * centered[j])
        counts[str(k)] = len(products)
        long_run += 2 * (1 - k / (lag + 1)) * float(sum(products)) / n
    if not np.isfinite(long_run) or long_run <= 0:
        raise InferenceError("nonpositive/undefined HAC long-run variance")
    hln = sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = float(d.mean() / sqrt(long_run / n) * hln)
    return {
        "dm_statistic": statistic,
        "raw_p_value": erfc(abs(statistic) / sqrt(2)),
        "hac_long_run_variance": long_run,
        "hac_max_lag_weeks": lag,
        "hac_pair_counts": counts,
        "hln_factor": hln,
    }


def calendar_blocks(weeks: pd.Series, seasons: np.ndarray, size: int) -> np.ndarray:
    """Enumerate non-circular blocks; reject missing-week and season bridges."""
    dates, labels = pd.DatetimeIndex(weeks), np.asarray(seasons)
    if size < 1 or len(dates) != len(labels) or dates.hasnans or dates.has_duplicates:
        raise InferenceError("invalid block calendar")
    starts = []
    supported = set()
    for start in range(len(dates) - size + 1):
        end = start + size
        if np.all(labels[start:end] == labels[start]) and np.all(
            (dates[start + 1 : end] - dates[start : end - 1]) == pd.Timedelta(weeks=1)
        ):
            starts.append(start)
            supported.add(labels[start])
    if not starts or supported != set(labels):
        raise InferenceError("every season needs a complete consecutive four-week block")
    return np.array(starts)[:, None] + np.arange(size)[None, :]


def block_interval(d: np.ndarray, blocks: np.ndarray, settings: Settings) -> dict:
    """Pooled within-season moving-block percentile interval; preserve paired errors."""
    settings.validate()
    d, blocks = np.asarray(d, dtype=float), np.asarray(blocks)
    if (
        d.ndim != 1
        or not len(d)
        or not np.isfinite(d).all()
        or blocks.ndim != 2
        or blocks.shape[1] != settings.block_size
        or not len(blocks)
        or not np.issubdtype(blocks.dtype, np.integer)
        or blocks.min() < 0
        or blocks.max() >= len(d)
    ):
        raise InferenceError("invalid paired errors or block indices")
    rng = np.random.default_rng(settings.seed)
    n = len(d)
    means = np.empty(settings.repetitions)
    draws = int(np.ceil(n / settings.block_size))
    for start in range(0, settings.repetitions, 500):
        stop = min(start + 500, settings.repetitions)
        selection = rng.integers(len(blocks), size=(stop - start, draws))
        indices = blocks[selection].reshape(stop - start, -1)[:, :n]
        means[start:stop] = d[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "confidence_low": float(low),
        "confidence_high": float(high),
        "candidate_blocks": len(blocks),
        **asdict(settings),
    }


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise InferenceError("Holm requires all four finite approved-lag p-values")
    order = np.argsort(p)
    result = np.empty(4)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(4, 0, -1)))
    return result


def analyze(
    pairs: pd.DataFrame,
    expected: pd.DataFrame,
    settings: Settings,
    design: StudyDesign | None = None,
) -> pd.DataFrame:
    """All planned contrasts; failed inference stays unavailable with no Holm claim."""
    settings.validate()
    paired = validate_pairs(pairs, expected, design)
    rows = []
    for (estimator, horizon, lag), group in paired.groupby(
        ["estimator", "horizon_weeks", "satellite_lag"], sort=True
    ):
        y, base, candidate = (group[column].to_numpy(float) for column in VALUES)
        base_loss, candidate_loss = abs(y - base), abs(y - candidate)
        d = base_loss - candidate_loss
        denominator = float(base_loss.mean())
        squared_base = float(np.square(y - base).sum())
        row = {
            **design_provenance(design),
            "estimator": estimator,
            "horizon_weeks": int(horizon),
            "satellite_lag": lag,
            "classification": STATUS,
            "n": len(group),
            "crop_seasons": group.crop_year.nunique(),
            "baseline_mae": denominator,
            "candidate_mae": float(candidate_loss.mean()),
            "delta_mae_improvement": float(d.mean()),
            "relative_mae_improvement": float(d.mean() / denominator) if denominator else None,
            "candidate_rmse": float(np.sqrt(np.square(y - candidate).mean())),
            "baseline_rmse": float(np.sqrt(np.square(y - base).mean())),
            "oos_r2_relative_to_m2": 1 - float(np.square(y - candidate).sum()) / squared_base
            if squared_base
            else None,
            "candidate_directional_accuracy": float((np.sign(y) == np.sign(candidate)).mean()),
            "holm_status": "UNAVAILABLE",
            "holm_adjusted_p_value": None,
        }
        try:
            row.update(calendar_hac(d, group.week_start, group.crop_year.to_numpy(), int(horizon)))
            blocks = calendar_blocks(
                group.week_start, group.crop_year.to_numpy(), settings.block_size
            )
            row.update(block_interval(d, blocks, settings))
            row["inference_status"] = "CANDIDATE_CALCULATED"
        except InferenceError as error:
            row.update(inference_status="UNAVAILABLE", inference_blocker=str(error))
        rows.append(row)
    result = pd.DataFrame(rows)
    for _, family in result.groupby(["estimator", "horizon_weeks"]):
        if len(family) == 4 and family.inference_status.eq("CANDIDATE_CALCULATED").all():
            result.loc[family.index, "holm_adjusted_p_value"] = holm(family.raw_p_value.to_numpy())
            result.loc[family.index, "holm_status"] = "COMPLETE_CANDIDATE_FOUR_LAG_FAMILY"
    return result


def year_metrics(
    pairs: pd.DataFrame,
    expected: pd.DataFrame,
    design: StudyDesign | None = None,
) -> pd.DataFrame:
    """Show every fold's effect; never silently discard a weak or adverse year."""
    paired = validate_pairs(pairs, expected, design)
    rows = []
    keys = ["estimator", "horizon_weeks", "satellite_lag", "crop_year"]
    for key, group in paired.groupby(keys, sort=True):
        y, base, candidate = (group[column].to_numpy(float) for column in VALUES)
        baseline_mae, candidate_mae = float(abs(y - base).mean()), float(abs(y - candidate).mean())
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                **design_provenance(design),
                "classification": STATUS,
                "n": len(group),
                "baseline_mae": baseline_mae,
                "candidate_mae": candidate_mae,
                "delta_mae_improvement": baseline_mae - candidate_mae,
                "baseline_rmse": float(np.sqrt(np.square(y - base).mean())),
                "candidate_rmse": float(np.sqrt(np.square(y - candidate).mean())),
            }
        )
    return pd.DataFrame(rows)
