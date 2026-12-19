"""Leakage-safe stage-conditioned and distributed-lag feature construction."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import pandas as pd

from .leakage import LeakageError, assert_leakage_safe


class PhenologyError(ValueError):
    """Raised when stage/GDD or lag features violate temporal design contracts."""


def add_stage_interactions(
    frame: pd.DataFrame, feature_columns: Sequence[str], stage_column: str
) -> pd.DataFrame:
    """Interact numeric controls with caller-supplied stage labels without inferring thresholds.

    Growth-stage labels must be supplied by a provenance-bearing upstream source;
    this function intentionally does not derive phenology thresholds from GDD.
    """
    _assert_temporal_contract(frame)
    if not feature_columns:
        raise PhenologyError("at least one feature column is required")
    required = set(feature_columns) | {stage_column}
    missing = required.difference(frame.columns)
    if missing:
        raise PhenologyError(f"stage interaction frame missing columns: {sorted(missing)}")
    if frame[stage_column].isna().any() or not frame[stage_column].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise PhenologyError("stage labels must be non-empty strings")
    result = frame.copy()
    stages = sorted(result[stage_column].unique())
    for feature in feature_columns:
        values = pd.to_numeric(result[feature], errors="coerce")
        if values.isna().any():
            raise PhenologyError(
                f"stage interaction feature {feature} must be numeric and nonmissing"
            )
        for stage in stages:
            result[f"{feature}__stage__{stage}"] = values.where(result[stage_column] == stage, 0.0)
    return result


def add_temporal_lags(
    frame: pd.DataFrame, feature_columns: Sequence[str], lags: Sequence[int]
) -> pd.DataFrame:
    """Append strictly prior-cutoff feature lags without backfill or future imputation."""
    _assert_temporal_contract(frame)
    if not feature_columns:
        raise PhenologyError("at least one feature column is required")
    if not lags or any(not isinstance(lag, int) or lag <= 0 for lag in lags):
        raise PhenologyError("lags must be a non-empty sequence of positive integers")
    missing = set(feature_columns).difference(frame.columns)
    if missing:
        raise PhenologyError(f"lag frame missing columns: {sorted(missing)}")
    result = frame.sort_values("feature_cutoff").reset_index(drop=True).copy()
    if result["feature_cutoff"].duplicated().any():
        raise PhenologyError("feature_cutoff values must be unique for temporal lags")
    for feature in feature_columns:
        values = pd.to_numeric(result[feature], errors="coerce")
        if values.isna().any():
            raise PhenologyError(f"lag feature {feature} must be numeric and nonmissing")
        for lag in sorted(set(lags)):
            result[f"{feature}__lag_{lag}"] = values.shift(lag)
    return result


def exclude_usda_report_windows(
    frame: pd.DataFrame, report_times: Sequence[datetime], window_days: int
) -> pd.DataFrame:
    """Exclude cutoffs in caller-supplied USDA release windows without inferring a schedule.

    A report window begins at the reported release timestamp and lasts for
    ``window_days``. Callers must preserve the release-source provenance outside
    this design-matrix helper.
    """
    _assert_temporal_contract(frame)
    if window_days <= 0:
        raise PhenologyError("window_days must be positive")
    if any(reported_at.tzinfo is None for reported_at in report_times):
        raise PhenologyError("report_times must be timezone-aware")
    result = frame.copy()
    cutoffs = pd.to_datetime(result["feature_cutoff"], utc=True)
    keep = pd.Series(True, index=result.index)
    for reported_at in report_times:
        start = pd.Timestamp(reported_at).tz_convert("UTC")
        end = start + pd.Timedelta(days=window_days)
        keep &= ~((cutoffs >= start) & (cutoffs < end))
    return result.loc[keep].reset_index(drop=True)


def _assert_temporal_contract(frame: pd.DataFrame) -> None:
    """Translate existing leakage validation into a phase-specific design-matrix error."""
    try:
        assert_leakage_safe(frame)
    except LeakageError as error:
        raise PhenologyError(f"stage/lag availability contract failed: {error}") from error
