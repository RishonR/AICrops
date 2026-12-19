"""Cutoff-safe construction of an exploratory weekly Corn proxy panel.

This module deliberately separates provider observations from their availability
ledger.  It will not infer historical release times from a download timestamp.
Consequently, live Yahoo/Open-Meteo/NASS artifacts need an independently
validated first-release availability ledger before they can form empirical rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from .leakage import LeakageError, assert_leakage_safe


class PanelError(ValueError):
    """Raised when a weekly panel cannot meet its timing and identity contract."""


_REQUIRED_TIMING: Final[set[str]] = {
    "date",
    "availability_time",
    "revision_status",
}
_FINANCE_COLUMNS: Final[set[str]] = _REQUIRED_TIMING | {"close"}
_WEATHER_COLUMNS: Final[set[str]] = _REQUIRED_TIMING | {"tmax_c", "precip_mm"}
_CROP_COLUMNS: Final[set[str]] = _REQUIRED_TIMING | {"state", "value_pct"}


@dataclass(frozen=True)
class WeeklyPanelResult:
    """An exploratory proxy panel with explicit feature/target timing columns."""

    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_contract: str
    scientific_status: str


def build_weekly_proxy_panel(
    finance: pd.DataFrame,
    weather: pd.DataFrame,
    crop_progress: pd.DataFrame,
    *,
    target_contract: str = "yahoo_zc_generic_unadjusted",
    horizon_weeks: int = 1,
    crop_report_max_age_days: int = 14,
    availability_mode: Literal["validated_first_release", "exploratory_assumed_next_day"] = (
        "validated_first_release"
    ),
) -> WeeklyPanelResult:
    """Build weekly rows only from records available by each Friday cutoff.

    ``finance`` must contain Yahoo's non-official continuous close proxy,
    ``weather`` daily controls, and state-level ``crop_progress`` percentages.
    Each input needs a caller-supplied first-release availability ledger.  This
    is an engineering contract: using provider-latest historical values as if
    they were available in real time is rejected.
    """
    if horizon_weeks <= 0:
        raise PanelError("horizon_weeks must be positive")
    if crop_report_max_age_days <= 0:
        raise PanelError("crop_report_max_age_days must be positive")
    if target_contract != "yahoo_zc_generic_unadjusted":
        raise PanelError("only the explicit exploratory Yahoo proxy contract is supported")
    if availability_mode not in {"validated_first_release", "exploratory_assumed_next_day"}:
        raise PanelError("availability_mode is invalid")

    finance_data = _prepare_source_frame(finance, _FINANCE_COLUMNS, "finance", availability_mode)
    weather_data = _prepare_source_frame(weather, _WEATHER_COLUMNS, "weather", availability_mode)
    crop_data = _prepare_source_frame(
        crop_progress, _CROP_COLUMNS, "crop_progress", availability_mode
    )
    if finance_data["date"].duplicated().any():
        raise PanelError("finance contains duplicate trade dates")
    if weather_data["date"].duplicated().any():
        raise PanelError("weather contains duplicate observation dates")
    if crop_data.duplicated(["date", "state"]).any():
        raise PanelError("crop_progress contains duplicate state/date observations")
    if not np.isfinite(finance_data["close"]).all() or (finance_data["close"] <= 0).any():
        raise PanelError("finance closes must be finite and positive")
    if not np.isfinite(weather_data[["tmax_c", "precip_mm"]].to_numpy()).all():
        raise PanelError("weather values must be finite")
    if not np.isfinite(crop_data["value_pct"]).all():
        raise PanelError("crop progress values must be finite")

    finance_weeks = _weekly_groups(finance_data)
    weather_weeks = _weekly_groups(weather_data)
    rows: list[dict[str, object]] = []
    week_labels = list(finance_weeks.groups)
    for index, week_end in enumerate(week_labels[:-horizon_weeks]):
        target_week_end = week_labels[index + horizon_weeks]
        if target_week_end != week_end + pd.Timedelta(weeks=horizon_weeks):
            continue
        finance_week = finance_weeks.get_group(week_end).sort_values("date")
        future_finance = finance_weeks.get_group(target_week_end).sort_values("date")
        if len(future_finance) < 2:
            continue
        cutoff = week_end + pd.Timedelta(days=1) - pd.Timedelta(1, unit="ns")
        timely_finance = finance_week.loc[finance_week["availability_time"] <= cutoff]
        if timely_finance.empty:
            continue
        cutoff_trade = timely_finance.iloc[-1]
        if week_end not in weather_weeks.groups:
            continue
        weekly_weather = weather_weeks.get_group(week_end)
        weekly_weather = weekly_weather.loc[weekly_weather["availability_time"] <= cutoff]
        if weekly_weather.empty:
            continue
        available_crop = crop_data.loc[
            (crop_data["date"] <= cutoff_trade["date"])
            & (
                crop_data["date"]
                >= cutoff_trade["date"] - pd.Timedelta(days=crop_report_max_age_days)
            )
            & (crop_data["availability_time"] <= cutoff)
        ]
        if available_crop.empty:
            continue
        latest_crop_date = available_crop["date"].max()
        latest_crop = available_crop.loc[available_crop["date"] == latest_crop_date]
        target_start = future_finance.iloc[0]["date"]
        target_end = future_finance.iloc[-1]["date"]
        availability_time = max(
            cutoff_trade["availability_time"],
            weekly_weather["availability_time"].max(),
            latest_crop["availability_time"].max(),
        )
        rows.append(
            {
                "feature_cutoff": cutoff,
                "availability_time": availability_time,
                "target_start": target_start,
                "target_end": target_end,
                "target_contract": target_contract,
                "finance_close": float(cutoff_trade["close"]),
                "weather_tmax_c_mean": float(weekly_weather["tmax_c"].mean()),
                "weather_precip_mm_sum": float(weekly_weather["precip_mm"].sum()),
                "crop_progress_pct_mean": float(latest_crop["value_pct"].mean()),
                "crop_progress_observation_date": latest_crop_date,
                "target_return": float(
                    np.log(future_finance.iloc[-1]["close"] / cutoff_trade["close"])
                ),
            }
        )
    panel = pd.DataFrame(rows)
    if panel.empty:
        raise PanelError(
            "no weekly rows satisfy the supplied first-release availability ledger"
        )
    try:
        assert_leakage_safe(panel)
    except LeakageError as error:
        raise PanelError(f"weekly panel leakage validation failed: {error}") from error
    features = (
        "finance_close",
        "weather_tmax_c_mean",
        "weather_precip_mm_sum",
        "crop_progress_pct_mean",
    )
    return WeeklyPanelResult(
        frame=panel.sort_values("feature_cutoff").reset_index(drop=True),
        feature_columns=features,
        target_contract=target_contract,
        scientific_status=(
            "exploratory_proxy_requires_validated_historical_availability"
            if availability_mode == "validated_first_release"
            else "exploratory_proxy_assumed_next_day_availability_not_realtime"
        ),
    )


def _prepare_source_frame(
    frame: pd.DataFrame,
    required: set[str],
    source: str,
    availability_mode: Literal["validated_first_release", "exploratory_assumed_next_day"],
) -> pd.DataFrame:
    """Validate and normalize one input source's timing ledger."""
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise PanelError(f"{source} is missing required columns: {missing}")
    if frame.empty:
        raise PanelError(f"{source} cannot be empty")
    prepared = frame.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], utc=True, errors="coerce").dt.normalize()
    prepared["availability_time"] = pd.to_datetime(
        prepared["availability_time"], utc=True, errors="coerce"
    )
    if prepared[["date", "availability_time"]].isna().any().any():
        raise PanelError(f"{source} contains invalid timestamps")
    allowed_statuses = {"first_release"}
    if availability_mode == "exploratory_assumed_next_day":
        allowed_statuses.add("exploratory_assumed_next_day")
    if not prepared["revision_status"].isin(allowed_statuses).all():
        raise PanelError(f"{source} requires permitted first_release availability records")
    return prepared.sort_values("date").reset_index(drop=True)


def _weekly_groups(frame: pd.DataFrame) -> Any:
    """Group already-normalized daily records into Friday-ending feature weeks."""
    days_to_friday = (4 - frame["date"].dt.weekday) % 7
    week_end = frame["date"] + pd.to_timedelta(days_to_friday, unit="D")
    return frame.groupby(week_end, observed=True)
