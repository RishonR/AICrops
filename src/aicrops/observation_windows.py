"""Target-free observation-cutoff routing on the frozen Chicago weekly grid."""

from __future__ import annotations

import pandas as pd

TIMEZONE = "America/Chicago"
LAG_DAYS = {"1d": 1, "1w": 7, "2w": 14, "4w": 28}


def observation_cutoff(origin, lag: str) -> pd.Timestamp:
    """Apply the approved 24-hour / 7,14,28-calendar-day lag semantics.

    Calendar days use the forecast calendar's timezone, including DST changes.
    Product-delivery admission is separate from this observation-time envelope.
    """
    value = pd.Timestamp(origin)
    if pd.isna(value) or value.tzinfo is None or lag not in LAG_DAYS:
        raise ValueError("aware forecast origin and approved observation lag required")
    local = value.tz_convert(TIMEZONE)
    if lag == "1d":
        return (value - pd.Timedelta(hours=24)).tz_convert("UTC")
    return (local - pd.DateOffset(days=LAG_DAYS[lag])).tz_convert("UTC")


def completed_week_window(origin, lag: str) -> dict:
    """Latest complete Monday-to-Monday week ending strictly before the cutoff.

    There is no search for a clearer or more available alternative week. A source
    interval crossing a DST transition can have 167 or 169 elapsed hours while
    still representing seven complete local calendar days.
    """
    cutoff = observation_cutoff(origin, lag)
    local = cutoff.tz_convert(TIMEZONE)
    stop = local.normalize() - pd.DateOffset(days=local.weekday())
    if stop >= local:
        stop -= pd.DateOffset(days=7)
    start = stop - pd.DateOffset(days=7)
    return {
        "satellite_lag": lag,
        "allowed_cutoff": cutoff,
        "source_start_inclusive": start.tz_convert("UTC"),
        "source_stop_exclusive": stop.tz_convert("UTC"),
        "source_week_id": stop.date().isoformat(),
        "source_week_timezone": TIMEZONE,
    }


def build_requests(metadata: pd.DataFrame) -> pd.DataFrame:
    """Expand sealed development origin/horizon metadata, never target values."""
    columns = [
        "row_id",
        "crop_year",
        "contract_id",
        "forecast_origin",
        "target_end",
        "horizon_weeks",
    ]
    if metadata.empty or set(columns) - set(metadata):
        raise ValueError("complete development origin metadata required")
    frame = metadata[columns].copy()
    if frame.isna().any().any() or frame.row_id.duplicated().any():
        raise ValueError("unique nonmissing origin/horizon metadata required")
    for column in ("crop_year", "horizon_weeks"):
        value = pd.to_numeric(frame[column], errors="raise")
        if not value.eq(value.astype(int)).all():
            raise ValueError("integer year and horizon required")
        frame[column] = value.astype(int)
    if (
        not frame.crop_year.isin(range(2017, 2025)).all()
        or not frame.horizon_weeks.isin([1, 2, 4]).all()
    ):
        raise ValueError("development 2017-2024 and approved horizons only; terminal refused")
    for column in ("forecast_origin", "target_end"):
        if any(pd.Timestamp(value).tzinfo is None for value in frame[column]):
            raise ValueError("aware forecast/endpoint metadata required")
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    if (
        not frame.forecast_origin.dt.tz_convert(TIMEZONE).dt.year.eq(frame.crop_year).all()
        or not frame.target_end.gt(frame.forecast_origin).all()
        or not frame.contract_id.eq("ZCZ" + frame.crop_year.astype(str).str[-2:]).all()
    ):
        raise ValueError("forecast/contract/year/target interval identity mismatch")
    return pd.DataFrame(
        [
            {**row, **completed_week_window(row["forecast_origin"], lag)}
            for row in frame.to_dict("records")
            for lag in LAG_DAYS
        ]
    ).sort_values(["crop_year", "forecast_origin", "horizon_weeks", "satellite_lag"])
