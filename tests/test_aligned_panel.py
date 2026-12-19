"""TDD coverage for cutoff-safe real-source weekly proxy panel construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aicrops.aligned_panel import PanelError, build_weekly_proxy_panel


def _source_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-05-06", periods=30, tz="UTC")
    availability = dates + pd.Timedelta(hours=12)
    finance = pd.DataFrame(
        {
            "date": dates,
            "close": np.linspace(440.0, 469.0, len(dates)),
            "availability_time": availability,
            "revision_status": "first_release",
        }
    )
    weather = pd.DataFrame(
        {
            "date": dates,
            "tmax_c": np.linspace(18.0, 26.0, len(dates)),
            "precip_mm": np.ones(len(dates)),
            "availability_time": availability,
            "revision_status": "first_release",
        }
    )
    crop_dates = dates[dates.weekday == 4]
    crop = pd.DataFrame(
        {
            "date": list(crop_dates) * 2,
            "state": ["IA"] * len(crop_dates) + ["IL"] * len(crop_dates),
            "value_pct": [55.0] * len(crop_dates) + [60.0] * len(crop_dates),
            "availability_time": list(crop_dates + pd.Timedelta(hours=12)) * 2,
            "revision_status": "first_release",
        }
    )
    return finance, weather, crop


def test_weekly_panel_uses_only_timely_first_release_inputs() -> None:
    finance, weather, crop = _source_frames()

    result = build_weekly_proxy_panel(finance, weather, crop)

    assert result.target_contract == "yahoo_zc_generic_unadjusted"
    assert (
        result.scientific_status
        == "exploratory_proxy_requires_validated_historical_availability"
    )
    assert len(result.frame) == 5
    assert (result.frame["availability_time"] <= result.frame["feature_cutoff"]).all()
    assert (result.frame["target_start"] > result.frame["feature_cutoff"]).all()
    assert (result.frame["target_end"] > result.frame["target_start"]).all()
    assert result.frame["crop_progress_pct_mean"].eq(57.5).all()
    assert tuple(result.feature_columns) == (
        "finance_close",
        "weather_tmax_c_mean",
        "weather_precip_mm_sum",
        "crop_progress_pct_mean",
    )


def test_weekly_panel_rejects_provider_latest_crop_history() -> None:
    finance, weather, crop = _source_frames()
    crop.loc[0, "revision_status"] = "revised"

    with pytest.raises(PanelError, match="first_release"):
        build_weekly_proxy_panel(finance, weather, crop)


def test_weekly_panel_refuses_rows_with_late_weather_availability() -> None:
    finance, weather, crop = _source_frames()
    weather["availability_time"] = weather["date"] + pd.Timedelta(days=14)

    with pytest.raises(PanelError, match="no weekly rows"):
        build_weekly_proxy_panel(finance, weather, crop)


def test_weekly_panel_does_not_carry_stale_crop_reports_across_seasons() -> None:
    finance, weather, crop = _source_frames()
    first_report = crop["date"].min()
    crop = crop.loc[crop["date"].eq(first_report)].copy()

    result = build_weekly_proxy_panel(finance, weather, crop)

    cutoff_dates = pd.to_datetime(result.frame["feature_cutoff"], utc=True).dt.normalize()
    report_dates = pd.to_datetime(
        result.frame["crop_progress_observation_date"], utc=True
    )
    assert (cutoff_dates - report_dates).le(pd.Timedelta(days=14)).all()
    assert len(result.frame) == 3


def test_weekly_panel_requires_all_source_timing_columns() -> None:
    finance, weather, crop = _source_frames()

    with pytest.raises(PanelError, match="missing required"):
        build_weekly_proxy_panel(finance.drop(columns="availability_time"), weather, crop)


def test_weekly_panel_labels_explicit_assumed_availability_as_non_realtime() -> None:
    finance, weather, crop = _source_frames()
    for frame in (finance, weather):
        frame["revision_status"] = "exploratory_assumed_next_day"

    result = build_weekly_proxy_panel(
        finance,
        weather,
        crop,
        availability_mode="exploratory_assumed_next_day",
    )

    assert result.scientific_status == (
        "exploratory_proxy_assumed_next_day_availability_not_realtime"
    )


def test_weekly_panel_does_not_bridge_seasonal_gaps_as_one_week_targets() -> None:
    finance, weather, crop = _source_frames()
    shifted_frames: list[pd.DataFrame] = []
    for frame in (finance, weather, crop):
        shifted = frame.copy()
        shifted["date"] += pd.Timedelta(weeks=52)
        shifted["availability_time"] += pd.Timedelta(weeks=52)
        shifted_frames.append(pd.concat([frame, shifted], ignore_index=True))

    result = build_weekly_proxy_panel(*shifted_frames)

    maximum_target_end = result.frame["feature_cutoff"] + pd.Timedelta(days=7)
    assert (result.frame["target_end"] <= maximum_target_end).all()


def test_weekly_panel_skips_future_weeks_with_only_one_trade_date() -> None:
    finance, weather, crop = _source_frames()
    one_day_week = finance["date"].between("2024-05-13", "2024-05-17")
    keep = ~one_day_week | finance["date"].eq(pd.Timestamp("2024-05-13", tz="UTC"))

    result = build_weekly_proxy_panel(finance.loc[keep], weather, crop)

    assert (result.frame["target_end"] > result.frame["target_start"]).all()
