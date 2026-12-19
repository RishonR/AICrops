"""TDD coverage for stage-conditioned and distributed-lag design matrices."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from aicrops.phenology import (
    PhenologyError,
    add_stage_interactions,
    add_temporal_lags,
    exclude_usda_report_windows,
)


def _frame() -> pd.DataFrame:
    dates = pd.date_range("2024-06-03", periods=4, freq="7D", tz="UTC")
    return pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=7),
            "target_end": dates + pd.Timedelta(days=14),
            "stage": ["vegetative", "vegetative", "reproductive", "reproductive"],
            "gdd": [100.0, 200.0, 300.0, 400.0],
            "ndvi": [0.2, 0.3, 0.5, 0.6],
        }
    )


def test_stage_interactions_use_caller_supplied_stage_labels_without_thresholds() -> None:
    result = add_stage_interactions(_frame(), feature_columns=["ndvi"], stage_column="stage")

    assert result.loc[0, "ndvi__stage__vegetative"] == pytest.approx(0.2)
    assert result.loc[0, "ndvi__stage__reproductive"] == pytest.approx(0.0)
    assert result.loc[2, "ndvi__stage__reproductive"] == pytest.approx(0.5)
    assert "gdd" in result.columns


def test_temporal_lags_use_prior_cutoffs_and_reject_nonpositive_lags() -> None:
    result = add_temporal_lags(_frame(), feature_columns=["ndvi"], lags=[1, 2])

    assert pd.isna(result.loc[0, "ndvi__lag_1"])
    assert result.loc[2, "ndvi__lag_1"] == pytest.approx(0.3)
    assert result.loc[3, "ndvi__lag_2"] == pytest.approx(0.3)
    with pytest.raises(PhenologyError, match="positive"):
        add_temporal_lags(_frame(), feature_columns=["ndvi"], lags=[0])


def test_stage_data_requires_timely_availability() -> None:
    frame = _frame()
    frame.loc[0, "availability_time"] = datetime(2024, 6, 4, tzinfo=UTC)
    with pytest.raises(PhenologyError, match="availability"):
        add_stage_interactions(frame, feature_columns=["ndvi"], stage_column="stage")


def test_usda_report_window_exclusion_uses_caller_supplied_release_timestamps() -> None:
    result = exclude_usda_report_windows(
        _frame(),
        report_times=[datetime(2024, 6, 10, tzinfo=UTC)],
        window_days=7,
    )

    assert list(result["feature_cutoff"].dt.day) == [3, 17, 24]
