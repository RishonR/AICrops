"""Tests for trading-day multi-horizon target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aicrops.multi_horizon import attach_trading_day_targets


def test_attach_trading_day_targets_uses_future_observations_not_calendar_days() -> None:
    features = pd.DataFrame(
        {
            "feature_cutoff": [pd.Timestamp("2024-06-07 23:59:59.999999999", tz="UTC")],
            "availability_time": [pd.Timestamp("2024-06-07 12:00", tz="UTC")],
            "feature": [1.0],
        }
    )
    finance = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-06-07", "2024-06-10", "2024-06-11", "2024-06-12"], utc=True
            ),
            "close": [450.0, 454.0, 459.0, 463.0],
            "availability_time": pd.to_datetime(
                [
                    "2024-06-07 12:00Z",
                    "2024-06-10 12:00Z",
                    "2024-06-11 12:00Z",
                    "2024-06-12 12:00Z",
                ]
            ),
        }
    )

    result = attach_trading_day_targets(features, finance, horizons=(1, 3))

    one_day = result.loc[result["horizon_trading_days"] == 1].iloc[0]
    three_day = result.loc[result["horizon_trading_days"] == 3].iloc[0]
    assert one_day["target_end"] == pd.Timestamp("2024-06-10", tz="UTC")
    assert three_day["target_end"] == pd.Timestamp("2024-06-12", tz="UTC")
    assert one_day["target_return"] == np.log(454.0 / 450.0)
    assert three_day["target_return"] == np.log(463.0 / 450.0)
    assert (result["target_start"] > result["feature_cutoff"]).all()


def test_attach_trading_day_targets_does_not_bridge_unobserved_seasonal_gaps() -> None:
    features = pd.DataFrame(
        {
            "feature_cutoff": [pd.Timestamp("2024-06-07 23:59:59.999999999", tz="UTC")],
            "availability_time": [pd.Timestamp("2024-06-07 12:00", tz="UTC")],
        }
    )
    finance = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-06-07", "2024-06-10", "2025-03-17", "2025-03-18"], utc=True
            ),
            "close": [450.0, 454.0, 470.0, 471.0],
            "availability_time": pd.to_datetime(
                [
                    "2024-06-07 12:00Z",
                    "2024-06-10 12:00Z",
                    "2025-03-17 12:00Z",
                    "2025-03-18 12:00Z",
                ]
            ),
        }
    )

    result = attach_trading_day_targets(features, finance, horizons=(1, 3))

    assert result["horizon_trading_days"].tolist() == [1]
