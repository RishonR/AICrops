"""Tests for cutoff-safe satellite feature attachment."""

from __future__ import annotations

import pandas as pd

from aicrops.satellite_panel import attach_satellite_features


def test_attach_satellite_features_uses_latest_available_four_state_composite() -> None:
    panel = pd.DataFrame(
        {
            "feature_cutoff": [pd.Timestamp("2024-06-14 23:59:59.999999999", tz="UTC")],
            "availability_time": [pd.Timestamp("2024-06-14 12:00", tz="UTC")],
            "target_start": [pd.Timestamp("2024-06-17", tz="UTC")],
            "target_end": [pd.Timestamp("2024-06-21", tz="UTC")],
        }
    )
    satellite = pd.DataFrame(
        {
            "state": ["Iowa", "Illinois", "Nebraska", "Minnesota"],
            "week_start": pd.to_datetime(["2024-06-03"] * 4, utc=True),
            "week_end": pd.to_datetime(["2024-06-10"] * 4, utc=True),
            "ndvi": [0.7, 0.6, 0.5, 0.4],
            "evi": [0.5, 0.4, 0.3, 0.2],
            "ndwi": [0.2, 0.1, 0.0, -0.1],
            "red_edge_ndvi": [0.4, 0.3, 0.2, 0.1],
            "scene_count": [3, 4, 2, 3],
            "valid_pixel_count": [100, 200, 150, 50],
        }
    )

    result = attach_satellite_features(panel, satellite)

    assert result.loc[0, "satellite_ndvi_mean"] == 0.55
    assert result.loc[0, "satellite_scene_count"] == 12
    assert result.loc[0, "satellite_state_count"] == 4
    assert result.loc[0, "satellite_availability_time"] <= result.loc[0, "feature_cutoff"]


def test_satellite_staleness_is_measured_from_observation_end() -> None:
    panel = pd.DataFrame(
        {
            "feature_cutoff": [pd.Timestamp("2024-07-02", tz="UTC")],
            "availability_time": [pd.Timestamp("2024-07-01", tz="UTC")],
        }
    )
    satellite = pd.DataFrame(
        {
            "state": ["Iowa"],
            "week_start": pd.to_datetime(["2024-06-03"], utc=True),
            "week_end": pd.to_datetime(["2024-06-10"], utc=True),
            "ndvi": [0.7],
            "evi": [0.5],
            "ndwi": [0.2],
            "red_edge_ndvi": [0.4],
            "scene_count": [3],
            "valid_pixel_count": [100],
        }
    )

    result = attach_satellite_features(panel, satellite, maximum_staleness_days=21)

    assert pd.isna(result.loc[0, "satellite_ndvi_mean"])
