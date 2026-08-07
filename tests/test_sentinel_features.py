"""Tests for bounded state-season Sentinel feature requests."""

from __future__ import annotations

from datetime import date

import pytest

from aicrops.sentinel_features import (
    SentinelFeatureError,
    SentinelStateSeasonRequest,
    fetch_weekly_sentinel_features,
    normalize_weekly_feature_collection,
)


def test_sentinel_request_requires_prior_year_mask_and_bounded_period() -> None:
    request = SentinelStateSeasonRequest(
        state_fips="19",
        season=2024,
        start=date(2024, 4, 1),
        end=date(2024, 10, 1),
        crop_mask_year=2023,
        scale_meters=500,
    )

    assert request.crop_mask_year < request.season
    assert request.state_fips == "19"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("crop_mask_year", 2024, "prior"),
        ("state_fips", "99", "FIPS"),
        ("scale_meters", 10, "scale"),
    ],
)
def test_sentinel_request_rejects_unsafe_design(
    field: str, value: object, message: str
) -> None:
    values: dict[str, object] = {
        "state_fips": "19",
        "season": 2024,
        "start": date(2024, 4, 1),
        "end": date(2024, 10, 1),
        "crop_mask_year": 2023,
        "scale_meters": 500,
    }
    values[field] = value

    with pytest.raises(SentinelFeatureError, match=message):
        SentinelStateSeasonRequest(**values)  # type: ignore[arg-type]


def test_normalize_weekly_feature_collection_preserves_timing_and_coverage() -> None:
    payload = {
        "features": [
            {
                "properties": {
                    "week_start": "2024-06-03",
                    "week_end": "2024-06-10",
                    "scene_count": 4,
                    "ndvi": 0.72,
                    "evi": 0.51,
                    "ndwi": 0.18,
                    "red_edge_ndvi": 0.41,
                    "valid_pixel_count": 1250,
                }
            }
        ]
    }

    frame = normalize_weekly_feature_collection(payload, state_fips="19", mask_year=2023)

    assert frame.loc[0, "state_fips"] == "19"
    assert frame.loc[0, "crop_mask_year"] == 2023
    assert frame.loc[0, "scene_count"] == 4
    assert frame.loc[0, "ndvi"] == pytest.approx(0.72)


@pytest.mark.network
def test_fetch_weekly_sentinel_features_bounded_live_smoke() -> None:
    request = SentinelStateSeasonRequest(
        state_fips="19",
        season=2024,
        start=date(2024, 6, 3),
        end=date(2024, 6, 17),
        crop_mask_year=2023,
        scale_meters=1_000,
    )

    frame = fetch_weekly_sentinel_features(request)

    assert not frame.empty
    assert frame["week_start"].min().date() >= request.start
    assert frame["week_end"].max().date() <= request.end


@pytest.mark.network
def test_fetch_weekly_sentinel_features_handles_sparse_early_season_weeks() -> None:
    request = SentinelStateSeasonRequest(
        state_fips="19",
        season=2017,
        start=date(2017, 4, 1),
        end=date(2017, 10, 1),
        crop_mask_year=2016,
        scale_meters=1_000,
    )

    frame = fetch_weekly_sentinel_features(request)

    assert not frame.empty
    assert (frame["scene_count"] > 0).all()


@pytest.mark.network
def test_fetch_weekly_sentinel_features_stays_within_statewide_memory_limit() -> None:
    request = SentinelStateSeasonRequest(
        state_fips="27",
        season=2017,
        start=date(2017, 4, 1),
        end=date(2017, 10, 1),
        crop_mask_year=2016,
        scale_meters=1_000,
    )

    frame = fetch_weekly_sentinel_features(request)

    assert not frame.empty
