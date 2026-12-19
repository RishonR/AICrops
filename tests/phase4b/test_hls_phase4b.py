"""Phase 4B HLS processing-contract tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aicrops.hls_phase4b import (
    FEATURE_NAMES,
    aggregate_state_week,
    classify_missingness,
    compute_hls_indices,
    decode_fmask,
    hls_band_map,
    prior_cdl_year,
    scale_hls_reflectance,
    validate_observation_timing,
)


def test_fmask_rejects_every_frozen_quality_flag() -> None:
    values = pd.Series([0, 255, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 3 << 6])
    decoded = decode_fmask(values)

    assert decoded["quality_pass"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert decoded.loc[2, "cloud"]
    assert decoded.loc[3, "adjacent_cloud_shadow"]
    assert decoded.loc[4, "cloud_shadow"]
    assert decoded.loc[5, "snow_ice"]
    assert decoded.loc[6, "water"]
    assert decoded.loc[7, "aerosol_level"] == 3


def test_fmask_preserves_non_high_aerosol_levels() -> None:
    decoded = decode_fmask(pd.Series([0, 1 << 6, 2 << 6, 3 << 6]))

    assert decoded["aerosol_level"].tolist() == [0, 1, 2, 3]
    assert decoded["quality_pass"].tolist() == [True, True, True, False]


def test_fmask_rejects_non_integer_and_out_of_range_values() -> None:
    with pytest.raises(ValueError, match="integer values in.*0.*255"):
        decode_fmask(pd.Series([0.5]))
    with pytest.raises(ValueError, match="integer values in.*0.*255"):
        decode_fmask(pd.Series([np.nan]))
    with pytest.raises(ValueError, match="integer values in.*0.*255"):
        decode_fmask(pd.Series([256]))


def test_reflectance_scaling_is_applied_once_and_invalid_values_remain_missing() -> None:
    raw = pd.DataFrame(
        {
            "blue": [1000, -9999, 20000],
            "green": [2000, 2000, 2000],
            "red": [3000, 3000, 3000],
            "nir": [6000, 6000, 6000],
            "swir1": [4000, 4000, 4000],
            "swir2": [3500, 3500, 3500],
        }
    )
    scaled = scale_hls_reflectance(raw)

    assert scaled.loc[0, "blue"] == pytest.approx(0.1)
    assert pd.isna(scaled.loc[1, "blue"])
    assert pd.isna(scaled.loc[2, "blue"])
    with pytest.raises(ValueError, match="already appears scaled"):
        scale_hls_reflectance(scaled.fillna(0))


def test_hls_streams_use_the_common_scientific_bands() -> None:
    assert hls_band_map("HLSS30") == {
        "blue": "B2",
        "green": "B3",
        "red": "B4",
        "nir": "B8A",
        "swir1": "B11",
        "swir2": "B12",
    }
    assert hls_band_map("HLSL30")["nir"] == "B5"
    assert hls_band_map("HLSL30")["swir1"] == "B6"
    assert hls_band_map("HLSL30")["swir2"] == "B7"


def test_index_formulas_and_zero_denominators() -> None:
    reflectance = pd.DataFrame(
        {
            "blue": [0.1, 0.0],
            "green": [0.2, 0.0],
            "red": [0.2, 0.0],
            "nir": [0.6, 0.0],
            "swir1": [0.4, 0.0],
            "swir2": [0.3, 0.0],
        }
    )
    result = compute_hls_indices(reflectance)

    assert result.loc[0, "ndvi"] == pytest.approx(0.5)
    assert result.loc[0, "evi"] == pytest.approx(2.5 * 0.4 / (0.6 + 1.2 - 0.75 + 1))
    assert result.loc[0, "ndmi"] == pytest.approx(0.2)
    assert result.loc[0, "nbr2"] == pytest.approx(1 / 7)
    assert pd.isna(result.loc[1, "ndvi"])
    assert pd.isna(result.loc[1, "ndmi"])
    assert pd.isna(result.loc[1, "nbr2"])


def test_timing_requires_strictly_pre_cutoff_observations() -> None:
    validate_observation_timing(
        pd.Timestamp("2020-05-03T17:00:00Z"),
        pd.Timestamp("2020-05-04T05:00:00Z"),
        pd.Timestamp("2020-05-09T04:59:59Z"),
    )
    with pytest.raises(ValueError, match="strictly precede"):
        validate_observation_timing(
            pd.Timestamp("2020-05-04T05:00:00Z"),
            pd.Timestamp("2020-05-04T05:00:00Z"),
            pd.Timestamp("2020-05-09T04:59:59Z"),
        )


def test_prior_year_cdl_selection_and_resolution_transition() -> None:
    assert prior_cdl_year(2017) == (2016, 30)
    assert prior_cdl_year(2024) == (2023, 30)
    assert prior_cdl_year(2025) == (2024, 10)


@pytest.mark.parametrize(
    ("source_count", "cloud", "snow", "pixels", "bands", "processing", "expected"),
    [
        (0, 0.0, 0.0, 0, True, False, "NO_SOURCE_OBSERVATION"),
        (1, 0.6, 0.0, 1000, True, False, "CLOUD_FAILURE"),
        (1, 0.1, 0.6, 1000, True, False, "SNOW_FAILURE"),
        (1, 0.1, 0.0, 99, True, False, "INSUFFICIENT_PIXELS"),
        (1, 0.1, 0.0, 1000, False, False, "MISSING_BAND"),
        (1, 0.1, 0.0, 1000, True, True, "PROCESSING_FAILURE"),
        (1, 0.1, 0.0, 1000, True, False, "VALID"),
    ],
)
def test_missingness_categories_are_not_collapsed(
    source_count: int,
    cloud: float,
    snow: float,
    pixels: int,
    bands: bool,
    processing: bool,
    expected: str,
) -> None:
    assert (
        classify_missingness(
            source_count=source_count,
            cloud_fraction=cloud,
            snow_fraction=snow,
            valid_pixel_count=pixels,
            required_bands_present=bands,
            processing_failed=processing,
        )
        == expected
    )


def test_union_quality_share_governs_weekly_usability() -> None:
    """Repeated cloudy acquisitions cannot invalidate broad clear weekly support."""
    assert (
        classify_missingness(
            source_count=10,
            cloud_fraction=0.7,
            snow_fraction=0.0,
            valid_pixel_count=1000,
            required_bands_present=True,
            processing_failed=False,
            quality_pass_fraction=0.6,
        )
        == "VALID"
    )


def test_state_week_aggregation_never_bridges_missing_weeks() -> None:
    rows = pd.DataFrame(
        {
            "forecast_origin": pd.to_datetime(["2020-05-08", "2020-05-15", "2020-05-22"], utc=True),
            "state": ["Iowa"] * 3,
            "missingness_category": ["VALID", "CLOUD_FAILURE", "VALID"],
            "ndvi_median": [0.5, np.nan, 0.7],
        }
    )
    result = aggregate_state_week(rows, value_columns=["ndvi_median"])

    assert pd.isna(result.loc[1, "ndvi_median"])
    assert pd.isna(result.loc[1, "ndvi_median_change_1w"])
    assert pd.isna(result.loc[2, "ndvi_median_change_1w"])


def test_frozen_model_facing_feature_budget_excludes_anomalies() -> None:
    assert len(FEATURE_NAMES) == 16
    assert len(FEATURE_NAMES) <= 32
    assert not any("expected" in name or "anomaly" in name for name in FEATURE_NAMES)
