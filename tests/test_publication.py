"""Tests for publication-analysis data isolation and feature-set contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from aicrops.publication import (
    PublicationError,
    build_feature_sets,
    split_development_and_final,
)


def _frame() -> pd.DataFrame:
    cutoffs = pd.to_datetime(
        ["2021-06-04", "2022-06-03", "2023-06-02", "2024-06-07", "2025-06-06"],
        utc=True,
    )
    return pd.DataFrame(
        {
            "feature_cutoff": cutoffs,
            "finance_close": range(5),
            "week_sin": range(5),
            "week_cos": range(5),
            "weather_tmax_c_mean": range(5),
            "weather_precip_mm_sum": range(5),
            "crop_progress_pct_mean": range(5),
            "satellite_ndvi_mean": range(5),
            "satellite_evi_mean": range(5),
            "satellite_ndwi_mean": range(5),
            "satellite_red_edge_ndvi_mean": range(5),
            "satellite_scene_count": range(5),
            "satellite_valid_pixel_count": range(5),
        }
    )


def test_final_seasons_are_excluded_from_development() -> None:
    development, final = split_development_and_final(_frame(), (2024, 2025))

    assert pd.to_datetime(development["feature_cutoff"], utc=True).dt.year.max() == 2023
    assert set(pd.to_datetime(final["feature_cutoff"], utc=True).dt.year) == {2024, 2025}
    assert set(development.index).isdisjoint(final.index)


def test_split_rejects_nonterminal_or_missing_final_seasons() -> None:
    with pytest.raises(PublicationError, match="strictly after"):
        split_development_and_final(_frame(), (2022, 2024))
    with pytest.raises(PublicationError, match="missing"):
        split_development_and_final(_frame(), (2026,))


def test_feature_ladder_separates_indices_from_observation_coverage() -> None:
    sets = build_feature_sets(_frame())

    assert "satellite_scene_count" not in sets["controls_plus_indices"]
    assert "satellite_valid_pixel_count" not in sets["controls_plus_indices"]
    assert "satellite_ndvi_mean" not in sets["controls_plus_coverage"]
    assert set(sets["conventional_controls"]).issubset(sets["controls_plus_indices"])
    assert set(sets["conventional_controls"]).issubset(sets["controls_plus_all_satellite"])
