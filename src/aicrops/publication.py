"""Publication-analysis contracts for sealed seasons and feature-family ablations."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


class PublicationError(ValueError):
    """Raised when a publication analysis would violate its frozen data contract."""


FINANCE_CALENDAR_FEATURES = (
    "finance_close",
    "week_sin",
    "week_cos",
)
WEATHER_USDA_FEATURES = (
    "weather_tmax_c_mean",
    "weather_precip_mm_sum",
    "crop_progress_pct_mean",
)
SATELLITE_INDEX_FEATURES = (
    "satellite_ndvi_mean",
    "satellite_evi_mean",
    "satellite_ndwi_mean",
    "satellite_red_edge_ndvi_mean",
)
SATELLITE_COVERAGE_FEATURES = (
    "satellite_scene_count",
    "satellite_valid_pixel_count",
)


def split_development_and_final(
    frame: pd.DataFrame,
    final_seasons: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return disjoint development/final rows with terminal seasons fully sealed."""
    if "feature_cutoff" not in frame.columns or frame.empty:
        raise PublicationError("analysis frame requires nonempty feature_cutoff values")
    if not final_seasons or len(set(final_seasons)) != len(final_seasons):
        raise PublicationError("final seasons must be nonempty and unique")
    cutoffs = pd.to_datetime(frame["feature_cutoff"], utc=True, errors="coerce")
    if cutoffs.isna().any():
        raise PublicationError("feature cutoffs contain invalid timestamps")
    years = cutoffs.dt.year
    observed = set(int(year) for year in years.unique())
    requested = set(int(year) for year in final_seasons)
    if missing := requested.difference(observed):
        raise PublicationError(f"final seasons missing from frame: {sorted(missing)}")
    final_mask = years.isin(requested)
    development = frame.loc[~final_mask].copy()
    final = frame.loc[final_mask].copy()
    if development.empty or final.empty:
        raise PublicationError("development and final partitions must both be nonempty")
    if cutoffs.loc[development.index].max() >= cutoffs.loc[final.index].min():
        raise PublicationError("final seasons must occur strictly after every development row")
    return development, final


def build_feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Build the frozen control ladder and separate biophysical/coverage ablations."""
    finance_calendar = list(FINANCE_CALENDAR_FEATURES)
    weather_usda = list(WEATHER_USDA_FEATURES)
    indices = list(SATELLITE_INDEX_FEATURES)
    coverage = list(SATELLITE_COVERAGE_FEATURES)
    required = set(finance_calendar + weather_usda + indices + coverage)
    if missing := required.difference(frame.columns):
        raise PublicationError(f"analysis features missing from frame: {sorted(missing)}")
    conventional = finance_calendar + weather_usda
    return {
        "finance_calendar": finance_calendar,
        "conventional_controls": conventional,
        "satellite_indices_only": indices,
        "satellite_coverage_only": coverage,
        "controls_plus_indices": conventional + indices,
        "controls_plus_coverage": conventional + coverage,
        "controls_plus_all_satellite": conventional + indices + coverage,
        "controls_without_weather": [
            *finance_calendar,
            "crop_progress_pct_mean",
        ],
        "controls_without_usda": [
            *finance_calendar,
            "weather_tmax_c_mean",
            "weather_precip_mm_sum",
        ],
    }
