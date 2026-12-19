"""Pure, target-blind processing contracts for U.S. HLS Phase 4B data."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


class HLSPhase4BError(ValueError):
    """Raised when a Phase 4B satellite-processing contract is violated."""


REFLECTANCE_BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
INDEX_NAMES = ("ndvi", "evi", "ndmi", "nbr2")
MISSINGNESS_CATEGORIES = (
    "NO_SOURCE_OBSERVATION",
    "CLOUD_FAILURE",
    "SNOW_FAILURE",
    "INSUFFICIENT_PIXELS",
    "QUALITY_FAILURE",
    "MISSING_BAND",
    "PROCESSING_FAILURE",
    "VALID",
)
FEATURE_NAMES = (
    "us_top10_ndvi_mean",
    "us_top10_evi_mean",
    "us_top10_ndmi_mean",
    "us_top10_nbr2_mean",
    "us_top10_ndvi_mean_change_1w",
    "us_top10_ndmi_mean_change_1w",
    "us_top10_ndvi_p10",
    "us_top10_ndmi_p10",
    "us_top10_ndvi_iqr",
    "us_top10_ndmi_iqr",
    "us_four_state_ndvi_mean",
    "us_four_state_evi_mean",
    "us_four_state_ndmi_mean",
    "us_four_state_nbr2_mean",
    "us_top10_quality_pass_share",
    "us_top10_missing_state_share",
)


def hls_band_map(sensor_stream: str) -> dict[str, str]:
    """Return the frozen common-band mapping for an HLS v2 sensor stream."""
    mappings = {
        "HLSS30": {
            "blue": "B2",
            "green": "B3",
            "red": "B4",
            "nir": "B8A",
            "swir1": "B11",
            "swir2": "B12",
        },
        "HLSL30": {
            "blue": "B2",
            "green": "B3",
            "red": "B4",
            "nir": "B5",
            "swir1": "B6",
            "swir2": "B7",
        },
    }
    try:
        return mappings[sensor_stream].copy()
    except KeyError as error:
        raise HLSPhase4BError(f"Unsupported HLS stream: {sensor_stream}") from error


def scale_hls_reflectance(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the HLS 0.0001 scale once and mask fill/out-of-range reflectance.

    The documented HLS v2 NBAR valid range is -0.2 through 1.6. Raw fill is
    -9999. Values outside the range are retained only in source diagnostics and
    become missing in the index input returned here.
    """
    if missing := set(REFLECTANCE_BANDS).difference(frame.columns):
        raise HLSPhase4BError(f"Missing required reflectance bands: {sorted(missing)}")
    numeric = frame.loc[:, REFLECTANCE_BANDS].apply(pd.to_numeric, errors="coerce")
    finite = numeric.stack().dropna()
    if not finite.empty and finite.abs().le(2).all():
        raise HLSPhase4BError("Reflectance already appears scaled")
    scaled: pd.DataFrame = numeric.mask(numeric.eq(-9999)).mul(0.0001)
    result: pd.DataFrame = scaled.where(scaled.ge(-0.2) & scaled.le(1.6))
    return result


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide while representing zero or non-finite denominators as missing."""
    safe = denominator.where(denominator.ne(0) & np.isfinite(denominator))
    return numerator.div(safe).where(np.isfinite(numerator))


def compute_hls_indices(reflectance: pd.DataFrame) -> pd.DataFrame:
    """Compute only the four frozen common-band HLS indices."""
    if missing := set(REFLECTANCE_BANDS).difference(reflectance.columns):
        raise HLSPhase4BError(f"Missing required reflectance bands: {sorted(missing)}")
    values = reflectance.loc[:, REFLECTANCE_BANDS].apply(pd.to_numeric, errors="coerce")
    result = pd.DataFrame(index=values.index)
    result["ndvi"] = _safe_ratio(values.nir - values.red, values.nir + values.red)
    result["evi"] = 2.5 * _safe_ratio(
        values.nir - values.red,
        values.nir + 6 * values.red - 7.5 * values.blue + 1,
    )
    result["ndmi"] = _safe_ratio(values.nir - values.swir1, values.nir + values.swir1)
    result["nbr2"] = _safe_ratio(values.swir1 - values.swir2, values.swir1 + values.swir2)
    return result.replace([np.inf, -np.inf], np.nan)


def validate_observation_timing(
    sensing_time: pd.Timestamp,
    allowed_cutoff: pd.Timestamp,
    forecast_origin: pd.Timestamp,
) -> None:
    """Require sensing < allowed cutoff <= forecast origin using aware times."""
    times = [pd.Timestamp(item) for item in (sensing_time, allowed_cutoff, forecast_origin)]
    if any(item.tzinfo is None for item in times):
        raise HLSPhase4BError("Satellite timing values must be timezone aware")
    if not times[0] < times[1]:
        raise HLSPhase4BError("Sensing time must strictly precede the allowed cutoff")
    if times[1] > times[2]:
        raise HLSPhase4BError("Allowed cutoff must not follow the forecast origin")


def prior_cdl_year(crop_year: int) -> tuple[int, int]:
    """Return the prospective prior-year CDL support and its native resolution."""
    if isinstance(crop_year, bool) or not 2017 <= crop_year <= 2025:
        raise HLSPhase4BError("Crop year must be an integer from 2017 through 2025")
    support_year = crop_year - 1
    return support_year, 10 if support_year >= 2024 else 30


def classify_missingness(
    *,
    source_count: int,
    cloud_fraction: float,
    snow_fraction: float,
    valid_pixel_count: int,
    required_bands_present: bool,
    processing_failed: bool,
    quality_pass_fraction: float | None = None,
) -> str:
    """Apply the frozen deterministic missingness hierarchy."""
    if source_count <= 0:
        return "NO_SOURCE_OBSERVATION"
    if processing_failed:
        return "PROCESSING_FAILURE"
    if not required_bands_present:
        return "MISSING_BAND"
    if valid_pixel_count < 100:
        return "INSUFFICIENT_PIXELS"
    if quality_pass_fraction is not None and quality_pass_fraction >= 0.5:
        return "VALID"
    if cloud_fraction > 0.5:
        return "CLOUD_FAILURE"
    if snow_fraction > 0.5:
        return "SNOW_FAILURE"
    if quality_pass_fraction is not None and quality_pass_fraction < 0.5:
        return "QUALITY_FAILURE"
    return "VALID"


def aggregate_state_week(
    rows: pd.DataFrame,
    *,
    value_columns: Sequence[str],
) -> pd.DataFrame:
    """Attach exact one-week changes without bridging unavailable state weeks."""
    required = {"forecast_origin", "state", "missingness_category", *value_columns}
    if missing := required.difference(rows.columns):
        raise HLSPhase4BError(f"State-week rows are missing columns: {sorted(missing)}")
    result = rows.copy()
    result["forecast_origin"] = pd.to_datetime(result["forecast_origin"], utc=True, errors="coerce")
    if result["forecast_origin"].isna().any():
        raise HLSPhase4BError("State-week forecast origins must be valid timestamps")
    if result.duplicated(["forecast_origin", "state"]).any():
        raise HLSPhase4BError("State-week keys must be unique")
    result = result.sort_values(["state", "forecast_origin"]).reset_index(drop=True)
    grouped = result.groupby("state", sort=False)
    prior_time = grouped["forecast_origin"].shift(1)
    exact_week = result["forecast_origin"].sub(prior_time).eq(pd.Timedelta(days=7))
    current_valid = result["missingness_category"].eq("VALID")
    prior_valid = grouped["missingness_category"].shift(1).eq("VALID")
    for column in value_columns:
        prior = grouped[column].shift(1)
        result[f"{column}_change_1w"] = result[column].sub(prior).where(
            exact_week & current_valid & prior_valid
        )
    return result


def decode_fmask(values: pd.Series) -> pd.DataFrame:
    """Decode the frozen HLS v2 Fmask bits and return auditable quality flags.

    Fill value 255, cloud, adjacent cloud/shadow, shadow, snow/ice, water, and
    high aerosol are ineligible for the authoritative primary feature block.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = numeric.isna() | numeric.lt(0) | numeric.gt(255) | numeric.mod(1).ne(0)
    if invalid.any():
        raise HLSPhase4BError("Fmask must contain integer values in the range 0..255")
    encoded = numeric.astype("uint8")
    result = pd.DataFrame(index=values.index)
    result["fill"] = encoded.eq(255)
    result["cloud"] = (encoded & (1 << 1)).ne(0)
    result["adjacent_cloud_shadow"] = (encoded & (1 << 2)).ne(0)
    result["cloud_shadow"] = (encoded & (1 << 3)).ne(0)
    result["snow_ice"] = (encoded & (1 << 4)).ne(0)
    result["water"] = (encoded & (1 << 5)).ne(0)
    result["aerosol_level"] = ((encoded & (3 << 6)) // 64).astype("uint8")
    result["high_aerosol"] = result["aerosol_level"].eq(3)
    rejected = [
        "fill",
        "cloud",
        "adjacent_cloud_shadow",
        "cloud_shadow",
        "snow_ice",
        "water",
        "high_aerosol",
    ]
    result["quality_pass"] = ~result[rejected].any(axis=1)
    return result
