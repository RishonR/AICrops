"""Bounded Sentinel index formulas and leakage-safe weekly composites."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd


class SatelliteValidationError(ValueError):
    """Raised when satellite bands or temporal provenance violate the contract."""


_REQUIRED_BANDS = {"red", "nir"}


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Compute a normalized ratio while converting zero denominators to missing."""
    denominator = denominator.where(denominator != 0)
    return numerator / denominator


def compute_indices(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute optical indices from reflectance bands without mutating input."""
    required = {"scene_id", "date"} | _REQUIRED_BANDS
    missing = required.difference(frame.columns)
    if missing:
        raise SatelliteValidationError(
            f"Missing required satellite bands/columns: {sorted(missing)}"
        )
    if frame["scene_id"].duplicated().any():
        raise SatelliteValidationError("duplicate scene_id values are not allowed")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], utc=True)
    result["ndvi"] = _ratio(result["nir"] - result["red"], result["nir"] + result["red"])
    if {"green", "swir"}.issubset(result.columns):
        result["ndwi"] = _ratio(result["nir"] - result["swir"], result["nir"] + result["swir"])
    if {"blue", "green", "red"}.issubset(result.columns):
        result["evi"] = 2.5 * _ratio(
            result["nir"] - result["red"],
            result["nir"] + 6 * result["red"] - 7.5 * result["blue"] + 1,
        )
    if {"red_edge", "nir"}.issubset(result.columns):
        result["red_edge_ndvi"] = _ratio(
            result["nir"] - result["red_edge"], result["nir"] + result["red_edge"]
        )
    return result


def weekly_composite(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scene indices by Monday-start UTC week with scene diagnostics."""
    if frame.empty:
        raise SatelliteValidationError("Cannot composite an empty scene table.")
    result = frame.copy()
    if not pd.api.types.is_datetime64_any_dtype(result["date"]):
        result["date"] = pd.to_datetime(result["date"], utc=True)
    result["week"] = (
        result["date"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time.dt.tz_localize("UTC")
    )
    numeric = result.select_dtypes(include="number").columns.tolist()
    composite = result.groupby("week", as_index=False)[numeric].mean()
    counts = result.groupby("week")["scene_id"].nunique().rename("scene_count").reset_index()
    return composite.merge(counts, on="week", validate="one_to_one")


def fold_safe_anomaly(
    value: float, baseline_mean: float, baseline_end: str | date, cutoff: str | date
) -> float:
    """Return a centered value only when its normal ends no later than the cutoff."""
    baseline_date = pd.Timestamp(baseline_end).date()
    cutoff_date = pd.Timestamp(cutoff).date()
    if baseline_date > cutoff_date:
        raise SatelliteValidationError("future normal cannot be used before the feature cutoff")
    return value - baseline_mean


@dataclass(frozen=True)
class SatelliteDiagnostics:
    """Compact preprocessing diagnostics retained with a feature artifact."""

    scene_count: int
    duplicate_scene_count: int
    missing_fraction: float

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-compatible diagnostics."""
        return {
            "scene_count": self.scene_count,
            "duplicate_scene_count": self.duplicate_scene_count,
            "missing_fraction": self.missing_fraction,
        }
