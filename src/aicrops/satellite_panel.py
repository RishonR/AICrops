"""Cutoff-safe attachment of retrospective Sentinel aggregate features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .leakage import LeakageError, assert_leakage_safe


class SatellitePanelError(ValueError):
    """Raised when satellite features cannot be attached without timing ambiguity."""


_INDEX_COLUMNS = ("ndvi", "evi", "ndwi", "red_edge_ndvi")


def attach_satellite_features(
    panel: pd.DataFrame,
    satellite: pd.DataFrame,
    *,
    maximum_staleness_days: int = 21,
) -> pd.DataFrame:
    """Attach the latest conservatively available four-state satellite composite."""
    panel_required = {"feature_cutoff", "availability_time"}
    satellite_required = {
        "state",
        "week_start",
        "week_end",
        "scene_count",
        "valid_pixel_count",
        *_INDEX_COLUMNS,
    }
    if missing := panel_required.difference(panel.columns):
        raise SatellitePanelError(f"panel is missing {sorted(missing)}")
    if missing := satellite_required.difference(satellite.columns):
        raise SatellitePanelError(f"satellite table is missing {sorted(missing)}")
    if panel.empty or satellite.empty:
        raise SatellitePanelError("panel and satellite tables must be nonempty")
    if maximum_staleness_days <= 0:
        raise SatellitePanelError("maximum satellite staleness must be positive")

    features = satellite.copy()
    features["week_start"] = pd.to_datetime(features["week_start"], utc=True, errors="coerce")
    features["week_end"] = pd.to_datetime(features["week_end"], utc=True, errors="coerce")
    numeric = [*_INDEX_COLUMNS, "scene_count", "valid_pixel_count"]
    features[numeric] = features[numeric].apply(pd.to_numeric, errors="coerce")
    if features[["week_start", "week_end", *numeric]].isna().any().any():
        raise SatellitePanelError("satellite table contains missing or invalid values")
    if not np.isfinite(features[numeric].to_numpy(dtype=float)).all():
        raise SatellitePanelError("satellite table contains non-finite values")
    if (features["week_end"] <= features["week_start"]).any():
        raise SatellitePanelError("satellite week intervals are not ordered")
    if features.duplicated(["state", "week_start", "week_end"]).any():
        raise SatellitePanelError("satellite table contains duplicate state-week rows")

    features["satellite_availability_time"] = features["week_end"] + pd.Timedelta(
        days=1, hours=12
    )
    features["satellite_availability_time"] = features[
        "satellite_availability_time"
    ].astype("datetime64[ns, UTC]")
    aggregated = (
        features.groupby("satellite_availability_time", as_index=False)
        .agg(
            satellite_week_start=("week_start", "min"),
            satellite_week_end=("week_end", "max"),
            satellite_ndvi_mean=("ndvi", "mean"),
            satellite_evi_mean=("evi", "mean"),
            satellite_ndwi_mean=("ndwi", "mean"),
            satellite_red_edge_ndvi_mean=("red_edge_ndvi", "mean"),
            satellite_scene_count=("scene_count", "sum"),
            satellite_valid_pixel_count=("valid_pixel_count", "sum"),
            satellite_state_count=("state", "nunique"),
        )
        .sort_values("satellite_availability_time")
    )
    result = panel.copy()
    result["feature_cutoff"] = pd.to_datetime(
        result["feature_cutoff"], utc=True, errors="coerce"
    ).astype("datetime64[ns, UTC]")
    result["availability_time"] = pd.to_datetime(
        result["availability_time"], utc=True, errors="coerce"
    )
    if result[["feature_cutoff", "availability_time"]].isna().any().any():
        raise SatellitePanelError("panel contains invalid timing values")
    result = pd.merge_asof(
        result.sort_values("feature_cutoff"),
        aggregated,
        left_on="feature_cutoff",
        right_on="satellite_availability_time",
        direction="backward",
        tolerance=pd.Timedelta(days=maximum_staleness_days),
    )
    stale = (
        result["satellite_week_end"].notna()
        & (
            result["feature_cutoff"] - result["satellite_week_end"]
            > pd.Timedelta(days=maximum_staleness_days)
        )
    )
    satellite_columns = [
        column for column in result.columns if column.startswith("satellite_")
    ]
    result.loc[stale, satellite_columns] = np.nan
    has_satellite = result["satellite_availability_time"].notna()
    result.loc[has_satellite, "availability_time"] = result.loc[
        has_satellite, ["availability_time", "satellite_availability_time"]
    ].max(axis=1)
    if {"target_start", "target_end"}.issubset(result.columns):
        try:
            assert_leakage_safe(result)
        except LeakageError as error:
            raise SatellitePanelError(
                f"satellite panel leakage validation failed: {error}"
            ) from error
    return result.reset_index(drop=True)
