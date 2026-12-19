"""Bounded state-season Sentinel request contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


class SentinelFeatureError(ValueError):
    """Raised when Sentinel feature requests or responses are unsafe or invalid."""


_STATE_FIPS = {"19", "17", "31", "27"}


@dataclass(frozen=True)
class SentinelStateSeasonRequest:
    """One bounded state-season aggregate using a prior-year Corn mask."""

    state_fips: str
    season: int
    start: date
    end: date
    crop_mask_year: int
    scale_meters: int = 500
    cloud_percentage: int = 80
    max_pixels: int = 100_000_000

    def __post_init__(self) -> None:
        if self.state_fips not in _STATE_FIPS:
            raise SentinelFeatureError("state FIPS must be one of the configured four states")
        if self.start >= self.end or self.start.year != self.season or self.end.year != self.season:
            raise SentinelFeatureError("request dates must be ordered within the requested season")
        if (self.end - self.start).days > 366:
            raise SentinelFeatureError("Sentinel state-season request is limited to 366 days")
        if self.crop_mask_year >= self.season:
            raise SentinelFeatureError("Corn mask must come from a prior year")
        if not 100 <= self.scale_meters <= 2_000:
            raise SentinelFeatureError(
                "Sentinel aggregate scale must be between 100 and 2000 meters"
            )
        if not 0 <= self.cloud_percentage <= 100:
            raise SentinelFeatureError("cloud percentage must be between 0 and 100")
        if not 1 <= self.max_pixels <= 1_000_000_000:
            raise SentinelFeatureError("max_pixels exceeds the bounded request contract")


def normalize_weekly_feature_collection(
    payload: object, *, state_fips: str, mask_year: int
) -> pd.DataFrame:
    """Validate an Earth Engine FeatureCollection response into weekly rows."""
    if state_fips not in _STATE_FIPS:
        raise SentinelFeatureError("state FIPS must be one of the configured four states")
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), list):
        raise SentinelFeatureError("Earth Engine feature response is invalid")
    required = {
        "week_start",
        "week_end",
        "scene_count",
        "ndvi",
        "evi",
        "ndwi",
        "red_edge_ndvi",
        "valid_pixel_count",
    }
    rows: list[dict[str, Any]] = []
    for feature in payload["features"]:
        if not isinstance(feature, dict) or not isinstance(feature.get("properties"), dict):
            raise SentinelFeatureError("Earth Engine feature is missing properties")
        properties = dict(feature["properties"])
        missing = sorted(required.difference(properties))
        if missing:
            raise SentinelFeatureError(f"Earth Engine weekly feature is missing {missing}")
        properties["state_fips"] = state_fips
        properties["crop_mask_year"] = mask_year
        rows.append(properties)
    if not rows:
        raise SentinelFeatureError("Earth Engine response contains no weekly features")
    frame = pd.DataFrame(rows)
    frame["week_start"] = pd.to_datetime(frame["week_start"], utc=True, errors="coerce")
    frame["week_end"] = pd.to_datetime(frame["week_end"], utc=True, errors="coerce")
    numeric = [
        "scene_count",
        "ndvi",
        "evi",
        "ndwi",
        "red_edge_ndvi",
        "valid_pixel_count",
    ]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if frame[["week_start", "week_end", *numeric]].isna().any().any():
        raise SentinelFeatureError("Earth Engine weekly features contain missing values")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise SentinelFeatureError("Earth Engine weekly features contain non-finite values")
    if (frame["week_end"] <= frame["week_start"]).any():
        raise SentinelFeatureError("Earth Engine weekly feature dates are not ordered")
    if (frame[["scene_count", "valid_pixel_count"]] < 0).any().any():
        raise SentinelFeatureError("Earth Engine coverage counts cannot be negative")
    if frame["week_start"].duplicated().any():
        raise SentinelFeatureError("Earth Engine response contains duplicate weeks")
    return frame.sort_values("week_start").reset_index(drop=True)


def fetch_weekly_sentinel_features(request: SentinelStateSeasonRequest) -> pd.DataFrame:
    """Fetch weekly Corn-masked Sentinel index means for one state and season."""
    try:
        import ee
    except ImportError as error:
        raise SentinelFeatureError(
            "Earth Engine support is unavailable; install the geospatial extra"
        ) from error
    try:
        ee.Initialize()
        state = (
            ee.FeatureCollection("TIGER/2018/States")
            .filter(ee.Filter.eq("STATEFP", request.state_fips))
            .geometry()
        )
        crop_mask = (
            ee.Image(f"USDA/NASS/CDL/{request.crop_mask_year}")
            .select("cropland")
            .eq(1)
        )
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(state)
            .filterDate(request.start.isoformat(), request.end.isoformat())
            .filter(
                ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", request.cloud_percentage)
            )
            .map(_ee_add_masked_indices)
        )
        feature_list: list[dict[str, Any]] = []
        server_features: list[Any] = []
        required = ["ndvi", "evi", "ndwi", "red_edge_ndvi", "valid_pixel_count"]
        week_start = request.start
        while week_start < request.end:
            week_end = min(week_start.fromordinal(week_start.toordinal() + 7), request.end)
            weekly = collection.filterDate(week_start.isoformat(), week_end.isoformat())
            count = weekly.size()
            index_bands = ["ndvi", "evi", "ndwi", "red_edge_ndvi"]
            empty = ee.Image.constant([0, 0, 0, 0]).rename(index_bands).updateMask(ee.Image(0))
            composite = ee.Image(
                ee.Algorithms.If(
                    count.gt(0),
                    weekly.select(index_bands).median(),
                    empty,
                )
            ).updateMask(crop_mask)
            stats = composite.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=state,
                scale=request.scale_meters,
                maxPixels=request.max_pixels,
                bestEffort=False,
                tileScale=4,
            )
            valid_count = composite.select("ndvi").reduceRegion(
                reducer=ee.Reducer.count(),
                geometry=state,
                scale=request.scale_meters,
                maxPixels=request.max_pixels,
                bestEffort=False,
                tileScale=4,
            ).get("ndvi")
            feature = ee.Feature(
                None,
                stats.combine(
                    {
                        "week_start": week_start.isoformat(),
                        "week_end": week_end.isoformat(),
                        "scene_count": count,
                        "valid_pixel_count": valid_count,
                        "collection": "COPERNICUS/S2_SR_HARMONIZED",
                        "mask_policy": "prior_year_cdl_corn_class_1",
                    }
                ),
            )
            server_features.append(feature)
            week_start = week_end
        # Earth Engine limits concurrent aggregations. Evaluate bounded four-week
        # batches for every state rather than submitting one season-sized graph.
        for chunk_start in range(0, len(server_features), 4):
            chunk_payload = (
                ee.FeatureCollection(server_features[chunk_start : chunk_start + 4])
                .filter(ee.Filter.notNull(required))
                .getInfo()
            )
            feature_list.extend(chunk_payload.get("features", []))
        payload = {"features": feature_list}
    except Exception as error:
        raise SentinelFeatureError(
            f"Earth Engine Sentinel feature request failed: {error}"
        ) from error
    return normalize_weekly_feature_collection(
        payload,
        state_fips=request.state_fips,
        mask_year=request.crop_mask_year,
    )


def _ee_add_masked_indices(image: Any) -> Any:
    """Mask Sentinel quality classes and add scaled optical indices."""
    import ee

    scl = image.select("SCL")
    valid = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    scaled = image.select(["B2", "B4", "B5", "B8", "B11"]).multiply(0.0001)
    blue = scaled.select("B2")
    red = scaled.select("B4")
    red_edge = scaled.select("B5")
    nir = scaled.select("B8")
    swir = scaled.select("B11")
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
        .rename("evi")
    )
    ndwi = nir.subtract(swir).divide(nir.add(swir)).rename("ndwi")
    red_edge_ndvi = (
        nir.subtract(red_edge).divide(nir.add(red_edge)).rename("red_edge_ndvi")
    )
    return ee.Image.cat([ndvi, evi, ndwi, red_edge_ndvi]).updateMask(valid).copyProperties(
        image, ["system:time_start", "system:index"]
    )
