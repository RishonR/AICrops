"""Bounded Earth Engine Sentinel metadata access.

This adapter intentionally returns scene metadata only. Image exports and large
reducers are out of scope for the free-budget Phase-8 smoke path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


class EarthEngineSampleError(ValueError):
    """Raised when an Earth Engine smoke request exceeds safety limits."""


@dataclass(frozen=True)
class SentinelMetadataRequest:
    """Small point-based Sentinel metadata request."""

    project: str
    longitude: float
    latitude: float
    start: date
    end: date
    max_scenes: int = 3
    cloud_percentage: int = 80

    def __post_init__(self) -> None:
        if not self.project.strip():
            raise EarthEngineSampleError("project is required")
        if not -180 <= self.longitude <= 180 or not -90 <= self.latitude <= 90:
            raise EarthEngineSampleError("longitude/latitude are outside valid ranges")
        if self.start >= self.end:
            raise EarthEngineSampleError("start must precede end")
        if (self.end - self.start).days > 31:
            raise EarthEngineSampleError("metadata smoke requests are limited to 31 days")
        if not 1 <= self.max_scenes <= 3:
            raise EarthEngineSampleError("max_scenes must be between 1 and 3")
        if not 0 <= self.cloud_percentage <= 100:
            raise EarthEngineSampleError("cloud_percentage must be between 0 and 100")


def fetch_sentinel_metadata(request: SentinelMetadataRequest) -> dict[str, Any]:
    """Fetch at most three public Sentinel scene metadata records."""
    try:
        import ee
    except ImportError as error:
        raise EarthEngineSampleError(
            "Install the geo extra before using Earth Engine: uv sync --extra dev --extra geo"
        ) from error

    ee.Initialize(project=request.project)
    point = ee.Geometry.Point([request.longitude, request.latitude])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(point)
        .filterDate(request.start.isoformat(), request.end.isoformat())
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", request.cloud_percentage))
        .limit(request.max_scenes)
    )
    records = collection.aggregate_array("system:index").getInfo()
    return {
        "source": "sentinel",
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "request": {
            "project": request.project,
            "longitude": request.longitude,
            "latitude": request.latitude,
            "start": request.start.isoformat(),
            "end": request.end.isoformat(),
            "max_scenes": request.max_scenes,
            "cloud_percentage": request.cloud_percentage,
        },
        "scene_ids": records,
        "scene_count": len(records),
        "data_kind": "live_metadata_smoke_test",
    }
