"""Bounded offline adapter catalog for Phase-4 contract validation."""

from __future__ import annotations

from pathlib import Path

from .base import SourceName
from .fixtures import FixtureSource

_FIXTURE_FILENAMES: dict[SourceName, str] = {
    SourceName.BOUNDARIES: "boundaries.json",
    SourceName.CROP_MASK: "crop_mask.json",
    SourceName.SENTINEL: "sentinel.json",
    SourceName.WEATHER: "weather.json",
    SourceName.FINANCE: "finance.json",
    SourceName.CROP_PROGRESS: "crop_progress.json",
    SourceName.RELEASE_CALENDAR: "release_calendar.json",
}


def build_fixture_sources(fixture_root: Path, cache_root: Path) -> dict[SourceName, FixtureSource]:
    """Return bounded offline adapters for every Phase-4 source domain."""
    return {
        source: FixtureSource(source, fixture_root / filename, cache_root)
        for source, filename in _FIXTURE_FILENAMES.items()
    }
