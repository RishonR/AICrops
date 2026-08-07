"""Deterministic bounded request planning for multi-season research collection."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from typing import Any, Literal

from .research_config import ResearchConfig, ResearchConfigurationError


@dataclass(frozen=True)
class PlannedRequest:
    """One bounded provider request planned before network execution."""

    source: Literal["finance", "weather"]
    start: datetime
    end: datetime
    parameters: Mapping[str, str | float]
    max_records: int


@dataclass(frozen=True)
class PlannedCropRelease:
    """A weekly crop report with Monday and holiday-shift Tuesday candidates."""

    season: int
    week_ending: date
    candidate_release_dates: tuple[date, date]


@dataclass(frozen=True)
class CollectionPlan:
    """Complete deterministic request inventory for the configured seasons."""

    seasons: tuple[int, ...]
    finance: tuple[PlannedRequest, ...]
    weather: tuple[PlannedRequest, ...]
    crop_progress: tuple[PlannedCropRelease, ...]
    identity_sha256: str


def plan_research_collection(
    config: ResearchConfig,
    weather_points: Mapping[str, tuple[float, float]],
) -> CollectionPlan:
    """Plan bounded requests without creating directories or contacting providers."""
    _validate_weather_points(config, weather_points)
    finance: list[PlannedRequest] = []
    weather: list[PlannedRequest] = []
    crop: list[PlannedCropRelease] = []
    for season in config.study.seasons:
        growing_start = datetime(season, 3, 15, tzinfo=UTC)
        growing_end = datetime(season, 11, 16, tzinfo=UTC)
        finance.append(
            PlannedRequest(
                "finance",
                growing_start,
                growing_end,
                {
                    "symbol": config.target.symbol,
                    "series_label": "provider_continuous_corn_proxy",
                },
                246,
            )
        )
        for state in config.study.states:
            latitude, longitude = weather_points[state]
            window_start = growing_start
            while window_start < growing_end:
                window_end = min(window_start + timedelta(days=31), growing_end)
                weather.append(
                    PlannedRequest(
                        "weather",
                        window_start,
                        window_end,
                        {"state": state, "latitude": latitude, "longitude": longitude},
                        (window_end - window_start).days,
                    )
                )
                window_start = window_end
        crop.extend(_crop_release_candidates(season))
    provisional = {
        "seasons": list(config.study.seasons),
        "finance": [_serializable_request(item) for item in finance],
        "weather": [_serializable_request(item) for item in weather],
        "crop_progress": [_serializable_crop(item) for item in crop],
    }
    identity = sha256(
        json.dumps(provisional, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return CollectionPlan(
        config.study.seasons,
        tuple(finance),
        tuple(weather),
        tuple(crop),
        identity,
    )


def _crop_release_candidates(season: int) -> list[PlannedCropRelease]:
    first_day = date(season, 4, 1)
    last_day = date(season, 11, 30)
    first_monday = first_day + timedelta(days=(7 - first_day.weekday()) % 7)
    releases: list[PlannedCropRelease] = []
    release_date = first_monday
    while release_date <= last_day:
        releases.append(
            PlannedCropRelease(
                season,
                release_date - timedelta(days=1),
                (release_date, release_date + timedelta(days=1)),
            )
        )
        release_date += timedelta(days=7)
    return releases


def _validate_weather_points(
    config: ResearchConfig, points: Mapping[str, tuple[float, float]]
) -> None:
    if set(points) != set(config.study.states):
        raise ResearchConfigurationError(
            "weather points must identify every configured state exactly"
        )
    for state, coordinates in points.items():
        if not isinstance(coordinates, tuple) or len(coordinates) != 2:
            raise ResearchConfigurationError(f"weather point for {state} must be a coordinate pair")
        latitude, longitude = coordinates
        if (
            isinstance(latitude, bool)
            or not isinstance(latitude, int | float)
            or isinstance(longitude, bool)
            or not isinstance(longitude, int | float)
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            raise ResearchConfigurationError(f"weather point for {state} is invalid")


def _serializable_request(request: PlannedRequest) -> dict[str, Any]:
    document = asdict(request)
    document["start"] = request.start.isoformat()
    document["end"] = request.end.isoformat()
    return document


def _serializable_crop(release: PlannedCropRelease) -> dict[str, Any]:
    return {
        "season": release.season,
        "week_ending": release.week_ending.isoformat(),
        "candidate_release_dates": [item.isoformat() for item in release.candidate_release_dates],
    }
