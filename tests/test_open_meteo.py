"""TDD coverage for the bounded Open-Meteo weather adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.open_meteo import OpenMeteoWeatherSource


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.WEATHER,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 4, tzinfo=UTC),
        {"latitude": 42.0, "longitude": -93.6},
        2,
    )


def test_open_meteo_adapter_writes_normalized_bounded_weather_artifact(tmp_path: Path) -> None:
    def transport(_: str) -> dict[str, object]:
        return {
            "daily": {
                "time": ["2024-06-01", "2024-06-02", "2024-06-03"],
                "temperature_2m_max": [25.0, 26.0, 27.0],
                "precipitation_sum": [1.0, 0.0, 2.0],
            }
        }

    artifact = OpenMeteoWeatherSource(tmp_path / "cache", transport).fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    assert artifact.record_count == 2
    assert payload["records"][0] == {"date": "2024-06-01", "precip_mm": 1.0, "tmax_c": 25.0}
    assert metadata["provider"] == "open_meteo_archive"
    assert metadata["request"]["source"] == "weather"


def test_open_meteo_adapter_rejects_missing_coordinates_and_malformed_daily_payload(
    tmp_path: Path,
) -> None:
    bad_coordinates = SourceRequest(
        SourceName.WEATHER,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 2, tzinfo=UTC),
        {},
        1,
    )
    source = OpenMeteoWeatherSource(tmp_path / "cache", lambda _: {})
    with pytest.raises(SourceValidationError, match="latitude"):
        source.fetch(bad_coordinates)
    with pytest.raises(SourceValidationError, match="daily"):
        source.fetch(_request())
