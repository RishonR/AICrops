"""Bounded Open-Meteo archive adapter for normalized daily weather controls."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError


class OpenMeteoWeatherSource:
    """Fetch a bounded daily temperature/precipitation payload and retain provenance."""

    _BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

    def __init__(
        self,
        cache_root: Path,
        transport: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self._cache_root = cache_root
        self._transport = transport or _http_json

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch normalized daily weather records for a single bounded point request."""
        self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        artifact_path = directory / "payload.json"
        metadata_path = directory / "metadata.json"
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = _load_metadata(metadata_path)
            return SourceArtifact(
                SourceName.WEATHER,
                artifact_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )
        document = self._transport(self._build_url(request))
        records = _normalize_daily(document, request.max_records)
        directory.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps({"records": records}, sort_keys=True, indent=2)
        artifact_path.write_text(payload_text + "\n", encoding="utf-8")
        availability_time = datetime.now(UTC)
        metadata = {
            "source": SourceName.WEATHER.value,
            "provider": "open_meteo_archive",
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": availability_time.isoformat(),
            "payload_sha256": sha256(payload_text.encode("utf-8")).hexdigest(),
            "schema_version": 1,
        }
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return SourceArtifact(
            SourceName.WEATHER,
            artifact_path,
            metadata_path,
            request.cache_key,
            len(records),
            availability_time,
            False,
        )

    def _validate_request(self, request: SourceRequest) -> None:
        if request.source is not SourceName.WEATHER:
            raise SourceValidationError("Open-Meteo adapter only accepts weather requests")
        if request.end - request.start > timedelta(days=31):
            raise SourceValidationError("Open-Meteo request window must not exceed 31 days")
        for key in ("latitude", "longitude"):
            value = request.parameters.get(key)
            if not isinstance(value, int | float):
                raise SourceValidationError(f"Open-Meteo request requires numeric {key}")
        latitude = float(request.parameters["latitude"])
        longitude = float(request.parameters["longitude"])
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise SourceValidationError("Open-Meteo coordinates are outside valid ranges")

    def _build_url(self, request: SourceRequest) -> str:
        query = {
            "latitude": str(request.parameters["latitude"]),
            "longitude": str(request.parameters["longitude"]),
            "start_date": request.start.date().isoformat(),
            "end_date": (request.end - timedelta(days=1)).date().isoformat(),
            "daily": "temperature_2m_max,precipitation_sum",
            "timezone": "UTC",
        }
        return f"{self._BASE_URL}?{urlencode(query)}"


def _http_json(url: str) -> dict[str, Any]:
    """Perform a small JSON request without retrying or logging sensitive URLs."""
    try:
        with urlopen(url, timeout=20) as response:  # noqa: S310 - fixed public provider endpoint
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise SourceError("Open-Meteo request failed") from error
    if not isinstance(payload, dict):
        raise SourceValidationError("Open-Meteo response root must be a JSON object")
    return payload


def _normalize_daily(document: dict[str, Any], max_records: int) -> list[dict[str, float | str]]:
    daily = document.get("daily")
    if not isinstance(daily, dict):
        raise SourceValidationError("Open-Meteo response is missing daily weather data")
    dates = daily.get("time")
    tmax = daily.get("temperature_2m_max")
    precip = daily.get("precipitation_sum")
    if not all(isinstance(values, list) for values in (dates, tmax, precip)):
        raise SourceValidationError("Open-Meteo daily weather data has invalid columns")
    if not isinstance(dates, list) or not isinstance(tmax, list) or not isinstance(precip, list):
        raise AssertionError("validated Open-Meteo daily columns must be lists")
    if len(dates) != len(tmax) or len(dates) != len(precip):
        raise SourceValidationError("Open-Meteo daily weather columns have inconsistent lengths")
    records: list[dict[str, float | str]] = []
    for day, temperature, rainfall in zip(dates, tmax, precip, strict=True):
        if not isinstance(day, str) or not isinstance(temperature, int | float) or not isinstance(
            rainfall, int | float
        ):
            raise SourceValidationError("Open-Meteo daily weather values have invalid types")
        records.append({"date": day, "tmax_c": float(temperature), "precip_mm": float(rainfall)})
    return records[:max_records]


def _load_metadata(path: Path) -> dict[str, Any]:
    """Load a previously written metadata document with a minimal contract check."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise SourceValidationError("Open-Meteo cache metadata is invalid")
    return metadata
