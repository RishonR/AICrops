"""Bounded USDA NASS Quick Stats adapter for crop-condition controls."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from ..environment import load_provider_environment
from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError


class NassCropProgressSource:
    """Fetch bounded NASS crop-condition values while preserving revision limitations."""

    _BASE_URL = "https://quickstats.nass.usda.gov/api/api_GET/"

    def __init__(
        self,
        api_key: str,
        cache_root: Path,
        transport: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self._api_key = api_key
        self._cache_root = cache_root
        self._transport = transport or _http_json

    @classmethod
    def from_local_environment(
        cls,
        cache_root: Path,
        *,
        env_file: Path = Path(".env"),
        environment: Mapping[str, str] | None = None,
        transport: Callable[[str], dict[str, Any]] | None = None,
    ) -> NassCropProgressSource:
        """Build the adapter from allowlisted local configuration without logging secrets."""
        api_key = load_provider_environment(env_file, environment).get("NASS_API_KEY", "")
        return cls(api_key, cache_root, transport)

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch and cache crop-condition records from a bounded Quick Stats request."""
        self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        artifact_path = directory / "payload.json"
        metadata_path = directory / "metadata.json"
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = _load_metadata(metadata_path)
            return SourceArtifact(
                SourceName.CROP_PROGRESS,
                artifact_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )
        records = _normalize_records(self._transport(self._build_url(request)), request)
        directory.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps({"records": records}, sort_keys=True, indent=2)
        artifact_path.write_text(payload_text + "\n", encoding="utf-8")
        availability_time = datetime.now(UTC)
        metadata = {
            "source": SourceName.CROP_PROGRESS.value,
            "provider": "usda_nass_quick_stats",
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": availability_time.isoformat(),
            "revision_policy": "provider_latest_unverified",
            "payload_sha256": sha256(payload_text.encode("utf-8")).hexdigest(),
            "schema_version": 1,
        }
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return SourceArtifact(
            SourceName.CROP_PROGRESS,
            artifact_path,
            metadata_path,
            request.cache_key,
            len(records),
            availability_time,
            False,
        )

    def _validate_request(self, request: SourceRequest) -> None:
        if not self._api_key.strip():
            raise SourceValidationError("USDA NASS API key is required")
        if request.source is not SourceName.CROP_PROGRESS:
            raise SourceValidationError("NASS adapter only accepts crop_progress requests")
        if request.end - request.start > timedelta(days=31):
            raise SourceValidationError("NASS request window must not exceed 31 days")
        for key in ("state_alpha", "year", "short_desc"):
            value = request.parameters.get(key)
            if not isinstance(value, str | int) or not str(value).strip():
                raise SourceValidationError(f"NASS request requires {key}")

    def _build_url(self, request: SourceRequest) -> str:
        query = {
            "key": self._api_key,
            "commodity_desc": "CORN",
            "state_alpha": str(request.parameters["state_alpha"]),
            "year": str(request.parameters["year"]),
            "short_desc": str(request.parameters["short_desc"]),
            "format": "JSON",
        }
        return f"{self._BASE_URL}?{urlencode(query)}"


def _normalize_records(
    document: dict[str, Any], request: SourceRequest
) -> list[dict[str, float | str]]:
    data = document.get("data")
    if not isinstance(data, list):
        raise SourceValidationError("NASS response is missing data records")
    records: list[dict[str, float | str]] = []
    for item in data:
        if not isinstance(item, dict):
            raise SourceValidationError("NASS data record must be an object")
        day = item.get("week_ending")
        state = item.get("state_alpha")
        raw_value = item.get("Value")
        if not isinstance(day, str) or not isinstance(state, str) or not isinstance(raw_value, str):
            raise SourceValidationError("NASS data record has invalid crop-condition fields")
        try:
            record_date = datetime.fromisoformat(day).replace(tzinfo=UTC)
            value = float(raw_value.replace(",", ""))
        except ValueError as error:
            raise SourceValidationError(
                "NASS data record has invalid date or numeric value"
            ) from error
        if request.start <= record_date < request.end:
            records.append({"date": day, "state": state, "value_pct": value})
    return records[: request.max_records]


def _http_json(url: str) -> dict[str, Any]:
    """Perform a small authenticated request without logging a credential-bearing URL."""
    try:
        with urlopen(url, timeout=20) as response:  # noqa: S310 - fixed official provider endpoint
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise SourceError("USDA NASS request failed") from error
    if not isinstance(payload, dict):
        raise SourceValidationError("NASS response root must be a JSON object")
    return payload


def _load_metadata(path: Path) -> dict[str, Any]:
    """Load existing cache metadata with a minimal type check."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise SourceValidationError("NASS cache metadata is invalid")
    return metadata
