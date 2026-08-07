"""Bounded public ESMIS adapter for archived NASS Crop Progress reports.

The ESMIS report archive publishes dated first-release NASS reports without a
Quick Stats credential.  Historical pages expose a release date but not a
verified intraday timestamp, so this adapter applies a deliberately conservative
availability policy: noon UTC on the day after the archived release date.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError


class EsmisCropProgressSource:
    """Fetch one bounded archived first-release Crop Progress report."""

    _BASE_URL = "https://esmis.nal.usda.gov/publication/crop-progress"
    _STATE_NAMES = {"IA": "Iowa", "IL": "Illinois", "MN": "Minnesota", "NE": "Nebraska"}

    def __init__(self, cache_root: Path, transport: Callable[[str], str] | None = None) -> None:
        self._cache_root = cache_root
        self._transport = transport or _http_text

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch, normalize, and cache one report's requested state values."""
        report_date, states = self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        artifact_path = directory / "payload.json"
        metadata_path = directory / "metadata.json"
        if artifact_path.is_file() != metadata_path.is_file():
            raise SourceValidationError("ESMIS cache is incomplete")
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = _load_metadata(metadata_path)
            _validate_cache(artifact_path, metadata, request)
            return SourceArtifact(
                SourceName.CROP_PROGRESS,
                artifact_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )

        release_url = f"{self._BASE_URL}/{report_date.isoformat()}"
        report_page = self._transport(release_url)
        text_path = _extract_text_path(report_page)
        report_text = self._transport(urljoin(self._BASE_URL, text_path))
        records, availability_time = _parse_report(report_text, states)
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            directory.mkdir(exist_ok=False)
        except FileExistsError as error:
            raise SourceValidationError("ESMIS cache directory already exists") from error
        artifact_path.write_text(
            json.dumps({"records": records}, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        metadata = {
            "source": SourceName.CROP_PROGRESS.value,
            "provider": "usda_esmis_crop_progress_archived_text",
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": availability_time.isoformat(),
            "availability_policy": "conservative_next_utc_day_date_only",
            "revision_policy": "first_release_archived_report",
            "payload_sha256": sha256(artifact_path.read_bytes()).hexdigest(),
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

    def _validate_request(self, request: SourceRequest) -> tuple[date, list[str]]:
        if request.source is not SourceName.CROP_PROGRESS:
            raise SourceValidationError("ESMIS adapter only accepts crop_progress requests")
        if request.end - request.start > timedelta(days=2):
            raise SourceValidationError("ESMIS request must cover one report date")
        if request.parameters.get("metric") != "corn_condition_good_excellent_pct":
            raise SourceValidationError(
                "ESMIS request requires corn condition good/excellent metric"
            )
        raw_date = request.parameters.get("report_date")
        if not isinstance(raw_date, str):
            raise SourceValidationError("ESMIS request requires ISO report_date")
        try:
            report_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
        except ValueError as error:
            raise SourceValidationError("ESMIS report_date must be ISO YYYY-MM-DD") from error
        raw_states = request.parameters.get("states")
        if not isinstance(raw_states, list) or not raw_states:
            raise SourceValidationError("ESMIS request requires a non-empty state list")
        if any(
            not isinstance(state, str) or state not in self._STATE_NAMES for state in raw_states
        ):
            raise SourceValidationError("ESMIS request contains unsupported state codes")
        if len(set(raw_states)) != len(raw_states):
            raise SourceValidationError("ESMIS request state codes must be unique")
        return report_date, list(raw_states)


def _extract_text_path(page: str) -> str:
    match = re.search(r'href=["\']([^"\']+\.txt)["\']', page, flags=re.IGNORECASE)
    if match is None:
        raise SourceValidationError("ESMIS release page has no TXT report link")
    return str(match.group(1))


def _parse_report(text: str, states: list[str]) -> tuple[list[dict[str, str | float]], datetime]:
    normalized = text.replace("\r", "")
    release_match = re.search(r"Released\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})", normalized)
    condition_match = re.search(
        r"Corn Condition - Selected States:\s*Week Ending\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})",
        normalized,
    )
    if release_match is None or condition_match is None:
        raise SourceValidationError("ESMIS report is missing release or Corn Condition dates")
    try:
        release_date = datetime.strptime(release_match.group(1), "%B %d, %Y").date()
        observation_date = datetime.strptime(condition_match.group(1), "%B %d, %Y").date()
    except ValueError as error:
        raise SourceValidationError("ESMIS report dates are invalid") from error
    availability_time = datetime.combine(release_date + timedelta(days=1), datetime.min.time(), UTC)
    availability_time += timedelta(hours=12)
    section = normalized[condition_match.end() :]
    requested = {state: EsmisCropProgressSource._STATE_NAMES[state] for state in states}
    values: dict[str, float] = {}
    pattern = re.compile(
        r"^(?P<name>[A-Za-z ]+?)\s*\.+:\s*"
        r"(?P<very_poor>-|\d+)\s+(?P<poor>-|\d+)\s+(?P<fair>-|\d+)\s+"
        r"(?P<good>-|\d+)\s+(?P<excellent>-|\d+)\s*$",
        flags=re.MULTILINE,
    )
    for match in pattern.finditer(section):
        name = match.group("name").strip()
        for state, expected_name in requested.items():
            if name == expected_name:
                value = _as_percent(match.group("good")) + _as_percent(match.group("excellent"))
                values[state] = float(value)
    missing = sorted(set(states).difference(values))
    if missing:
        raise SourceValidationError(f"ESMIS report is missing requested state values: {missing}")
    return (
        [
            {
                "date": observation_date.isoformat(),
                "state": state,
                "value_pct": values[state],
                "release_date": release_date.isoformat(),
                "availability_time": availability_time.isoformat(),
                "revision_status": "first_release",
            }
            for state in states
        ],
        availability_time,
    )


def _as_percent(value: str) -> int:
    return 0 if value == "-" else int(value)


def _http_text(url: str) -> str:
    try:
        request = Request(url, headers={"User-Agent": "AICrops/0.1 research-contact"})
        with urlopen(request, timeout=20) as response:  # noqa: S310 - fixed public USDA archive
            payload = response.read(2 * 1024 * 1024 + 1)
        if len(payload) > 2 * 1024 * 1024:
            raise SourceValidationError("ESMIS response exceeds the byte limit")
        return str(payload.decode("utf-8"))
    except (URLError, TimeoutError, UnicodeDecodeError) as error:
        raise SourceError("ESMIS Crop Progress request failed") from error


def _load_metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError("ESMIS cache metadata is invalid") from error
    if not isinstance(metadata, dict):
        raise SourceValidationError("ESMIS cache metadata is invalid")
    return metadata


def _validate_cache(path: Path, metadata: dict[str, Any], request: SourceRequest) -> None:
    required = {
        "source": SourceName.CROP_PROGRESS.value,
        "provider": "usda_esmis_crop_progress_archived_text",
        "request": request.canonical_payload(),
        "availability_policy": "conservative_next_utc_day_date_only",
        "revision_policy": "first_release_archived_report",
        "schema_version": 1,
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        raise SourceValidationError("ESMIS cache provenance does not match the request")
    expected = metadata.get("payload_sha256")
    if not isinstance(expected, str) or sha256(path.read_bytes()).hexdigest() != expected:
        raise SourceValidationError("ESMIS cache checksum mismatch")
