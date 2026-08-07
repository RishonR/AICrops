"""Bounded exploratory Stooq finance adapter.

This source is explicitly not an official CME settlement source and cannot be
used for research/financial claims without replacement by an authorized feed.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError


class StooqFinanceSource:
    """Fetch bounded exploratory daily close data with an explicit provenance warning."""

    _BASE_URL = "https://stooq.com/q/d/l/"

    def __init__(self, cache_root: Path, transport: Callable[[str], str] | None = None) -> None:
        self._cache_root = cache_root
        self._transport = transport or _http_csv

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch daily close values and label every resulting artifact exploratory."""
        self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        artifact_path = directory / "payload.json"
        metadata_path = directory / "metadata.json"
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = _load_metadata(metadata_path)
            return SourceArtifact(
                SourceName.FINANCE,
                artifact_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )
        records = _normalize_rows(self._transport(self._build_url(request)), request)
        directory.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps({"records": records}, sort_keys=True, indent=2)
        artifact_path.write_text(payload_text + "\n", encoding="utf-8")
        availability_time = datetime.now(UTC)
        metadata = {
            "source": SourceName.FINANCE.value,
            "provider": "stooq_exploratory",
            "official_settlement": False,
            "contract_policy": "exploratory_symbol_only_no_roll_policy",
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
            SourceName.FINANCE,
            artifact_path,
            metadata_path,
            request.cache_key,
            len(records),
            availability_time,
            False,
        )

    def _validate_request(self, request: SourceRequest) -> None:
        if request.source is not SourceName.FINANCE:
            raise SourceValidationError("Stooq adapter only accepts finance requests")
        if request.end - request.start > timedelta(days=31):
            raise SourceValidationError("Stooq request window must not exceed 31 days")
        for key in ("symbol", "contract_label"):
            value = request.parameters.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SourceValidationError(f"Stooq request requires {key}")

    def _build_url(self, request: SourceRequest) -> str:
        query = {
            "s": str(request.parameters["symbol"]),
            "i": "d",
            "d1": request.start.date().strftime("%Y%m%d"),
            "d2": (request.end - timedelta(days=1)).date().strftime("%Y%m%d"),
        }
        return f"{self._BASE_URL}?{urlencode(query)}"


def _normalize_rows(csv_text: str, request: SourceRequest) -> list[dict[str, float | str]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None or not {"Date", "Close"}.issubset(reader.fieldnames):
        raise SourceValidationError("Stooq CSV has invalid header")
    symbol = str(request.parameters["symbol"])
    contract = str(request.parameters["contract_label"])
    records: list[dict[str, float | str]] = []
    for row in reader:
        day = row.get("Date")
        close = row.get("Close")
        if not isinstance(day, str) or not isinstance(close, str):
            raise SourceValidationError("Stooq CSV has malformed data row")
        try:
            record_date = datetime.fromisoformat(day).replace(tzinfo=UTC)
            settlement = float(close)
        except ValueError as error:
            raise SourceValidationError("Stooq CSV has invalid date or close value") from error
        if request.start <= record_date < request.end:
            records.append(
                {"date": day, "settlement": settlement, "symbol": symbol, "contract": contract}
            )
    return records[: request.max_records]


def _http_csv(url: str) -> str:
    """Perform a small public CSV request without logging provider data or URLs."""
    try:
        request = Request(url, headers={"User-Agent": "AICrops/0.1 research-contact"})
        with urlopen(request, timeout=20) as response:  # noqa: S310 - fixed public provider endpoint
            payload = response.read()
        if not isinstance(payload, bytes):
            raise SourceError("Stooq response payload is not bytes")
        return payload.decode("utf-8")
    except (URLError, TimeoutError, UnicodeDecodeError) as error:
        raise SourceError("Stooq request failed") from error


def _load_metadata(path: Path) -> dict[str, Any]:
    """Load existing cache metadata with a minimal type check."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise SourceValidationError("Stooq cache metadata is invalid")
    return metadata
