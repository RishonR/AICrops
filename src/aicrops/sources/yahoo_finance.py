"""Bounded Yahoo Finance continuous-futures fallback adapter.

Yahoo chart data are a development/research proxy, not verified official CME
settlements. Artifacts preserve that limitation and the provider-managed series
identity so they cannot be mistaken for contract-level CME data.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .base import (
    SourceArtifact,
    SourceError,
    SourceName,
    SourceRequest,
    SourceValidationError,
)

JsonDocument = Mapping[str, Any]
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class YahooFinanceSource:
    """Fetch bounded daily Yahoo close proxies with explicit scientific caveats."""

    _BASE_URL = "https://query2.finance.yahoo.com/v8/finance/chart"

    def __init__(
        self,
        cache_root: Path,
        transport: Callable[[str], JsonDocument] | None = None,
    ) -> None:
        self._cache_root = cache_root
        self._transport = transport or _http_json

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch and cache a bounded non-official continuous-futures proxy."""
        self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        artifact_path = directory / "payload.json"
        metadata_path = directory / "metadata.json"
        if artifact_path.is_file() != metadata_path.is_file():
            raise SourceValidationError("Yahoo cache is incomplete")
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = _load_metadata(metadata_path)
            _validate_cached_artifact(artifact_path, metadata, request)
            return SourceArtifact(
                SourceName.FINANCE,
                artifact_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )

        records, provider_metadata = _normalize_document(
            self._transport(self._build_url(request)), request
        )
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            directory.mkdir(exist_ok=False)
        except FileExistsError as error:
            raise SourceValidationError("Yahoo cache directory already exists") from error
        payload_text = json.dumps({"records": records}, sort_keys=True, indent=2)
        artifact_text = payload_text + "\n"
        artifact_path.write_text(artifact_text, encoding="utf-8")
        availability_time = datetime.now(UTC)
        metadata = {
            "source": SourceName.FINANCE.value,
            "provider": "yahoo_finance_chart_exploratory",
            "official_settlement": False,
            "price_field": "close_not_official_settlement",
            "series_policy": "provider_managed_continuous_contract_unverified",
            "contract_identity": "not_available_from_continuous_symbol",
            "revision_policy": "current_provider_response_unverified",
            "license_status": "provider_terms_require_independent_review",
            "request": request.canonical_payload(),
            "provider_metadata": provider_metadata,
            "price_unit_code": provider_metadata["currency"],
            "record_count": len(records),
            "availability_time": availability_time.isoformat(),
            "payload_sha256": sha256(artifact_path.read_bytes()).hexdigest(),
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
            raise SourceValidationError("Yahoo adapter only accepts finance requests")
        if request.end - request.start > timedelta(days=366):
            raise SourceValidationError("Yahoo request window must not exceed 366 days")
        for key in ("symbol", "series_label"):
            value = request.parameters.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SourceValidationError(f"Yahoo request requires {key}")

    def _build_url(self, request: SourceRequest) -> str:
        symbol = quote(str(request.parameters["symbol"]), safe="")
        query = urlencode(
            {
                "period1": int(request.start.timestamp()),
                "period2": int(request.end.timestamp()),
                "interval": "1d",
                "events": "history",
            }
        )
        return f"{self._BASE_URL}/{symbol}?{query}"


def _normalize_document(
    document: JsonDocument, request: SourceRequest
) -> tuple[list[dict[str, float | int | str]], dict[str, str]]:
    """Normalize Yahoo chart JSON without assigning close values settlement semantics."""
    try:
        chart = document["chart"]
        if not isinstance(chart, Mapping) or chart.get("error") is not None:
            raise SourceValidationError("Yahoo payload reports a provider error")
        results = chart["result"]
        if not isinstance(results, list) or len(results) != 1:
            raise SourceValidationError("Yahoo payload has invalid result data")
        result = results[0]
        if not isinstance(result, Mapping):
            raise SourceValidationError("Yahoo payload result is invalid")
        timestamps = result["timestamp"]
        indicators = result["indicators"]
        if not isinstance(indicators, Mapping):
            raise SourceValidationError("Yahoo payload indicators are invalid")
        quotes = indicators["quote"]
        if not isinstance(quotes, list) or len(quotes) != 1:
            raise SourceValidationError("Yahoo payload quote data are invalid")
        quote_data = quotes[0]
        if not isinstance(quote_data, Mapping):
            raise SourceValidationError("Yahoo payload quote record is invalid")
        closes = quote_data["close"]
        volumes = quote_data["volume"]
        meta = result["meta"]
    except (KeyError, IndexError, TypeError) as error:
        raise SourceValidationError("Yahoo payload structure is invalid") from error
    if not all(isinstance(values, list) for values in (timestamps, closes, volumes)):
        raise SourceValidationError("Yahoo payload contains invalid series arrays")
    if not len(timestamps) == len(closes) == len(volumes):
        raise SourceValidationError("Yahoo payload series arrays are misaligned")
    if any(
        not isinstance(timestamp, int) or isinstance(timestamp, bool)
        for timestamp in timestamps
    ):
        raise SourceValidationError("Yahoo payload has invalid timestamp")
    if any(left >= right for left, right in zip(timestamps, timestamps[1:], strict=False)):
        raise SourceValidationError("Yahoo timestamps must be strictly increasing")
    if not isinstance(meta, Mapping):
        raise SourceValidationError("Yahoo payload metadata is invalid")
    timezone_name = meta.get("exchangeTimezoneName")
    if not isinstance(timezone_name, str) or not timezone_name:
        raise SourceValidationError("Yahoo payload requires an exchange timezone")
    try:
        exchange_timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as error:
        raise SourceValidationError("Yahoo payload exchange timezone is invalid") from error

    symbol = str(request.parameters["symbol"])
    series = str(request.parameters["series_label"])
    if meta.get("symbol") != symbol:
        raise SourceValidationError("Yahoo payload symbol does not match the request")
    if meta.get("instrumentType") != "FUTURE":
        raise SourceValidationError("Yahoo payload instrument type is not FUTURE")
    if meta.get("dataGranularity") != "1d":
        raise SourceValidationError("Yahoo payload was not returned at daily granularity")
    if not isinstance(meta.get("currency"), str) or not meta["currency"]:
        raise SourceValidationError("Yahoo payload currency code is invalid")
    records: list[dict[str, float | int | str]] = []
    for timestamp, close, volume in zip(timestamps, closes, volumes, strict=True):
        if close is None:
            continue
        if not isinstance(close, (int, float)) or isinstance(close, bool):
            raise SourceValidationError("Yahoo payload has invalid close")
        if not math.isfinite(close) or close <= 0:
            raise SourceValidationError("Yahoo payload close must be finite and positive")
        if volume is not None and (not isinstance(volume, int) or isinstance(volume, bool)):
            raise SourceValidationError("Yahoo payload has invalid volume")
        if isinstance(volume, int) and volume < 0:
            raise SourceValidationError("Yahoo payload volume must be non-negative")
        instant = datetime.fromtimestamp(timestamp, UTC)
        if request.start <= instant < request.end:
            records.append(
                {
                    "date": instant.astimezone(exchange_timezone).date().isoformat(),
                    "close": float(close),
                    "volume": 0 if volume is None else volume,
                    "symbol": symbol,
                    "series": series,
                }
            )
    provider_metadata = {
        key: str(meta.get(key, ""))
        for key in (
            "symbol",
            "exchangeName",
            "instrumentType",
            "exchangeTimezoneName",
            "dataGranularity",
            "currency",
        )
    }
    _validate_normalized_records(records, request)
    return records[: request.max_records], provider_metadata


def _http_json(url: str) -> JsonDocument:
    """Perform one bounded public Yahoo chart request without logging its URL."""
    try:
        request = Request(url, headers={"User-Agent": "AICrops/0.1 research-contact"})
        with urlopen(request, timeout=20) as response:  # noqa: S310 - fixed provider endpoint
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(payload) > _MAX_RESPONSE_BYTES:
            raise SourceValidationError("Yahoo response exceeds the byte limit")
        document = json.loads(payload)
        if not isinstance(document, dict):
            raise SourceValidationError("Yahoo response is not a JSON object")
        return document
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise SourceError("Yahoo request failed") from error


def _load_metadata(path: Path) -> dict[str, Any]:
    """Load cached metadata with a bounded validation error surface."""
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError("Yahoo cache metadata is invalid") from error
    if not isinstance(metadata, dict):
        raise SourceValidationError("Yahoo cache metadata is invalid")
    return metadata


def _validate_cached_artifact(
    path: Path, metadata: Mapping[str, Any], request: SourceRequest
) -> None:
    required = {
        "source": SourceName.FINANCE.value,
        "provider": "yahoo_finance_chart_exploratory",
        "official_settlement": False,
        "price_field": "close_not_official_settlement",
        "series_policy": "provider_managed_continuous_contract_unverified",
        "schema_version": 1,
        "request": request.canonical_payload(),
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        raise SourceValidationError("Yahoo cache provenance does not match the request")
    provider_metadata = metadata.get("provider_metadata")
    cached_timezone = (
        provider_metadata.get("exchangeTimezoneName")
        if isinstance(provider_metadata, Mapping)
        else None
    )
    cached_currency = (
        provider_metadata.get("currency") if isinstance(provider_metadata, Mapping) else None
    )
    if (
        not isinstance(provider_metadata, Mapping)
        or provider_metadata.get("symbol") != request.parameters["symbol"]
        or provider_metadata.get("instrumentType") != "FUTURE"
        or provider_metadata.get("dataGranularity") != "1d"
        or not isinstance(cached_timezone, str)
        or not cached_timezone.strip()
        or not isinstance(cached_currency, str)
        or not cached_currency.strip()
        or metadata.get("price_unit_code") != cached_currency
    ):
        raise SourceValidationError("Yahoo cache provider metadata is invalid")
    try:
        ZoneInfo(cached_timezone)
    except ZoneInfoNotFoundError as error:
        raise SourceValidationError("Yahoo cache provider timezone is invalid") from error
    expected = metadata.get("payload_sha256")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise SourceValidationError("Yahoo cache checksum is invalid")
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise SourceValidationError("Yahoo cache checksum mismatch")
    record_count = metadata.get("record_count")
    if not isinstance(record_count, int) or isinstance(record_count, bool) or record_count < 0:
        raise SourceValidationError("Yahoo cache record count is invalid")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload["records"]
        availability = datetime.fromisoformat(str(metadata["availability_time"]))
    except (KeyError, TypeError, json.JSONDecodeError, ValueError) as error:
        raise SourceValidationError("Yahoo cache metadata is invalid") from error
    if not isinstance(records, list) or len(records) != record_count:
        raise SourceValidationError("Yahoo cache record count does not match payload")
    _validate_normalized_records(records, request)
    if availability.tzinfo is None or availability.utcoffset() is None:
        raise SourceValidationError("Yahoo cache availability time must be timezone-aware")


def _validate_normalized_records(records: list[Any], request: SourceRequest) -> None:
    expected_symbol = request.parameters["symbol"]
    expected_series = request.parameters["series_label"]
    previous_date: str | None = None
    for record in records:
        if not isinstance(record, Mapping):
            raise SourceValidationError("Yahoo cached record is invalid")
        date = record.get("date")
        close = record.get("close")
        volume = record.get("volume")
        if not isinstance(date, str):
            raise SourceValidationError("Yahoo cached record date is invalid")
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) is None:
                raise ValueError
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError as error:
            raise SourceValidationError("Yahoo cached record date is invalid") from error
        if previous_date is not None and date <= previous_date:
            raise SourceValidationError("Yahoo cached record dates must be strictly increasing")
        if (
            not isinstance(close, (int, float))
            or isinstance(close, bool)
            or not math.isfinite(close)
            or close <= 0
        ):
            raise SourceValidationError("Yahoo cached record close is invalid")
        if not isinstance(volume, int) or isinstance(volume, bool) or volume < 0:
            raise SourceValidationError("Yahoo cached record volume is invalid")
        if record.get("symbol") != expected_symbol or record.get("series") != expected_series:
            raise SourceValidationError("Yahoo cached record identity is invalid")
        previous_date = date
