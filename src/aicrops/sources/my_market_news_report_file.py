"""Bounded authenticated retrieval of direct USDA Corn futures settlement files."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..environment import load_provider_environment
from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError
from .my_market_news_futures import parse_corn_futures_settlements

_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class MyMarketNewsFuturesSettlementSource:
    """Fetch one historical USDA report file with direct Corn settlement values."""

    _BASE_URL = "https://marsapi.ams.usda.gov/services/v3.1/reports"

    def __init__(
        self, api_key: str, cache_root: Path, transport: Callable[[str, str], bytes] | None = None
    ) -> None:
        self._api_key = api_key
        self._cache_root = cache_root
        self._transport = transport or _http_bytes

    @classmethod
    def from_local_environment(
        cls,
        cache_root: Path,
        *,
        env_file: Path = Path(".env"),
        environment: Mapping[str, str] | None = None,
    ) -> MyMarketNewsFuturesSettlementSource:
        """Build from the local allowlisted key without exposing it."""
        key = load_provider_environment(env_file, environment).get("USDA_MARS_API_KEY", "")
        return cls(key, cache_root)

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Fetch, parse, and cache one direct-settlement report date."""
        report_date, slug = self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        payload_path, metadata_path = directory / "payload.json", directory / "metadata.json"
        if payload_path.is_file() != metadata_path.is_file():
            raise SourceValidationError("MyMarketNews futures cache is incomplete")
        if payload_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            required = {
                "provider": "usda_mars_my_market_news_report_file",
                "report_slug": slug,
                "report_identity_verified": True,
                "request": request.canonical_payload(),
                "schema_version": 2,
            }
            if any(metadata.get(key) != value for key, value in required.items()):
                raise SourceValidationError("MyMarketNews futures cache provenance mismatch")
            if sha256(payload_path.read_bytes()).hexdigest() != metadata.get("payload_sha256"):
                raise SourceValidationError("MyMarketNews futures cache checksum mismatch")
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            records = payload.get("records") if isinstance(payload, dict) else None
            if not isinstance(records, list) or len(records) != metadata.get("record_count"):
                raise SourceValidationError("MyMarketNews futures cache record count mismatch")
            return SourceArtifact(
                SourceName.FINANCE,
                payload_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(str(metadata["availability_time"])),
                True,
            )
        query = urlencode({"q": f"report_date={report_date.strftime('%m/%d/%Y')}"})
        content = self._transport(f"{self._BASE_URL}/{slug}/report?{query}", self._api_key)
        text = _extract_text(content)
        records = parse_corn_futures_settlements(text, report_date, slug)
        if len(records) > request.max_records:
            raise SourceValidationError("MyMarketNews futures result exceeds request record limit")
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        payload_path.write_text(
            json.dumps({"records": records}, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        availability = datetime.combine(report_date, datetime.min.time(), UTC) + timedelta(days=1)
        metadata = {
            "source": SourceName.FINANCE.value,
            "provider": "usda_mars_my_market_news_report_file",
            "report_slug": slug,
            "report_identity_verified": True,
            "price_field": "direct_futures_settlement_reported_in_usda_market_news",
            "official_settlement": False,
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": availability.isoformat(),
            "availability_policy": "conservative_next_utc_day_report_date_only",
            "payload_sha256": sha256(payload_path.read_bytes()).hexdigest(),
            "schema_version": 2,
        }
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return SourceArtifact(
            SourceName.FINANCE,
            payload_path,
            metadata_path,
            request.cache_key,
            len(records),
            availability,
            False,
        )

    def _validate_request(self, request: SourceRequest) -> tuple[date, str]:
        if not self._api_key.strip():
            raise SourceValidationError("USDA MARS API key is required")
        if request.source is not SourceName.FINANCE:
            raise SourceValidationError(
                "MyMarketNews futures adapter only accepts finance requests"
            )
        if request.end - request.start > timedelta(days=2):
            raise SourceValidationError("MyMarketNews futures request must cover one report date")
        slug = request.parameters.get("report_slug")
        if not isinstance(slug, str) or not slug.isdigit():
            raise SourceValidationError("MyMarketNews futures request requires numeric report_slug")
        raw_date = request.parameters.get("report_date")
        if not isinstance(raw_date, str):
            raise SourceValidationError("MyMarketNews futures request requires report_date")
        try:
            report_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
        except ValueError as error:
            raise SourceValidationError(
                "MyMarketNews futures report_date must use YYYY-MM-DD"
            ) from error
        if request.start.date() != report_date or request.end != request.start + timedelta(days=1):
            raise SourceValidationError(
                "MyMarketNews futures request bounds must exactly match report_date"
            )
        return report_date, slug


def _extract_text(content: bytes) -> str:
    if content.startswith(b"%PDF"):
        try:
            from pypdf import PdfReader

            return "\n".join(
                page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages
            )
        except Exception as error:  # pypdf has provider-document-specific error classes
            raise SourceValidationError("MyMarketNews PDF text extraction failed") from error
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252")


def _http_bytes(url: str, api_key: str) -> bytes:
    credentials = base64.b64encode(f"{api_key}:".encode()).decode()
    request = Request(
        url,
        headers={
            "Authorization": f"Basic {credentials}",
            "User-Agent": "AICrops/0.1 research-contact",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:  # noqa: S310 - fixed USDA endpoint
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except (HTTPError, URLError, TimeoutError) as error:
        raise SourceError("USDA MyMarketNews report-file request failed") from error
    if len(payload) > _MAX_RESPONSE_BYTES:
        raise SourceValidationError("MyMarketNews report file exceeds the byte limit")
    return bytes(payload)
