"""Authenticated USDA MyMarketNews adapter for implied Corn futures settlements.

MARS grain-bid details publish cash prices and signed basis values tied to an
explicit futures delivery month. Their difference reconstructs the report's
underlying settlement. The API does not expose a contract year, so the adapter
uses the first listed delivery month on or after the report month; this policy is
explicitly recorded and must be audited against report PDFs before publication.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..environment import load_provider_environment
from .base import SourceArtifact, SourceError, SourceName, SourceRequest, SourceValidationError

JsonDocument = dict[str, Any] | list[Any]
_MONTHS = {
    "March": (3, "H"),
    "May": (5, "K"),
    "July": (7, "N"),
    "September": (9, "U"),
    "December": (12, "Z"),
}
_MONTH_PATTERN = re.compile(r"^(March|May|July|September|December) \(([HKNUZ])\)$")
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class MyMarketNewsCornSource:
    """Fetch one bounded MARS grain report and derive contract-level settlements."""

    _BASE_URL = "https://marsapi.ams.usda.gov/services/v1.2/reports"

    def __init__(
        self,
        api_key: str,
        cache_root: Path,
        transport: Callable[[str, str], JsonDocument] | None = None,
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
        transport: Callable[[str, str], JsonDocument] | None = None,
    ) -> MyMarketNewsCornSource:
        """Load the personal key from the allowlisted local environment."""
        key = load_provider_environment(env_file, environment).get("USDA_MARS_API_KEY", "")
        return cls(key, cache_root, transport)

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Retrieve, validate, normalize, and cache one report date."""
        report_date, slug = self._validate_request(request)
        directory = self._cache_root / request.source.value / request.cache_key
        payload_path, metadata_path = directory / "payload.json", directory / "metadata.json"
        if payload_path.is_file() != metadata_path.is_file():
            raise SourceValidationError("MyMarketNews cache is incomplete")
        if payload_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if sha256(payload_path.read_bytes()).hexdigest() != metadata.get("payload_sha256"):
                raise SourceValidationError("MyMarketNews cache checksum mismatch")
            return SourceArtifact(
                SourceName.FINANCE,
                payload_path,
                metadata_path,
                request.cache_key,
                int(metadata["record_count"]),
                datetime.fromisoformat(metadata["availability_time"]),
                True,
            )

        query = urlencode(
            {"q": f"report_date={report_date.strftime('%m/%d/%Y')}", "allSections": "true"}
        )
        document = self._transport(f"{self._BASE_URL}/{slug}?{query}", self._api_key)
        records, published = normalize_corn_settlements(document, report_date, slug)
        if len(records) > request.max_records:
            raise SourceValidationError("MyMarketNews result exceeds the request record limit")
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        payload_path.write_text(
            json.dumps({"records": records}, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        metadata = {
            "source": SourceName.FINANCE.value,
            "provider": "usda_mars_my_market_news",
            "report_slug": slug,
            "official_settlement": False,
            "price_field": "settlement_implied_from_usda_cash_price_and_signed_basis",
            "contract_year_policy": "first_listed_month_on_or_after_report_month",
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": published.isoformat(),
            "payload_sha256": sha256(payload_path.read_bytes()).hexdigest(),
            "schema_version": 1,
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
            published,
            False,
        )

    def _validate_request(self, request: SourceRequest) -> tuple[date, str]:
        if not self._api_key.strip():
            raise SourceValidationError("USDA MARS API key is required")
        if request.source is not SourceName.FINANCE:
            raise SourceValidationError("MyMarketNews adapter only accepts finance requests")
        if request.end - request.start > timedelta(days=2):
            raise SourceValidationError("MyMarketNews request must cover one report date")
        slug = request.parameters.get("report_slug")
        if not isinstance(slug, str) or re.fullmatch(r"AMS_\d+", slug) is None:
            raise SourceValidationError("MyMarketNews request requires an AMS report slug")
        raw_date = request.parameters.get("report_date")
        if not isinstance(raw_date, str):
            raise SourceValidationError("MyMarketNews request requires report_date")
        try:
            report_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
        except ValueError as error:
            raise SourceValidationError("MyMarketNews report_date must use YYYY-MM-DD") from error
        if request.start.date() != report_date or request.end != request.start + timedelta(days=1):
            raise SourceValidationError(
                "MyMarketNews request bounds must exactly match report_date"
            )
        return report_date, slug


def normalize_corn_settlements(
    document: JsonDocument, report_date: date, slug: str
) -> tuple[list[dict[str, Any]], datetime]:
    """Derive one settlement per listed month from internally consistent bid rows."""
    sections = document if isinstance(document, list) else [document]
    header_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for section in sections:
        if not isinstance(section, dict) or not isinstance(section.get("results"), list):
            raise SourceValidationError("MyMarketNews response has invalid sections")
        if section.get("reportSection") == "Report Header":
            header_rows.extend(section["results"])
        elif section.get("reportSection") == "Report Detail":
            detail_rows.extend(section["results"])
    if len(header_rows) != 1:
        raise SourceValidationError("MyMarketNews response requires exactly one report header")
    header = header_rows[0]
    if header.get("slug_name") != slug or _parse_us_date(header.get("report_date")) != report_date:
        raise SourceValidationError("MyMarketNews report identity does not match the request")
    published = datetime.strptime(str(header.get("published_date")), "%m/%d/%Y %H:%M:%S").replace(
        tzinfo=UTC
    )

    implied: dict[str, list[float]] = defaultdict(list)
    for row in detail_rows:
        if not isinstance(row, dict) or str(row.get("commodity", "")).casefold() != "corn":
            continue
        if row.get("price_unit") != "$ Per Bushel" or row.get("basis_unit") != "¢/Bu":
            continue
        for side in ("Min", "Max"):
            month = row.get(f"basis {side} Futures Month")
            match = _MONTH_PATTERN.fullmatch(str(month))
            if match is None:
                continue
            price, basis = row.get(f"price {side}"), row.get(f"basis {side}")
            if not isinstance(price, int | float) or not isinstance(basis, int | float):
                continue
            settlement = float(price) - float(basis) / 100.0
            if math.isfinite(settlement) and settlement > 0:
                implied[match.group(1)].append(settlement)
    records: list[dict[str, Any]] = []
    for month_name, values in implied.items():
        center = median(values)
        if max(abs(value - center) for value in values) > 0.011:
            raise SourceValidationError(f"MyMarketNews implied {month_name} settlements disagree")
        month_number, month_code = _MONTHS[month_name]
        year = report_date.year if month_number >= report_date.month else report_date.year + 1
        records.append(
            {
                "date": report_date.isoformat(),
                "contract": f"ZC{month_code}{year % 100:02d}",
                "contract_month": month_number,
                "contract_year": year,
                "settlement": round(center, 6),
                "supporting_quotes": len(values),
                "report_slug": slug,
            }
        )
    if not records:
        raise SourceValidationError("MyMarketNews report has no derivable Corn settlements")
    return sorted(records, key=lambda row: (row["contract_year"], row["contract_month"])), published


def _parse_us_date(value: object) -> date:
    try:
        return datetime.strptime(str(value), "%m/%d/%Y").date()
    except ValueError as error:
        raise SourceValidationError("MyMarketNews report date is invalid") from error


def _http_json(url: str, api_key: str) -> JsonDocument:
    """Perform one bounded HTTPS Basic-auth request without logging credentials."""
    credentials = base64.b64encode(f"{api_key}:".encode()).decode()
    request = Request(
        url,
        headers={
            "Authorization": f"Basic {credentials}",
            "User-Agent": "AICrops/0.1 research-contact",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:  # noqa: S310 - fixed USDA endpoint
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except (HTTPError, URLError, TimeoutError) as error:
        raise SourceError("USDA MyMarketNews request failed") from error
    if len(payload) > _MAX_RESPONSE_BYTES:
        raise SourceValidationError("MyMarketNews response exceeds the byte limit")
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as error:
        raise SourceValidationError("MyMarketNews response is not valid JSON") from error
    if not isinstance(document, dict | list):
        raise SourceValidationError("MyMarketNews response root is invalid")
    return document
