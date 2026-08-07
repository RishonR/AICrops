"""Official CME DataMine OAuth acquisition and CBOT Corn settlement extraction."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import IO, Any, cast
from urllib.parse import parse_qsl, urljoin, urlparse

import requests
from dotenv import dotenv_values

DATASET_NAME = "CBOT End of Market Summary - Basic Plus"
DOWNLOADER_VERSION = "0.1.0"
DEFAULT_RAW_ROOT = Path("data/raw/cme/cbot_settlements")
DEFAULT_MANIFEST = Path("data/manifests/cme_cbot_settlements.csv")
DEFAULT_PROCESSED = Path("data/processed/cme/cbot_corn_settlements.csv")
_LOGGER = logging.getLogger(__name__)
_DATE_PATTERNS = (
    re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)"),
    re.compile(r"(?<!\d)([01]\d)[-_]([0-3]\d)[-_](20\d{2}|19\d{2})(?!\d)"),
)
_HTML_PREFIXES = (b"<!doctype html", b"<html", b"<head", b"<body")
_SUPPORTED_SUFFIXES = {".csv", ".txt", ".xml", ".gz", ".gzip", ".zip"}
_MANIFEST_FIELDS = (
    "date",
    "filename",
    "cme_file_id",
    "local_path",
    "size",
    "sha256",
    "download_status",
    "validation_status",
    "download_timestamp",
    "error_message",
)
_MONTH_CODES = {
    1: "F",
    2: "G",
    3: "H",
    4: "J",
    5: "K",
    6: "M",
    7: "N",
    8: "Q",
    9: "U",
    10: "V",
    11: "X",
    12: "Z",
}
_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        1,
    )
}
_ALIASES = {
    "trade_date": ("trade date", "business date", "settlement date", "date"),
    "exchange": ("exchange code", "exchange", "venue"),
    "product_code": ("product code", "product", "symbol", "commodity code"),
    "commodity": ("product description", "commodity name", "commodity", "description"),
    "product_type": ("product type", "instrument type", "security type"),
    "contract_month": ("contract month", "month", "delivery month"),
    "contract_year": ("contract year", "year", "delivery year"),
    "contract_id": ("contract identifier", "contract id", "instrument", "security id"),
    "settlement": ("settlement", "settle", "settlement price", "settle price"),
    "volume": ("total volume", "volume"),
    "open_interest": ("open interest", "openinterest", "open int"),
}


class CmeDataMineError(RuntimeError):
    """Base error with a sanitized message safe for logs and reports."""


class CmeAuthenticationError(CmeDataMineError):
    """OAuth authentication failed."""


class CmeEntitlementError(CmeDataMineError):
    """The API identity cannot list or download the requested dataset."""


class CmeValidationError(CmeDataMineError, ValueError):
    """A response or local raw artifact failed validation."""


@dataclass(frozen=True)
class CmeCredentials:
    """Local OAuth client credentials; repr is deliberately secret-free."""

    api_id: str
    api_password: str
    dataset_code: str = "BASPLS_CBOT"

    def __repr__(self) -> str:
        return (
            "CmeCredentials(api_id=<redacted>, api_password=<redacted>, "
            f"dataset_code={self.dataset_code!r})"
        )


@dataclass(frozen=True)
class CmeFile:
    """One entitlement-visible DataMine file."""

    file_id: str
    filename: str
    dataset_code: str
    period_date: date
    download_url: str
    downloadable: bool = True


@dataclass(frozen=True)
class CmeConfiguration:
    """Validated local CME API configuration without exposing credential values."""

    credentials: CmeCredentials
    oauth_token_url: str
    list_api_url: str
    download_api_url: str

    def public_endpoints(self) -> dict[str, str]:
        """Return safe-to-report endpoint configuration without credentials or tokens."""
        return {
            "oauth_token_url": self.oauth_token_url,
            "list_api_url": self.list_api_url,
            "download_api_url": self.download_api_url,
        }


@dataclass(frozen=True)
class DownloadResult:
    """Outcome for one entitlement-visible file."""

    file: CmeFile
    status: str
    validation_status: str
    local_path: Path | None = None
    byte_count: int = 0
    digest: str = ""
    timestamp: str = ""
    error: str = ""


def load_cme_credentials(
    env_file: Path = Path(".env"), environment: Mapping[str, str] | None = None
) -> CmeCredentials:
    """Load CME credentials with python-dotenv; explicit environment wins."""
    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    process = os.environ if environment is None else environment

    def value(key: str) -> str:
        explicit = process.get(key, "")
        candidate = explicit if explicit and explicit.strip() else file_values.get(key, "")
        return str(candidate or "").strip()

    missing = [key for key in ("CME_API_ID", "CME_API_PASSWORD") if not value(key)]
    if missing:
        raise CmeAuthenticationError(
            f"Missing required CME credential variable(s): {', '.join(missing)}"
        )
    return CmeCredentials(value("CME_API_ID"), value("CME_API_PASSWORD"), value("CME_DATASET_CODE"))


def load_cme_configuration(
    env_file: Path = Path(".env"), environment: Mapping[str, str] | None = None
) -> CmeConfiguration:
    """Load the complete CME API contract, failing closed on missing endpoints."""
    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    process = os.environ if environment is None else environment

    def value(key: str) -> str:
        explicit = process.get(key, "")
        candidate = explicit if explicit and explicit.strip() else file_values.get(key, "")
        return str(candidate or "").strip()

    required = (
        "CME_OAUTH_TOKEN_URL",
        "CME_LIST_API_URL",
        "CME_DOWNLOAD_API_URL",
        "CME_DATASET_CODE",
    )
    missing = [key for key in required if not value(key)]
    if missing:
        raise CmeAuthenticationError(
            f"Missing required CME API configuration variable(s): {', '.join(missing)}"
        )
    for key in required[:3]:
        parsed = urlparse(value(key))
        if parsed.scheme != "https" or not parsed.netloc:
            raise CmeValidationError(f"{key} must be an absolute HTTPS URL")
    return CmeConfiguration(
        credentials=load_cme_credentials(env_file, environment),
        oauth_token_url=value("CME_OAUTH_TOKEN_URL"),
        list_api_url=value("CME_LIST_API_URL"),
        download_api_url=value("CME_DOWNLOAD_API_URL"),
    )


class OAuthTokenProvider:
    """Acquire and refresh a CME OAuth client-credentials bearer token."""

    def __init__(
        self,
        credentials: CmeCredentials,
        session: requests.Session,
        token_url: str,
        timeout: tuple[float, float] = (10, 30),
        clock: Any = time.monotonic,
    ) -> None:
        self._credentials = credentials
        self._session = session
        self._token_url = token_url
        self._timeout = timeout
        self._clock = clock
        self._token = ""
        self._expires_at = 0.0

    def get(self, *, force_refresh: bool = False) -> str:
        """Return a valid token, refreshing at least 30 seconds before expiry."""
        if not force_refresh and self._token and self._clock() < self._expires_at - 30:
            return self._token
        try:
            response = self._session.post(
                self._token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self._credentials.api_id,
                    "client_secret": self._credentials.api_password,
                },
                headers={"Accept": "application/json"},
                timeout=self._timeout,
            )
        except requests.RequestException as error:
            raise CmeAuthenticationError(
                f"CME OAuth token request failed at {self._token_url}"
            ) from error
        if response.status_code != 200:
            raise CmeAuthenticationError(
                "CME OAuth token request failed with "
                f"HTTP {response.status_code} at {self._token_url}"
            )
        try:
            document = response.json()
            token = document["access_token"]
            expires = int(document.get("expires_in", 300))
        except (ValueError, KeyError, TypeError) as error:
            raise CmeAuthenticationError("CME OAuth token response was malformed") from error
        if not isinstance(token, str) or not token or expires <= 0:
            raise CmeAuthenticationError("CME OAuth token response was malformed")
        self._token = token
        self._expires_at = self._clock() + expires
        return token


class CmeDataMineClient:
    """Minimal official DataMine API client with OAuth and bounded retries."""

    def __init__(
        self,
        configuration: CmeConfiguration,
        *,
        session: requests.Session | None = None,
        max_attempts: int = 4,
        timeout: tuple[float, float] = (10, 120),
        sleep: Any = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.configuration = configuration
        self.credentials = configuration.credentials
        self.session = session or requests.Session()
        self.list_api_url = configuration.list_api_url
        self.download_api_url = configuration.download_api_url
        self.last_file_list_http_status: int | None = None
        self.max_attempts = max_attempts
        self.timeout = timeout
        self._sleep = sleep
        self._tokens = OAuthTokenProvider(
            configuration.credentials, self.session, configuration.oauth_token_url, timeout
        )

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        stream: bool = False,
    ) -> requests.Response:
        force_refresh = False
        for attempt in range(1, self.max_attempts + 1):
            token = self._tokens.get(force_refresh=force_refresh)
            force_refresh = False
            try:
                response = self.session.request(
                    method,
                    url,
                    params=params,
                    headers={"Authorization": f"Bearer {token}", "Accept": "*/*"},
                    timeout=self.timeout,
                    allow_redirects=True,
                    stream=stream,
                )
            except requests.RequestException as error:
                if attempt == self.max_attempts:
                    raise CmeDataMineError(
                        f"CME request failed at {_safe_endpoint(url)}"
                    ) from error
                self._sleep(2 ** (attempt - 1))
                continue
            if response.status_code == 401 and attempt < self.max_attempts:
                response.close()
                force_refresh = True
                continue
            if (
                response.status_code in {408, 425, 429, 500, 502, 503, 504}
                and attempt < self.max_attempts
            ):
                delay = _retry_delay(response, attempt)
                response.close()
                self._sleep(delay)
                continue
            return response
        raise AssertionError("request retry loop exhausted")

    def list_files(self, dataset_code: str | None = None, page_size: int = 1000) -> list[CmeFile]:
        """Enumerate every entitlement-visible file, following CME pagination."""
        dataset = dataset_code or self.credentials.dataset_code
        url = self.list_api_url
        params: dict[str, Any] | None = {
            "dataset_code": dataset,
            "limit": page_size,
            "offset": 0,
        }
        visible: dict[str, CmeFile] = {}
        while url:
            response = self._request("GET", url, params=params)
            self.last_file_list_http_status = response.status_code
            if response.status_code in {401, 403}:
                raise CmeEntitlementError(
                    "CME entitlement file-list failed with "
                    f"HTTP {response.status_code} at {_safe_endpoint(url)}"
                )
            if response.status_code != 200:
                raise CmeDataMineError(
                    "CME file-list failed with "
                    f"HTTP {response.status_code} at {_safe_endpoint(url)}"
                )
            if _looks_html(response.content, response.headers.get("Content-Type", "")):
                raise CmeValidationError("CME file-list returned HTML instead of JSON")
            try:
                document = response.json()
            except ValueError as error:
                raise CmeValidationError("CME file-list returned malformed JSON") from error
            rows, next_url = _catalog_page(document)
            for row in rows:
                item = _normalize_file(row, self.download_api_url)
                if item.dataset_code == dataset:
                    visible[item.file_id] = item
            url = urljoin(f"{self.list_api_url}/", next_url) if next_url else ""
            params = None
        return sorted(
            visible.values(), key=lambda item: (item.period_date, item.filename, item.file_id)
        )

    def download(self, item: CmeFile) -> requests.Response:
        """Open a streamed download response for one listed file."""
        parsed = urlparse(item.download_url)
        if parsed.scheme not in {"http", "https"}:
            raise CmeValidationError("CME download URL is invalid")
        params = dict(parse_qsl(parsed.query))
        url = parsed._replace(query="").geturl()
        response = self._request("GET", url, params=params, stream=True)
        if response.status_code in {401, 403, 404}:
            raise CmeEntitlementError(
                "CME file download failed with "
                f"HTTP {response.status_code} at {_safe_endpoint(url)}"
            )
        if response.status_code != 200:
            raise CmeDataMineError(
                "CME file download failed with "
                f"HTTP {response.status_code} at {_safe_endpoint(url)}"
            )
        return response


def parse_filename_date(filename: str) -> date:
    """Parse a validated calendar date from a CME filename."""
    for index, pattern in enumerate(_DATE_PATTERNS):
        match = pattern.search(filename)
        if not match:
            continue
        values = tuple(int(value) for value in match.groups())
        try:
            return (
                date(values[0], values[1], values[2])
                if index == 0
                else date(values[2], values[0], values[1])
            )
        except ValueError:
            continue
    raise CmeValidationError(f"No valid date found in CME filename {filename!r}")


def download_all(
    client: CmeDataMineClient,
    files: Sequence[CmeFile],
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> list[DownloadResult]:
    """Download all missing files without overwriting valid immutable artifacts."""
    results: list[DownloadResult] = []
    for item in files:
        destination = raw_root / item.period_date.strftime("%Y/%m/%d") / Path(item.filename).name
        metadata_path = destination.with_name(destination.name + ".metadata.json")
        try:
            if destination.exists():
                result = _validate_existing(item, destination, metadata_path)
            elif metadata_path.exists():
                raise CmeValidationError("metadata exists but raw file is missing")
            elif not item.downloadable:
                result = DownloadResult(item, "not_downloadable", "not_attempted")
            else:
                result = _download_one(client, item, destination, metadata_path)
        except CmeDataMineError as error:
            result = DownloadResult(item, "failed", "invalid", destination, error=str(error))
        results.append(result)
        update_manifest(manifest_path, result)
    return results


def _validate_existing(item: CmeFile, path: Path, metadata_path: Path) -> DownloadResult:
    if not metadata_path.is_file():
        raise CmeValidationError("raw file exists without metadata; refusing overwrite")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CmeValidationError("raw-file metadata is malformed") from error
    digest = _sha256_file(path)
    if metadata.get("sha256") != digest or metadata.get("byte_count") != path.stat().st_size:
        raise CmeValidationError("existing raw file checksum or size disagrees with metadata")
    if (
        metadata.get("cme_file_id") != item.file_id
        or metadata.get("original_filename") != item.filename
    ):
        raise CmeValidationError("existing raw file identity disagrees with metadata")
    validate_raw_file(path, expected_date=item.period_date)
    return DownloadResult(
        item,
        "skipped_valid",
        "valid",
        path,
        path.stat().st_size,
        digest,
        str(metadata.get("download_timestamp_utc", "")),
    )


def _download_one(
    client: CmeDataMineClient, item: CmeFile, destination: Path, metadata_path: Path
) -> DownloadResult:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = client.download(item)
    content_type = (
        response.headers.get("Content-Type", "application/octet-stream").split(";", 1)[0].strip()
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    digest = sha256()
    byte_count = 0
    prefix = bytearray()
    try:
        with temporary.open("wb") as target:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                if len(prefix) < 1024:
                    prefix.extend(chunk[: 1024 - len(prefix)])
                target.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)
        if byte_count <= 0:
            raise CmeValidationError("CME download was empty")
        if _looks_html(bytes(prefix), content_type):
            raise CmeValidationError("CME download returned an HTML login or error page")
        declared = response.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) != byte_count:
            raise CmeValidationError("CME download size differs from Content-Length")
        validate_raw_file(temporary, expected_date=item.period_date, filename=item.filename)
        os.replace(temporary, destination)
        timestamp = datetime.now(UTC).isoformat()
        metadata = {
            "dataset_code": item.dataset_code,
            "dataset_name": DATASET_NAME,
            "cme_file_id": item.file_id,
            "original_filename": item.filename,
            "period_or_settlement_date": item.period_date.isoformat(),
            "download_timestamp_utc": timestamp,
            "api_endpoint": _safe_endpoint(item.download_url),
            "content_type": content_type,
            "byte_count": byte_count,
            "sha256": digest.hexdigest(),
            "downloader_version": DOWNLOADER_VERSION,
            "local_path": destination.as_posix(),
            "raw_file_modified": False,
            "git_commit": _git_commit(),
        }
        _atomic_json(metadata_path, metadata)
        return DownloadResult(
            item, "downloaded", "valid", destination, byte_count, digest.hexdigest(), timestamp
        )
    finally:
        response.close()
        temporary.unlink(missing_ok=True)


def validate_raw_file(
    path: Path, *, expected_date: date | None = None, filename: str | None = None
) -> dict[str, Any]:
    """Validate content identity and readability without altering the file."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise CmeValidationError(f"Raw CME file is empty or missing: {path}")
    effective_name = filename or path.name
    if expected_date is not None and parse_filename_date(effective_name) != expected_date:
        raise CmeValidationError("CME filename date does not match metadata date")
    prefix = path.read_bytes()[:1024]
    if _looks_html(prefix, ""):
        raise CmeValidationError("Raw CME file contains HTML")
    suffix = _data_suffix(effective_name)
    if suffix not in _SUPPORTED_SUFFIXES:
        raise CmeValidationError(f"Unsupported CME raw file format: {suffix or '<none>'}")
    row_count, columns = _inspect_tabular(path, effective_name)
    if suffix != ".xml" and row_count <= 0:
        raise CmeValidationError("Raw CME market-data file has no data rows")
    return {"rows": row_count, "columns": columns, "format": suffix.lstrip(".")}


def validate_collection(raw_root: Path = DEFAULT_RAW_ROOT) -> dict[str, Any]:
    """Validate every metadata/raw pair and report dates, schemas, and gaps."""
    metadata_files = sorted(raw_root.rglob("*.metadata.json")) if raw_root.exists() else []
    findings: list[dict[str, Any]] = []
    schemas: dict[tuple[str, ...], list[str]] = {}
    dates: list[date] = []
    errors: list[str] = []
    for metadata_path in metadata_files:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            raw_path = metadata_path.with_name(metadata_path.name.removesuffix(".metadata.json"))
            period = date.fromisoformat(str(metadata["period_or_settlement_date"]))
            if (
                _sha256_file(raw_path) != metadata["sha256"]
                or raw_path.stat().st_size != metadata["byte_count"]
            ):
                raise CmeValidationError("checksum or byte count mismatch")
            inspection = validate_raw_file(raw_path, expected_date=period)
            schema = tuple(inspection["columns"])
            schemas.setdefault(schema, []).append(raw_path.as_posix())
            dates.append(period)
            findings.append({"path": raw_path.as_posix(), "date": period.isoformat(), **inspection})
        except (OSError, ValueError, KeyError, CmeDataMineError) as error:
            errors.append(f"{metadata_path.as_posix()}: {error}")
    unique_dates = sorted(set(dates))
    missing = _weekday_gaps(unique_dates)
    return {
        "files": len(findings),
        "errors": errors,
        "earliest_date": unique_dates[0].isoformat() if unique_dates else None,
        "latest_date": unique_dates[-1].isoformat() if unique_dates else None,
        "missing_weekdays": missing,
        "schema_count": len(schemas),
        "schemas": [
            {"columns": list(key), "file_count": len(value), "examples": value[:3]}
            for key, value in schemas.items()
        ],
        "findings": findings,
    }


def extract_corn_settlements(
    raw_root: Path = DEFAULT_RAW_ROOT, output_path: Path = DEFAULT_PROCESSED
) -> dict[str, Any]:
    """Extract a validated panel of individual standard CBOT Corn futures."""
    rows: list[dict[str, Any]] = []
    schemas: set[tuple[str, ...]] = set()
    for metadata_path in sorted(raw_root.rglob("*.metadata.json")) if raw_root.exists() else []:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_path = metadata_path.with_name(metadata_path.name.removesuffix(".metadata.json"))
        if _sha256_file(raw_path) != metadata.get("sha256"):
            raise CmeValidationError(f"Source checksum failed before extraction: {raw_path}")
        for source_row, columns in _read_tabular_rows(raw_path, str(metadata["original_filename"])):
            schemas.add(tuple(columns))
            normalized = {
                _canonical(column): value.strip()
                for column, value in source_row.items()
                if column is not None
            }
            extracted = _extract_corn_row(normalized, metadata)
            if extracted is not None:
                rows.append(extracted)
    keys: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    for row in rows:
        key = (row["settlement_date"], row["contract_id"])
        if key in keys:
            duplicates.append(key)
        keys.add(key)
    if duplicates:
        raise CmeValidationError(f"Duplicate Corn contract-date rows detected: {duplicates[:5]}")
    rows.sort(key=lambda row: (row["settlement_date"], row["contract_year"], row["contract_month"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "settlement_date",
        "product_code",
        "commodity_name",
        "contract_month",
        "contract_year",
        "contract_id",
        "settlement_price",
        "volume",
        "open_interest",
        "price_unit",
        "source_filename",
        "cme_file_id",
        "source_sha256",
    )
    _atomic_csv(output_path, fields, rows)
    return {
        "rows": len(rows),
        "unique_contracts": len({row["contract_id"] for row in rows}),
        "earliest_date": rows[0]["settlement_date"] if rows else None,
        "latest_date": rows[-1]["settlement_date"] if rows else None,
        "schema_count": len(schemas),
        "output": output_path.as_posix(),
        "price_unit": "USD per bushel (CME Basic Plus settlement field; no scaling applied)",
    }


def _extract_corn_row(row: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    def get(field: str) -> str:
        return next(
            (row[_canonical(alias)] for alias in _ALIASES[field] if row.get(_canonical(alias), "")),
            "",
        )

    exchange, code, commodity, product_type = (
        get("exchange").upper(),
        get("product_code").upper(),
        get("commodity"),
        get("product_type").upper(),
    )
    is_cbot = exchange in {"CBOT", "XCBT", "C", "01"} or "CBOT" in exchange
    is_corn = code in {"C", "ZC", "CORN"} or commodity.casefold() in {"corn", "corn futures"}
    is_future = not product_type or product_type in {"F", "FUT", "FUTURE", "FUTURES"}
    if not (is_cbot and is_corn and is_future):
        return None
    period = _parse_date_value(get("trade_date"))
    month = _parse_month(get("contract_month"))
    year = _parse_year(get("contract_year"))
    settlement = _parse_positive_float(get("settlement"), "settlement price")
    volume = _parse_nonnegative_int(get("volume"), "volume", allow_blank=True)
    open_interest = _parse_nonnegative_int(get("open_interest"), "open interest", allow_blank=True)
    supplied_id = get("contract_id")
    contract_id = supplied_id or f"ZC{_MONTH_CODES[month]}{year % 100:02d}"
    if period != date.fromisoformat(str(metadata["period_or_settlement_date"])):
        raise CmeValidationError("Row settlement date disagrees with source filename date")
    return {
        "settlement_date": period.isoformat(),
        "product_code": code,
        "commodity_name": commodity or "Corn",
        "contract_month": month,
        "contract_year": year,
        "contract_id": contract_id,
        "settlement_price": settlement,
        "volume": volume,
        "open_interest": open_interest,
        "price_unit": "USD_per_bushel",
        "source_filename": metadata["original_filename"],
        "cme_file_id": metadata["cme_file_id"],
        "source_sha256": metadata["sha256"],
    }


def update_manifest(path: Path, result: DownloadResult) -> None:
    """Atomically upsert one manifest row by CME file ID."""
    rows: dict[str, dict[str, Any]] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                rows[row["cme_file_id"]] = row
    rows[result.file.file_id] = {
        "date": result.file.period_date.isoformat(),
        "filename": result.file.filename,
        "cme_file_id": result.file.file_id,
        "local_path": result.local_path.as_posix() if result.local_path else "",
        "size": result.byte_count,
        "sha256": result.digest,
        "download_status": result.status,
        "validation_status": result.validation_status,
        "download_timestamp": result.timestamp,
        "error_message": result.error,
    }
    ordered = sorted(
        rows.values(),
        key=lambda row: (str(row["date"]), str(row["filename"]), str(row["cme_file_id"])),
    )
    _atomic_csv(path, _MANIFEST_FIELDS, ordered)


def _normalize_file(row: Mapping[str, Any], api_root: str) -> CmeFile:
    file_id = str(row.get("fid") or row.get("fileId") or row.get("id") or "").strip()
    filename = str(row.get("filename") or row.get("fileName") or row.get("name") or "").strip()
    dataset = str(
        row.get("dataset") or row.get("datasetCode") or row.get("dataset_code") or ""
    ).strip()
    download_url = str(
        row.get("url") or row.get("downloadUrl") or row.get("download_url") or ""
    ).strip()
    raw_date = row.get("date") or row.get("businessDate") or row.get("periodDate")
    if not file_id or not filename or not dataset:
        raise CmeValidationError("CME file-list row is missing file ID, filename, or dataset code")
    period = _parse_date_value(str(raw_date)) if raw_date else parse_filename_date(filename)
    if not download_url:
        download_url = f"{api_root}?fid={file_id}"
    downloadable = bool(row.get("downloadable", True)) and bool(download_url)
    return CmeFile(file_id, Path(filename).name, dataset, period, download_url, downloadable)


def _catalog_page(document: Any) -> tuple[list[Mapping[str, Any]], str]:
    if not isinstance(document, dict):
        raise CmeValidationError("CME file-list JSON root is invalid")
    rows = document.get("files") or document.get("items") or document.get("results") or []
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise CmeValidationError("CME file-list files collection is invalid")
    paging = document.get("paging") or document.get("pagination") or {}
    next_url = paging.get("next", "") if isinstance(paging, dict) else ""
    next_url = next_url or document.get("next", "")
    if next_url is not None and not isinstance(next_url, str):
        raise CmeValidationError("CME file-list next-page URL is invalid")
    return rows, next_url or ""


def _inspect_tabular(path: Path, filename: str) -> tuple[int, list[str]]:
    suffix = _data_suffix(filename)
    if suffix == ".xml":
        import xml.etree.ElementTree as element_tree

        try:
            root = element_tree.parse(path).getroot()
        except element_tree.ParseError as error:
            raise CmeValidationError("CME XML file is malformed") from error
        return len(list(root)), [root.tag]
    rows = iter(_read_tabular_rows(path, filename))
    try:
        first, columns = next(rows)
    except StopIteration:
        return 0, []
    count = 1 + sum(1 for _row, _columns in rows)
    return count, columns if first else columns


def _read_tabular_rows(path: Path, filename: str) -> Iterable[tuple[dict[str, str], list[str]]]:
    suffix = _data_suffix(filename)
    if suffix == ".xml":
        return iter(())
    binary: IO[bytes]
    closeables: list[Any] = []
    if suffix in {".gz", ".gzip"}:
        binary = cast(IO[bytes], gzip.open(path, "rb"))
        closeables.append(binary)
    elif suffix == ".zip":
        archive = zipfile.ZipFile(path)
        closeables.append(archive)
        members = [member for member in archive.namelist() if not member.endswith("/")]
        if len(members) != 1:
            archive.close()
            raise CmeValidationError("CME ZIP must contain exactly one data file")
        binary = archive.open(members[0])
        closeables.append(binary)
    else:
        binary = path.open("rb")
        closeables.append(binary)

    def generate() -> Iterable[tuple[dict[str, str], list[str]]]:
        try:
            text = io.TextIOWrapper(binary, encoding="utf-8-sig", errors="strict", newline="")
            sample = text.read(8192)
            text.seek(0)
            if _looks_html(sample.encode("utf-8"), ""):
                raise CmeValidationError("CME tabular payload contains HTML")
            delimiter = "|" if sample.count("|") > sample.count(",") else ","
            reader = csv.DictReader(text, delimiter=delimiter)
            columns = [str(column).strip() for column in (reader.fieldnames or [])]
            if len(columns) < 2:
                raise CmeValidationError("CME tabular payload has no recognizable header")
            for raw in reader:
                yield ({str(key): str(value or "") for key, value in raw.items()}, columns)
        except (
            UnicodeDecodeError,
            csv.Error,
            OSError,
            gzip.BadGzipFile,
            zipfile.BadZipFile,
        ) as error:
            raise CmeValidationError("CME tabular payload is malformed") from error
        finally:
            for resource in reversed(closeables):
                resource.close()

    return iter(generate())


def _data_suffix(filename: str) -> str:
    lowered = filename.casefold()
    return next(
        (
            suffix
            for suffix in (".gzip", ".gz", ".zip", ".csv", ".txt", ".xml")
            if lowered.endswith(suffix)
        ),
        Path(lowered).suffix,
    )


def _looks_html(payload: bytes, content_type: str) -> bool:
    stripped = payload.lstrip().lower()
    return "text/html" in content_type.casefold() or any(
        stripped.startswith(prefix) for prefix in _HTML_PREFIXES
    )


def _retry_delay(response: requests.Response, attempt: int) -> float:
    value = response.headers.get("Retry-After", "")
    try:
        return min(max(float(value), 0.0), 60.0)
    except ValueError:
        return float(2 ** (attempt - 1))


def _safe_endpoint(url: str) -> str:
    parsed = urlparse(url)
    return parsed._replace(query="", fragment="").geturl()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _canonical(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _parse_date_value(value: str) -> date:
    stripped = value.strip()
    for pattern in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(
                stripped[:10] if pattern != "%Y%m%d" else stripped[:8], pattern
            ).date()
        except ValueError:
            pass
    raise CmeValidationError(f"Invalid CME date value {value!r}")


def _parse_month(value: str) -> int:
    stripped = value.strip().casefold()
    if stripped in _MONTH_NAMES:
        return _MONTH_NAMES[stripped]
    if stripped.upper() in _MONTH_CODES.values():
        return next(month for month, code in _MONTH_CODES.items() if code == stripped.upper())
    try:
        month = int(float(stripped))
    except ValueError as error:
        raise CmeValidationError(f"Invalid contract month {value!r}") from error
    if month not in _MONTH_CODES:
        raise CmeValidationError(f"Invalid contract month {value!r}")
    return month


def _parse_year(value: str) -> int:
    try:
        year = int(float(value.strip()))
    except ValueError as error:
        raise CmeValidationError(f"Invalid contract year {value!r}") from error
    if year < 1900 or year > datetime.now(UTC).year + 30:
        raise CmeValidationError(f"Invalid contract year {value!r}")
    return year


def _parse_positive_float(value: str, label: str) -> float:
    try:
        number = float(value.replace(",", "").strip())
    except ValueError as error:
        raise CmeValidationError(f"Invalid {label} {value!r}") from error
    if not (number > 0 and number < 100_000):
        raise CmeValidationError(f"Invalid {label} {value!r}")
    return number


def _parse_nonnegative_int(value: str, label: str, *, allow_blank: bool) -> int | None:
    if not value.strip() and allow_blank:
        return None
    try:
        number = int(float(value.replace(",", "").strip()))
    except ValueError as error:
        raise CmeValidationError(f"Invalid {label} {value!r}") from error
    if number < 0:
        raise CmeValidationError(f"Invalid {label} {value!r}")
    return number


def _weekday_gaps(dates: Sequence[date]) -> list[str]:
    if len(dates) < 2:
        return []
    observed = set(dates)
    current, end = dates[0], dates[-1]
    missing: list[str] = []
    while current <= end:
        if current.weekday() < 5 and current not in observed:
            missing.append(current.isoformat())
        current += timedelta(days=1)
    return missing


def _summary(
    files: Sequence[CmeFile],
    dataset_code: str | None = None,
    file_list_http_status: int | None = None,
) -> dict[str, Any]:
    """Summarize discovery while retaining the requested dataset for empty entitlements."""
    dates = [item.period_date for item in files]
    return {
        "dataset_code": files[0].dataset_code if files else dataset_code,
        "dataset_name": DATASET_NAME,
        "file_list_http_status": file_list_http_status,
        "entitlement_visible_files": len(files),
        "downloadable_files": sum(item.downloadable for item in files),
        "earliest_accessible_date": min(dates).isoformat() if dates else None,
        "latest_accessible_date": max(dates).isoformat() if dates else None,
        "files": [
            {
                "date": item.period_date.isoformat(),
                "filename": item.filename,
                "cme_file_id": item.file_id,
                "downloadable": item.downloadable,
            }
            for item in files
        ],
    }


def _client_from_args(args: argparse.Namespace) -> CmeDataMineClient:
    configuration = load_cme_configuration(Path(args.env_file))
    return CmeDataMineClient(configuration)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CME DataMine acquisition CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-accessible-files")
    subparsers.add_parser("download-cbot-settlements")
    subparsers.add_parser("validate-raw")
    subparsers.add_parser("extract-corn")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-raw":
            print(json.dumps(validate_collection(), indent=2))
        elif args.command == "extract-corn":
            print(json.dumps(extract_corn_settlements(), indent=2))
        else:
            client = _client_from_args(args)
            print(json.dumps({"resolved_endpoints": client.configuration.public_endpoints()}))
            files = client.list_files()
            if args.command == "list-accessible-files":
                print(
                    json.dumps(
                        _summary(
                            files,
                            client.credentials.dataset_code,
                            client.last_file_list_http_status,
                        ),
                        indent=2,
                    )
                )
            else:
                results = download_all(client, files)
                print(
                    json.dumps(
                        {
                            **_summary(
                                files,
                                client.credentials.dataset_code,
                                client.last_file_list_http_status,
                            ),
                            "downloaded": sum(r.status == "downloaded" for r in results),
                            "skipped": sum(r.status == "skipped_valid" for r in results),
                            "failed": sum(r.status == "failed" for r in results),
                        },
                        indent=2,
                    )
                )
    except CmeDataMineError as error:
        _LOGGER.error("CME DataMine operation failed: %s", error)
        print(f"ERROR: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
