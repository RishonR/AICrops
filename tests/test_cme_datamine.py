"""Mock-only tests for the official CME DataMine acquisition pipeline."""

from __future__ import annotations

import csv
import gzip
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import requests

from aicrops.sources.cme_datamine import (
    CmeAuthenticationError,
    CmeCredentials,
    CmeDataMineClient,
    CmeFile,
    CmeValidationError,
    OAuthTokenProvider,
    _summary,
    download_all,
    extract_corn_settlements,
    load_cme_configuration,
    load_cme_credentials,
    parse_filename_date,
    validate_collection,
    validate_raw_file,
)


class FakeResponse:
    def __init__(
        self,
        status: int = 200,
        *,
        document: Any = None,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status
        self._document = document
        self.content = content or (json.dumps(document).encode() if document is not None else b"")
        self.headers = headers or {}
        self.closed = False

    def json(self) -> Any:
        if self._document is None:
            raise requests.JSONDecodeError("bad", "", 0)
        return self._document

    def iter_content(self, chunk_size: int) -> Any:
        del chunk_size
        yield self.content

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(
        self, posts: list[FakeResponse], requests_: list[FakeResponse] | None = None
    ) -> None:
        self.posts = posts
        self.requests_ = requests_ or []
        self.post_calls: list[dict[str, Any]] = []
        self.request_calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.post_calls.append({"url": url, **kwargs})
        return self.posts.pop(0)

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.request_calls.append({"method": method, "url": url, **kwargs})
        return self.requests_.pop(0)


def _csv_payload(day: str = "2026-08-01", *, header: str | None = None) -> bytes:
    columns = header or (
        "Trade Date,Exchange Code,Product Code,Product Description,Product Type,"
        "Contract Year,Contract Month,Settlement,Total Volume,Open Interest"
    )
    return (columns + f"\n{day},CBOT,C,Corn,FUT,2026,12,4.25,100,200\n").encode()


def _item(day: date = date(2026, 8, 1)) -> CmeFile:
    return CmeFile(
        "fid-1",
        f"BASPLS_CBOT_{day:%Y%m%d}.csv",
        "BASPLS_CBOT",
        day,
        "https://example.test/download?fid=fid-1",
    )


def _client(session: FakeSession) -> CmeDataMineClient:
    return CmeDataMineClient(
        load_cme_configuration(
            Path("unused"),
            {
                "CME_API_ID": "client",
                "CME_API_PASSWORD": "secret",
                "CME_DATASET_CODE": "BASPLS_CBOT",
                "CME_OAUTH_TOKEN_URL": "https://example.test/token",
                "CME_LIST_API_URL": "https://example.test/api/list",
                "CME_DOWNLOAD_API_URL": "https://example.test/download",
            },
        ),
        session=session,
        max_attempts=3,
        sleep=lambda _: None,
    )


def test_load_credentials_uses_dotenv_and_environment_precedence(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "CME_API_ID=file-id\nCME_API_PASSWORD='file-password'\nCME_DATASET_CODE=BASPLS_CBOT\n",
        encoding="utf-8",
    )
    credentials = load_cme_credentials(env, {"CME_API_ID": "process-id"})
    assert credentials.api_id == "process-id"
    assert credentials.api_password == "file-password"
    assert "file-password" not in repr(credentials)


def test_load_credentials_rejects_missing_values(tmp_path: Path) -> None:
    with pytest.raises(CmeAuthenticationError, match="CME_API_ID, CME_API_PASSWORD"):
        load_cme_credentials(tmp_path / "missing", {})


def test_configured_list_url_is_the_exact_discovery_request_url(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    list_url = "https://datamine.new.cmegroup.com/api/list_entitlements_files"
    env.write_text(
        "\n".join(
            (
                "CME_API_ID=file-id",
                "CME_API_PASSWORD=file-password",
                "CME_OAUTH_TOKEN_URL=https://example.test/token",
                f"CME_LIST_API_URL={list_url}",
                "CME_DOWNLOAD_API_URL=https://example.test/download",
                "CME_DATASET_CODE=BASPLS_CBOT",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    configuration = load_cme_configuration(env, {})
    session = FakeSession(
        [FakeResponse(document={"access_token": "token", "expires_in": 300})],
        [FakeResponse(document={"files": [], "paging": {"next": None}})],
    )
    client = CmeDataMineClient(configuration, session=session, sleep=lambda _: None)  # type: ignore[arg-type]

    assert client.list_files() == []
    request = session.request_calls[0]
    assert request["url"] == list_url
    assert request["params"] == {"dataset_code": "BASPLS_CBOT", "limit": 1000, "offset": 0}
    assert request["headers"]["Authorization"] == "Bearer token"
    assert client.last_file_list_http_status == 200
    assert _summary([], configuration.credentials.dataset_code)["dataset_code"] == "BASPLS_CBOT"


def test_oauth_posts_client_credentials_without_basic_auth() -> None:
    session = FakeSession([FakeResponse(document={"access_token": "bearer", "expires_in": 300})])
    provider = OAuthTokenProvider(
        CmeCredentials("client", "secret"), session, "https://example.test/token"
    )  # type: ignore[arg-type]
    assert provider.get() == "bearer"
    call = session.post_calls[0]
    assert call["data"] == {
        "grant_type": "client_credentials",
        "client_id": "client",
        "client_secret": "secret",
    }
    assert "auth" not in call


def test_oauth_refreshes_expired_token_and_rejects_failed_authentication() -> None:
    now = [0.0]
    session = FakeSession(
        [
            FakeResponse(document={"access_token": "first", "expires_in": 31}),
            FakeResponse(document={"access_token": "second", "expires_in": 300}),
        ]
    )
    provider = OAuthTokenProvider(
        CmeCredentials("id", "pw"), session, "https://example.test/token", clock=lambda: now[0]
    )  # type: ignore[arg-type]
    assert provider.get() == "first"
    now[0] = 2
    assert provider.get() == "second"
    failed = OAuthTokenProvider(
        CmeCredentials("id", "pw"), FakeSession([FakeResponse(401)]), "https://example.test/token"
    )  # type: ignore[arg-type]
    with pytest.raises(CmeAuthenticationError, match="HTTP 401"):
        failed.get()


def test_paginated_discovery_filters_dataset_and_refreshes_after_401() -> None:
    pages = [
        FakeResponse(401),
        FakeResponse(
            document={
                "files": [
                    {
                        "fid": "1",
                        "filename": "BASPLS_CBOT_20260731.csv",
                        "dataset": "BASPLS_CBOT",
                        "url": "https://example.test/download?fid=1",
                    },
                    {
                        "fid": "x",
                        "filename": "OTHER_20260731.csv",
                        "dataset": "OTHER",
                        "url": "https://example.test/download?fid=x",
                    },
                ],
                "paging": {"next": "/api/list?page=2"},
            }
        ),
        FakeResponse(
            document={
                "files": [
                    {
                        "fid": "2",
                        "filename": "BASPLS_CBOT_20260801.csv",
                        "dataset": "BASPLS_CBOT",
                        "url": "https://example.test/download?fid=2",
                    },
                ],
                "paging": {"next": None},
            }
        ),
    ]
    session = FakeSession(
        [
            FakeResponse(document={"access_token": "one", "expires_in": 300}),
            FakeResponse(document={"access_token": "two", "expires_in": 300}),
        ],
        pages,
    )
    files = _client(session).list_files()
    assert [item.file_id for item in files] == ["1", "2"]
    assert _summary(files)["entitlement_visible_files"] == 2
    assert session.request_calls[1]["headers"]["Authorization"] == "Bearer two"


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("BASPLS_CBOT_20260801.csv", date(2026, 8, 1)),
        ("BASPLS_CBOT_08-01-2026.txt", date(2026, 8, 1)),
    ],
)
def test_filename_parsing(filename: str, expected: date) -> None:
    assert parse_filename_date(filename) == expected


def test_filename_parser_rejects_invalid_date() -> None:
    with pytest.raises(CmeValidationError, match="No valid date"):
        parse_filename_date("BASPLS_CBOT_20261340.csv")


def test_request_retries_rate_limit() -> None:
    session = FakeSession(
        [FakeResponse(document={"access_token": "token", "expires_in": 300})],
        [
            FakeResponse(429, headers={"Retry-After": "0"}),
            FakeResponse(document={"files": [], "paging": {"next": None}}),
        ],
    )
    assert _client(session).list_files() == []
    assert len(session.request_calls) == 2


def test_discovery_rejects_html_and_malformed_json() -> None:
    html = FakeSession(
        [FakeResponse(document={"access_token": "t", "expires_in": 300})],
        [FakeResponse(content=b"<html>login</html>", headers={"Content-Type": "text/html"})],
    )
    with pytest.raises(CmeValidationError, match="HTML"):
        _client(html).list_files()
    malformed = FakeSession(
        [FakeResponse(document={"access_token": "t", "expires_in": 300})],
        [FakeResponse(content=b"not json")],
    )
    with pytest.raises(CmeValidationError, match="malformed JSON"):
        _client(malformed).list_files()


def test_atomic_download_metadata_manifest_and_duplicate_skip(tmp_path: Path) -> None:
    payload = _csv_payload()
    session = FakeSession(
        [FakeResponse(document={"access_token": "token", "expires_in": 300})],
        [
            FakeResponse(
                content=payload,
                headers={"Content-Type": "text/csv", "Content-Length": str(len(payload))},
            )
        ],
    )
    raw, manifest = tmp_path / "raw", tmp_path / "manifest.csv"
    first = download_all(_client(session), [_item()], raw_root=raw, manifest_path=manifest)[0]
    assert first.status == "downloaded"
    assert first.local_path and first.local_path.read_bytes() == payload
    assert not list(first.local_path.parent.glob("*.part"))
    metadata = json.loads(
        first.local_path.with_name(first.local_path.name + ".metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["sha256"] == sha256(payload).hexdigest()
    assert metadata["raw_file_modified"] is False
    second = download_all(
        _client(FakeSession([])), [_item()], raw_root=raw, manifest_path=manifest
    )[0]
    assert second.status == "skipped_valid"
    with manifest.open(encoding="utf-8", newline="") as source:
        assert len(list(csv.DictReader(source))) == 1


def test_html_download_is_rejected_and_not_saved(tmp_path: Path) -> None:
    session = FakeSession(
        [FakeResponse(document={"access_token": "token", "expires_in": 300})],
        [FakeResponse(content=b"<html>login</html>", headers={"Content-Type": "text/html"})],
    )
    result = download_all(
        _client(session),
        [_item()],
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.csv",
    )[0]
    assert result.status == "failed"
    assert "HTML" in result.error
    assert not list((tmp_path / "raw").rglob("*.csv"))


def test_existing_corruption_is_flagged_not_overwritten(tmp_path: Path) -> None:
    raw, manifest = tmp_path / "raw", tmp_path / "manifest.csv"
    payload = _csv_payload()
    session = FakeSession(
        [FakeResponse(document={"access_token": "token", "expires_in": 300})],
        [FakeResponse(content=payload, headers={"Content-Type": "text/csv"})],
    )
    result = download_all(_client(session), [_item()], raw_root=raw, manifest_path=manifest)[0]
    assert result.local_path
    result.local_path.write_bytes(b"corrupted")
    corrupt = download_all(
        _client(FakeSession([])), [_item()], raw_root=raw, manifest_path=manifest
    )[0]
    assert corrupt.status == "failed"
    assert "checksum" in corrupt.error
    assert result.local_path.read_bytes() == b"corrupted"


def test_raw_validation_supports_gzip_and_rejects_malformed(tmp_path: Path) -> None:
    good = tmp_path / "BASPLS_CBOT_20260801.csv.gz"
    with gzip.open(good, "wb") as target:
        target.write(_csv_payload())
    assert validate_raw_file(good, expected_date=date(2026, 8, 1))["rows"] == 1
    bad = tmp_path / "BASPLS_CBOT_20260801.csv"
    bad.write_bytes(b"not,a,header\n")
    with pytest.raises(CmeValidationError, match="no data rows"):
        validate_raw_file(bad)


def _write_artifact(root: Path, payload: bytes, item: CmeFile) -> None:
    path = root / item.period_date.strftime("%Y/%m/%d") / item.filename
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    metadata = {
        "dataset_code": item.dataset_code,
        "dataset_name": "CBOT End of Market Summary - Basic Plus",
        "cme_file_id": item.file_id,
        "original_filename": item.filename,
        "period_or_settlement_date": item.period_date.isoformat(),
        "download_timestamp_utc": "2026-08-02T00:00:00+00:00",
        "api_endpoint": "https://example.test/download",
        "content_type": "text/csv",
        "byte_count": len(payload),
        "sha256": sha256(payload).hexdigest(),
        "downloader_version": "0.1.0",
        "local_path": path.as_posix(),
        "raw_file_modified": False,
        "git_commit": None,
    }
    path.with_name(path.name + ".metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_corn_extraction_separates_products_and_handles_schema_aliases(tmp_path: Path) -> None:
    header = (
        "Business Date,Venue,Symbol,Commodity Name,Instrument Type,Delivery Year,"
        "Delivery Month,Settle Price,Volume,Open Int"
    )
    payload = (
        header
        + "\n2026-08-01,XCBT,ZC,Corn,FUTURE,2026,December,4.25,100,200\n"
        + "2026-08-01,XCBT,S,Soybeans,FUTURE,2026,11,10.5,50,60\n"
    ).encode()
    raw, output = tmp_path / "raw", tmp_path / "corn.csv"
    _write_artifact(raw, payload, _item())
    summary = extract_corn_settlements(raw, output)
    assert summary["rows"] == 1
    assert summary["unique_contracts"] == 1
    with output.open(encoding="utf-8", newline="") as source:
        row = next(csv.DictReader(source))
    assert row["contract_id"] == "ZCZ26"
    assert row["settlement_price"] == "4.25"
    validation = validate_collection(raw)
    assert validation["errors"] == []
    assert validation["schema_count"] == 1


def test_extraction_detects_duplicate_contract_dates(tmp_path: Path) -> None:
    payload = _csv_payload() + _csv_payload().split(b"\n", 1)[1]
    raw = tmp_path / "raw"
    _write_artifact(raw, payload, _item())
    with pytest.raises(CmeValidationError, match="Duplicate"):
        extract_corn_settlements(raw, tmp_path / "corn.csv")
