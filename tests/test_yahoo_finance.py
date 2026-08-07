"""TDD coverage for the bounded Yahoo Finance fallback adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pytest

from aicrops.sources import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.yahoo_finance import YahooFinanceSource


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.FINANCE,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 8, tzinfo=UTC),
        {"symbol": "ZC=F", "series_label": "provider_continuous_corn_proxy"},
        5,
    )


def _document() -> dict[str, object]:
    return {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "ZC=F",
                        "exchangeName": "CBT",
                        "instrumentType": "FUTURE",
                        "exchangeTimezoneName": "America/New_York",
                        "dataGranularity": "1d",
                        "currency": "USX",
                    },
                    "timestamp": [1717411800, 1717498200],
                    "indicators": {
                        "quote": [
                            {
                                "open": [446.0, 442.0],
                                "high": [448.0, 445.0],
                                "low": [438.0, 439.0],
                                "close": [442.25, 443.5],
                                "volume": [120000, 110000],
                            }
                        ],
                        "adjclose": [{"adjclose": [442.25, 443.5]}],
                    },
                }
            ],
            "error": None,
        }
    }


def test_yahoo_adapter_writes_bounded_nonofficial_close_artifact(tmp_path: Path) -> None:
    seen_url = ""

    def transport(url: str) -> dict[str, object]:
        nonlocal seen_url
        seen_url = url
        return _document()

    artifact = YahooFinanceSource(tmp_path / "cache", transport).fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))

    assert "%3DF" in seen_url
    assert seen_url.startswith("https://query2.finance.yahoo.com/")
    assert payload["records"][0] == {
        "close": 442.25,
        "date": "2024-06-03",
        "series": "provider_continuous_corn_proxy",
        "symbol": "ZC=F",
        "volume": 120000,
    }
    assert artifact.record_count == 2
    assert metadata["official_settlement"] is False
    assert metadata["price_field"] == "close_not_official_settlement"
    assert metadata["series_policy"] == "provider_managed_continuous_contract_unverified"
    assert metadata["provider"] == "yahoo_finance_chart_exploratory"
    assert metadata["provider_metadata"]["dataGranularity"] == "1d"
    assert metadata["provider_metadata"]["currency"] == "USX"
    assert metadata["payload_sha256"] == sha256(artifact.artifact_path.read_bytes()).hexdigest()

    artifact.artifact_path.write_text('{"records": []}\n', encoding="utf-8")
    with pytest.raises(SourceValidationError, match="checksum"):
        YahooFinanceSource(tmp_path / "cache", transport).fetch(_request())


def test_yahoo_cache_hit_revalidates_normalized_records(tmp_path: Path) -> None:
    source = YahooFinanceSource(tmp_path / "cache", lambda _: _document())
    artifact = source.fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    payload["records"][0]["close"] = float("nan")
    artifact.artifact_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    metadata["payload_sha256"] = sha256(artifact.artifact_path.read_bytes()).hexdigest()
    artifact.metadata_path.write_text(json.dumps(metadata) + "\n", encoding="utf-8")

    with pytest.raises(SourceValidationError, match="cached record"):
        source.fetch(_request())


def test_yahoo_cache_requires_canonical_dates_and_nonempty_units(tmp_path: Path) -> None:
    source = YahooFinanceSource(tmp_path / "cache", lambda _: _document())
    artifact = source.fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    payload["records"][0]["date"] = "2024-06-03T12:00:00"
    artifact.artifact_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    metadata["payload_sha256"] = sha256(artifact.artifact_path.read_bytes()).hexdigest()
    metadata["provider_metadata"]["exchangeTimezoneName"] = ""
    metadata["provider_metadata"]["currency"] = ""
    metadata["price_unit_code"] = ""
    artifact.metadata_path.write_text(json.dumps(metadata) + "\n", encoding="utf-8")

    with pytest.raises(SourceValidationError):
        source.fetch(_request())


def test_yahoo_adapter_rejects_invalid_request_and_payload(tmp_path: Path) -> None:
    source = YahooFinanceSource(tmp_path / "cache", lambda _: _document())
    missing = SourceRequest(
        SourceName.FINANCE,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 2, tzinfo=UTC),
        {},
        1,
    )
    with pytest.raises(SourceValidationError, match="symbol"):
        source.fetch(missing)

    malformed = YahooFinanceSource(tmp_path / "other", lambda _: {"chart": {"result": None}})
    with pytest.raises(SourceValidationError, match="payload"):
        malformed.fetch(_request())

    invalid_values = _document()
    result = invalid_values["chart"]["result"][0]  # type: ignore[index]
    result["indicators"]["quote"][0]["close"] = [float("nan"), 443.5]  # type: ignore[index]
    with pytest.raises(SourceValidationError, match="finite"):
        YahooFinanceSource(tmp_path / "invalid-values", lambda _: invalid_values).fetch(_request())

    wrong_symbol = _document()
    wrong_symbol["chart"]["result"][0]["meta"]["symbol"] = "ZS=F"  # type: ignore[index]
    with pytest.raises(SourceValidationError, match="symbol"):
        YahooFinanceSource(tmp_path / "wrong-symbol", lambda _: wrong_symbol).fetch(_request())

    duplicate = _document()
    duplicate["chart"]["result"][0]["timestamp"] = [1717411800, 1717411800]  # type: ignore[index]
    with pytest.raises(SourceValidationError, match="strictly increasing"):
        YahooFinanceSource(tmp_path / "duplicate", lambda _: duplicate).fetch(_request())


def test_yahoo_adapter_uses_reported_exchange_timezone_for_trade_date(tmp_path: Path) -> None:
    document = _document()
    result = document["chart"]["result"][0]  # type: ignore[index]
    result["timestamp"] = [1717462800]  # type: ignore[index]
    result["indicators"]["quote"][0]["close"] = [442.25]  # type: ignore[index]
    result["indicators"]["quote"][0]["volume"] = [120000]  # type: ignore[index]

    artifact = YahooFinanceSource(tmp_path / "cache", lambda _: document).fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))

    assert payload["records"][0]["date"] == "2024-06-03"
