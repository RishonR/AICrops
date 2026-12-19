"""TDD coverage for the bounded exploratory Stooq finance adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.stooq import StooqFinanceSource, _http_csv


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.FINANCE,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 4, tzinfo=UTC),
        {"symbol": "zc.f", "contract_label": "exploratory_continuous_corn"},
        2,
    )


def test_stooq_adapter_writes_bounded_exploratory_artifact(tmp_path: Path) -> None:
    csv_text = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-06-01,4,5,3,4.1,100\n"
        "2024-06-02,4,5,3,4.2,120\n"
    )
    artifact = StooqFinanceSource(tmp_path / "cache", lambda _: csv_text).fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    assert payload["records"][0] == {
        "contract": "exploratory_continuous_corn",
        "date": "2024-06-01",
        "settlement": 4.1,
        "symbol": "zc.f",
    }
    assert metadata["official_settlement"] is False
    assert metadata["provider"] == "stooq_exploratory"


def test_stooq_adapter_rejects_missing_symbol_and_malformed_csv(tmp_path: Path) -> None:
    bad_request = SourceRequest(
        SourceName.FINANCE,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 2, tzinfo=UTC),
        {},
        1,
    )
    source = StooqFinanceSource(tmp_path / "cache", lambda _: "invalid")
    with pytest.raises(SourceValidationError, match="symbol"):
        source.fetch(bad_request)
    with pytest.raises(SourceValidationError, match="header"):
        source.fetch(_request())


def test_stooq_transport_uses_identifying_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b"Date,Close\n"

    def fake_urlopen(request: object, timeout: int) -> Response:
        assert timeout == 20
        assert request.headers["User-agent"] == "AICrops/0.1 research-contact"  # type: ignore[attr-defined]
        return Response()

    monkeypatch.setattr("aicrops.sources.stooq.urlopen", fake_urlopen)
    assert _http_csv("https://example.invalid") == "Date,Close\n"
