"""Tests for the authenticated USDA MyMarketNews Corn adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.my_market_news import MyMarketNewsCornSource


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.FINANCE,
        datetime(2024, 6, 25, tzinfo=UTC),
        datetime(2024, 6, 26, tzinfo=UTC),
        {"report_slug": "AMS_3463", "report_date": "2024-06-25"},
        5,
    )


def _document() -> list[dict[str, object]]:
    header = {
        "slug_name": "AMS_3463",
        "report_date": "06/25/2024",
        "published_date": "06/25/2024 13:30:00",
    }
    rows = []
    for month, price, basis in (
        ("July (N)", 4.305, 5),
        ("September (U)", 4.15, -10),
        ("December (Z)", 4.30, 10),
    ):
        rows.append(
            {
                "commodity": "Corn",
                "price Min": price,
                "price Max": price + 0.01,
                "basis Min": basis,
                "basis Max": basis + 1,
                "basis Min Futures Month": month,
                "basis Max Futures Month": month,
                "price_unit": "$ Per Bushel",
                "basis_unit": "¢/Bu",
            }
        )
    return [
        {"reportSection": "Report Header", "results": [header]},
        {"reportSection": "Report Detail", "results": rows},
    ]


def test_mars_adapter_derives_identified_contract_settlements(tmp_path: Path) -> None:
    source = MyMarketNewsCornSource("secret", tmp_path / "cache", lambda _url, _key: _document())
    artifact = source.fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))

    assert [row["contract"] for row in payload["records"]] == ["ZCN24", "ZCU24", "ZCZ24"]
    assert [row["settlement"] for row in payload["records"]] == [4.255, 4.25, 4.2]
    assert metadata["provider"] == "usda_mars_my_market_news"
    assert metadata["official_settlement"] is False
    assert "secret" not in artifact.metadata_path.read_text(encoding="utf-8")


def test_mars_adapter_loads_local_key_and_rejects_inconsistent_quotes(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("USDA_MARS_API_KEY=local-only\n", encoding="utf-8")
    document = _document()
    detail = document[1]["results"]  # type: ignore[index]
    detail[0]["price Max"] = 5.0  # type: ignore[index]
    source = MyMarketNewsCornSource.from_local_environment(
        tmp_path / "cache", env_file=env, environment={}, transport=lambda _url, _key: document
    )
    with pytest.raises(SourceValidationError, match="disagree"):
        source.fetch(_request())
