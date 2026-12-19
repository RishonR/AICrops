"""Tests for validated USDA contract-ledger construction."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from aicrops.contract_ledger import ContractLedgerError, load_usda_contract_ledger


def _cache(root: Path, name: str, records: list[dict[str, object]]) -> None:
    directory = root / "finance" / name
    directory.mkdir(parents=True)
    payload = {"records": records}
    payload_path = directory / "payload.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "provider": "usda_mars_my_market_news_report_file",
                "payload_sha256": sha256(payload_path.read_bytes()).hexdigest(),
                "record_count": len(records),
                "schema_version": 2,
                "report_identity_verified": True,
                "request": {
                    "parameters": {
                        "report_date": records[0]["date"],
                        "report_slug": records[0]["report_slug"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_load_ledger_keeps_unique_identified_contract_days(tmp_path: Path) -> None:
    _cache(
        tmp_path,
        "a",
        [
            {
                "date": "2024-06-25",
                "contract": "ZCN24",
                "settlement_cents_per_bushel": 425.5,
                "report_slug": "2851",
            },
            {
                "date": "2024-06-25",
                "contract": "ZCZ24",
                "settlement_cents_per_bushel": 443.0,
                "report_slug": "2851",
            },
        ],
    )
    ledger = load_usda_contract_ledger(tmp_path)
    assert list(ledger["contract"]) == ["ZCN24", "ZCZ24"]
    assert ledger["settlement_cents_per_bushel"].tolist() == [425.5, 443.0]


def test_load_ledger_rejects_conflicting_duplicate_contract_days(tmp_path: Path) -> None:
    row = {
        "date": "2024-06-25",
        "contract": "ZCN24",
        "settlement_cents_per_bushel": 425.5,
        "report_slug": "2851",
    }
    _cache(tmp_path, "a", [row])
    _cache(tmp_path, "b", [{**row, "settlement_cents_per_bushel": 426.0}])
    with pytest.raises(ContractLedgerError, match="conflicting"):
        load_usda_contract_ledger(tmp_path)


def test_load_ledger_rejects_checksum_or_request_identity_tampering(tmp_path: Path) -> None:
    row = {
        "date": "2024-06-25",
        "contract": "ZCN24",
        "settlement_cents_per_bushel": 425.5,
        "report_slug": "2851",
    }
    _cache(tmp_path, "a", [row])
    payload = tmp_path / "finance" / "a" / "payload.json"
    payload.write_text(
        json.dumps({"records": [{**row, "settlement_cents_per_bushel": 999.0}]}), encoding="utf-8"
    )
    with pytest.raises(ContractLedgerError, match="checksum"):
        load_usda_contract_ledger(tmp_path)
