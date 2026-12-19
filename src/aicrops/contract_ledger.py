"""Validated contract-level settlement ledger construction."""

from __future__ import annotations

import json
import math
import re
from hashlib import sha256
from pathlib import Path

import pandas as pd


class ContractLedgerError(ValueError):
    """Raised when source caches cannot form an unambiguous contract ledger."""


def load_usda_contract_ledger(cache_root: Path) -> pd.DataFrame:
    """Load direct-settlement caches and enforce one value per contract day."""
    rows: list[dict[str, object]] = []
    for payload_path in sorted(cache_root.glob("finance/*/payload.json")):
        metadata_path = payload_path.with_name("metadata.json")
        if not metadata_path.is_file():
            raise ContractLedgerError(f"missing metadata for {payload_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("provider") != "usda_mars_my_market_news_report_file":
            continue
        if (
            metadata.get("schema_version") != 2
            or metadata.get("report_identity_verified") is not True
        ):
            raise ContractLedgerError("source metadata schema version is invalid")
        expected_checksum = metadata.get("payload_sha256")
        if (
            not isinstance(expected_checksum, str)
            or sha256(payload_path.read_bytes()).hexdigest() != expected_checksum
        ):
            raise ContractLedgerError("source payload checksum mismatch")
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ContractLedgerError("source payload records are invalid")
        if any(not isinstance(record, dict) for record in records):
            raise ContractLedgerError("source payload contains non-object records")
        if metadata.get("record_count") != len(records):
            raise ContractLedgerError("source metadata record count is invalid")
        request = metadata.get("request")
        parameters = request.get("parameters") if isinstance(request, dict) else None
        if not isinstance(parameters, dict):
            raise ContractLedgerError("source request identity is invalid")
        report_date = parameters.get("report_date")
        report_slug = parameters.get("report_slug")
        if any(
            record.get("date") != report_date or record.get("report_slug") != report_slug
            for record in records
        ):
            raise ContractLedgerError("source record identity does not match metadata request")
        rows.extend(records)
    if not rows:
        raise ContractLedgerError("no direct USDA futures-settlement records found")
    frame = pd.DataFrame(rows)
    required = {"date", "contract", "settlement_cents_per_bushel", "report_slug"}
    if missing := required.difference(frame.columns):
        raise ContractLedgerError(f"ledger records are missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    if frame["date"].isna().any():
        raise ContractLedgerError("ledger contains invalid dates")
    if (
        not frame["contract"]
        .map(
            lambda value: (
                isinstance(value, str) and re.fullmatch(r"ZC[HKNUZ]\d{2}", value) is not None
            )
        )
        .all()
    ):
        raise ContractLedgerError("ledger contains invalid Corn contract identities")
    values = pd.to_numeric(frame["settlement_cents_per_bushel"], errors="coerce")
    if values.isna().any() or not values.map(math.isfinite).all() or (values <= 0).any():
        raise ContractLedgerError("ledger settlements must be finite and positive")
    frame["settlement_cents_per_bushel"] = values.astype(float)
    keys = ["date", "contract"]
    disagreements = frame.groupby(keys)["settlement_cents_per_bushel"].nunique()
    if (disagreements > 1).any():
        raise ContractLedgerError("ledger has conflicting duplicate contract-day settlements")
    return frame.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
