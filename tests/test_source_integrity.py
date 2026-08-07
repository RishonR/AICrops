"""Tests for provider cache integrity helpers."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from aicrops.source_integrity import (
    integrity_reports_match,
    payload_checksum_matches,
    record_count,
)


def test_record_count_accepts_versioned_record_envelope() -> None:
    assert record_count({"records": [{"value": 1}, {"value": 2}]}) == 2
    assert record_count([{"value": 1}]) == 1


def test_record_count_rejects_malformed_payload() -> None:
    with pytest.raises(RuntimeError, match="record list"):
        record_count({"records": "invalid"})


def test_payload_checksum_accepts_canonical_json_across_line_endings(tmp_path: Path) -> None:
    document = {"records": [{"value": 1}]}
    canonical = json.dumps(document, sort_keys=True, indent=2)
    path = tmp_path / "payload.json"
    path.write_bytes(canonical.replace("\n", "\r\n").encode("utf-8") + b"\r\n")

    assert payload_checksum_matches(path, sha256(canonical.encode("utf-8")).hexdigest())
    assert not payload_checksum_matches(path, "0" * 64)


def test_integrity_report_comparison_ignores_only_verification_time() -> None:
    first = {"status": "verified", "verified_utc": "earlier", "total_records": 3}
    second = {"status": "verified", "verified_utc": "later", "total_records": 3}

    assert integrity_reports_match(first, second)
    second["total_records"] = 4
    assert not integrity_reports_match(first, second)
