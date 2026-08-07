"""Validation helpers for versioned provider-cache payloads."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any


class SourceIntegrityError(RuntimeError):
    """Raised when a cached provider payload has an invalid record envelope."""


def record_count(payload: Any) -> int:
    """Return the number of records in a list or versioned ``records`` envelope."""
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise SourceIntegrityError("cache payload does not contain a record list")
    return len(records)


def payload_checksum_matches(path: Path, expected_sha256: str) -> bool:
    """Verify raw bytes or canonical JSON when Windows line endings changed on write."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() == expected_sha256:
        return True
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    canonical = json.dumps(document, sort_keys=True, indent=2).encode("utf-8")
    return sha256(canonical).hexdigest() == expected_sha256


def integrity_reports_match(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Compare integrity reports while ignoring only the verification timestamp."""
    return {key: value for key, value in first.items() if key != "verified_utc"} == {
        key: value for key, value in second.items() if key != "verified_utc"
    }
