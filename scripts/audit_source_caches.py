"""Verify every conventional provider cache referenced by collection manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aicrops.source_integrity import (
    integrity_reports_match,
    payload_checksum_matches,
    record_count,
)

ROOT = Path("data/raw/research_proxy")
OUTPUT = Path("data/metadata/research_proxy_source_cache_integrity.json")
SOURCES = {
    "finance": Path("data/metadata/research_proxy_finance_collection.json"),
    "weather": Path("data/metadata/research_proxy_weather_collection.json"),
    "crop_progress": Path("data/metadata/research_proxy_esmis_collection.json"),
}


def main() -> None:
    """Fail closed on cache corruption and write a compact integrity report."""
    source_rows: list[dict[str, Any]] = []
    total_artifacts = 0
    total_records = 0
    for source, manifest_path in SOURCES.items():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise RuntimeError(f"{source} manifest has no artifacts")
        records = 0
        for artifact in artifacts:
            metadata_path = _portable_path(artifact["metadata"], source)
            payload_path = _portable_path(artifact["payload"], source)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            expected_count = int(artifact["records"])
            if (
                record_count(payload) != expected_count
                or metadata.get("record_count") != expected_count
            ):
                raise RuntimeError(f"cache record-count mismatch: {payload_path}")
            expected_digest = metadata.get("payload_sha256")
            if not isinstance(expected_digest, str) or not payload_checksum_matches(
                payload_path, expected_digest
            ):
                raise RuntimeError(f"cache payload checksum mismatch: {payload_path}")
            records += expected_count
        if int(manifest.get("record_count", records)) != records:
            raise RuntimeError(f"collection manifest record-count mismatch: {source}")
        source_rows.append(
            {
                "source": source,
                "manifest": manifest_path.as_posix(),
                "manifest_sha256": _sha256(manifest_path),
                "artifacts": len(artifacts),
                "records": records,
                "status": "verified",
            }
        )
        total_artifacts += len(artifacts)
        total_records += records
    report = {
        "status": "verified",
        "verified_utc": datetime.now(UTC).isoformat(),
        "sources": source_rows,
        "total_artifacts": total_artifacts,
        "total_records": total_records,
    }
    if OUTPUT.exists():
        existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if not integrity_reports_match(existing, report):
            raise RuntimeError(f"existing integrity report disagrees with live audit: {OUTPUT}")
        report = existing
    else:
        OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


def _portable_path(value: str, source: str) -> Path:
    original = Path(value)
    if original.is_file():
        return original
    cache_key = original.parent.name
    candidate = ROOT / source / cache_key / original.name
    if not candidate.is_file():
        raise RuntimeError(f"cache artifact is missing: {value}")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
