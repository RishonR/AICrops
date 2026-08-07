"""Offline JSON-fixture adapter used to validate source contracts without network calls."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from .base import SourceArtifact, SourceName, SourceRequest, SourceValidationError


class FixtureSource:
    """Fetch one bounded fixture and cache payload plus provenance metadata atomically."""

    def __init__(self, source: SourceName, fixture_path: Path, cache_root: Path) -> None:
        self._source = source
        self._fixture_path = fixture_path
        self._cache_root = cache_root

    def fetch(self, request: SourceRequest) -> SourceArtifact:
        """Validate, cache, and return fixture records without external service access."""
        if request.source != self._source:
            raise SourceValidationError(
                f"Request source {request.source.value!r} does not match "
                f"adapter {self._source.value!r}."
            )
        document = self._read_fixture()
        records = document["records"][: request.max_records]
        artifact_directory = self._cache_root / self._source.value / request.cache_key
        artifact_path = artifact_directory / "payload.json"
        metadata_path = artifact_directory / "metadata.json"
        if artifact_path.is_file() and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return SourceArtifact(
                source=self._source,
                artifact_path=artifact_path,
                metadata_path=metadata_path,
                cache_key=request.cache_key,
                record_count=int(metadata["record_count"]),
                availability_time=datetime.fromisoformat(metadata["availability_time"]),
                cache_hit=True,
            )

        artifact_directory.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps({"records": records}, sort_keys=True, indent=2)
        artifact_path.write_text(payload_text + "\n", encoding="utf-8")
        availability_time = datetime.now(UTC)
        metadata = {
            "source": self._source.value,
            "fixture": str(self._fixture_path.resolve()),
            "request": request.canonical_payload(),
            "record_count": len(records),
            "availability_time": availability_time.isoformat(),
            "payload_sha256": sha256(payload_text.encode("utf-8")).hexdigest(),
            "schema_version": 1,
        }
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return SourceArtifact(
            source=self._source,
            artifact_path=artifact_path,
            metadata_path=metadata_path,
            cache_key=request.cache_key,
            record_count=len(records),
            availability_time=availability_time,
            cache_hit=False,
        )

    def _read_fixture(self) -> dict[str, Any]:
        if not self._fixture_path.is_file():
            raise SourceValidationError(f"Fixture does not exist: {self._fixture_path}")
        try:
            document = json.loads(self._fixture_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            message = f"Fixture is not valid JSON: {self._fixture_path}"
            raise SourceValidationError(message) from error
        if not isinstance(document, dict):
            raise SourceValidationError("Fixture root must be a JSON object.")
        if document.get("source") != self._source.value:
            raise SourceValidationError(
                f"Fixture source {document.get('source')!r} does not match {self._source.value!r}."
            )
        if not isinstance(document.get("records"), list):
            raise SourceValidationError("Fixture records must be a JSON array.")
        return document
