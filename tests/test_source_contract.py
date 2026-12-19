"""Offline behavioral tests for Phase-4 source interfaces."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources import (
    FixtureSource,
    SourceName,
    SourceRequest,
    SourceValidationError,
)


def test_fixture_source_writes_deterministic_payload_and_metadata(tmp_path: Path) -> None:
    """A bounded fixture fetch creates traceable cache artifacts and reuses them."""
    fixture_path = tmp_path / "finance_fixture.json"
    fixture_path.write_text(
        json.dumps(
            {
                "source": "finance",
                "records": [{"date": "2024-07-01", "settlement": 4.10, "contract": "ZCZ24"}],
            }
        ),
        encoding="utf-8",
    )
    request = SourceRequest(
        source=SourceName.FINANCE,
        start=datetime(2024, 7, 1, tzinfo=UTC),
        end=datetime(2024, 7, 2, tzinfo=UTC),
        parameters={"contract": "ZCZ24", "mode": "fixture"},
        max_records=1,
    )
    source = FixtureSource(SourceName.FINANCE, fixture_path, tmp_path / "cache")

    first = source.fetch(request)
    second = source.fetch(request)

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.artifact_path == second.artifact_path
    assert first.metadata_path.exists()
    metadata = json.loads(first.metadata_path.read_text(encoding="utf-8"))
    assert metadata["source"] == "finance"
    assert metadata["request"]["max_records"] == 1
    assert metadata["record_count"] == 1
    assert metadata["availability_time"].endswith("+00:00")


def test_source_request_rejects_invalid_time_window() -> None:
    """A source request rejects an inverted temporal filter before adapter work."""
    with pytest.raises(SourceValidationError, match="start"):
        SourceRequest(
            source=SourceName.WEATHER,
            start=datetime(2024, 7, 2, tzinfo=UTC),
            end=datetime(2024, 7, 1, tzinfo=UTC),
            parameters={},
            max_records=1,
        )


def test_fixture_source_rejects_mismatched_fixture_source(tmp_path: Path) -> None:
    """A mislabeled fixture cannot become a valid artifact for another source."""
    fixture_path = tmp_path / "wrong_source.json"
    fixture_path.write_text('{"source": "weather", "records": []}', encoding="utf-8")
    request = SourceRequest(
        source=SourceName.FINANCE,
        start=datetime(2024, 7, 1, tzinfo=UTC),
        end=datetime(2024, 7, 2, tzinfo=UTC),
        parameters={},
        max_records=1,
    )

    with pytest.raises(SourceValidationError, match="does not match"):
        FixtureSource(SourceName.FINANCE, fixture_path, tmp_path / "cache").fetch(request)
