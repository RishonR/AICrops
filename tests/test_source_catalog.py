"""Coverage for the bounded fixture adapter catalog."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from aicrops.sources import SourceName, SourceRequest
from aicrops.sources.catalog import build_fixture_sources


def test_catalog_supports_every_phase_four_source_domain(tmp_path: Path) -> None:
    """The offline catalog exposes all planned source domains with bounded artifacts."""
    fixture_root = Path(__file__).parent / "fixtures" / "sources"
    adapters = build_fixture_sources(fixture_root, tmp_path / "cache")

    assert set(adapters) == set(SourceName)
    for source, adapter in adapters.items():
        artifact = adapter.fetch(
            SourceRequest(
                source=source,
                start=datetime(2024, 7, 1, tzinfo=UTC),
                end=datetime(2024, 7, 2, tzinfo=UTC),
                parameters={"mode": "fixture"},
                max_records=1,
            )
        )
        assert artifact.record_count == 1
        assert artifact.metadata_path.exists()
