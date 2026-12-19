"""TDD coverage for the bounded USDA NASS Quick Stats crop-condition adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.nass import NassCropProgressSource


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.CROP_PROGRESS,
        datetime(2024, 6, 1, tzinfo=UTC),
        datetime(2024, 6, 15, tzinfo=UTC),
        {"state_alpha": "IA", "year": 2024, "short_desc": "CORN - CONDITION, GOOD"},
        1,
    )


def test_nass_adapter_writes_normalized_crop_progress_artifact(tmp_path: Path) -> None:
    def transport(_: str) -> dict[str, object]:
        return {
            "data": [
                {
                    "week_ending": "2024-06-09",
                    "state_alpha": "IA",
                    "Value": "68",
                    "unit_desc": "PCT",
                },
                {
                    "week_ending": "2024-06-16",
                    "state_alpha": "IA",
                    "Value": "69",
                    "unit_desc": "PCT",
                },
            ]
        }

    source = NassCropProgressSource("local-test-key", tmp_path / "cache", transport)
    artifact = source.fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    assert artifact.record_count == 1
    assert payload["records"] == [{"date": "2024-06-09", "state": "IA", "value_pct": 68.0}]
    assert metadata["provider"] == "usda_nass_quick_stats"
    assert metadata["revision_policy"] == "provider_latest_unverified"


def test_nass_adapter_rejects_missing_key_parameters_and_bad_payload(tmp_path: Path) -> None:
    source = NassCropProgressSource("", tmp_path / "cache", lambda _: {})
    with pytest.raises(SourceValidationError, match="API key"):
        source.fetch(_request())

    source = NassCropProgressSource("local-test-key", tmp_path / "cache", lambda _: {})
    with pytest.raises(SourceValidationError, match="data"):
        source.fetch(_request())


def test_nass_adapter_can_load_allowlisted_local_env_without_shell_export(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("NASS_API_KEY=local-test-key\n", encoding="utf-8")
    source = NassCropProgressSource.from_local_environment(
        tmp_path / "cache", env_file=env_file, environment={}, transport=lambda _: {"data": []}
    )

    assert source.fetch(_request()).record_count == 0
