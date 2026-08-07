"""Data-contract and provenance tests for fixture sample artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aicrops.sample_pipeline import run_fixture_sample
from aicrops.validation import ArtifactValidationError, validate_fixture_run


def _run(tmp_path: Path):
    return run_fixture_sample(
        Path("config/sample.yaml"), Path("tests/fixtures/sources"), tmp_path / "run"
    )


def test_validate_fixture_run_writes_summary_and_lineage(tmp_path: Path) -> None:
    """A valid sample run has checksums, summaries, and source lineage."""
    report = validate_fixture_run(_run(tmp_path).run_directory)
    summary = json.loads(report.summary_path.read_text(encoding="utf-8"))

    assert summary["validated"] is True
    assert summary["artifacts"]["features.csv"]["rows"] > 0
    assert summary["artifacts"]["features.csv"]["sha256"]
    assert set(summary["source_lineage"]) == {
        "boundaries", "crop_mask", "sentinel", "weather", "finance", "crop_progress",
        "release_calendar",
    }


def test_validate_fixture_run_rejects_corrupted_prediction_artifact(tmp_path: Path) -> None:
    """Invalid required columns stop validation rather than yielding valid-looking results."""
    run = _run(tmp_path)
    run.predictions_path.write_text(
        "feature_cutoff,target_return\n2024-01-01,0.1\n", encoding="utf-8"
    )

    with pytest.raises(ArtifactValidationError, match="predictions.csv"):
        validate_fixture_run(run.run_directory)
