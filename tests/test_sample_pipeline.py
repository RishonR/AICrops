"""Behavioral test for the bounded fixture-only sample pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from aicrops.sample_pipeline import run_fixture_sample


def test_fixture_sample_writes_traceable_temporal_baseline_artifacts(tmp_path: Path) -> None:
    """A bounded fixture run emits traceable temporal-baseline artifacts."""
    result = run_fixture_sample(
        config_path=Path("config/sample.yaml"),
        fixture_root=Path("tests/fixtures/sources"),
        output_root=tmp_path / "run",
    )

    assert result.run_directory == tmp_path / "run"
    assert result.metrics_path.is_file()
    assert result.manifest_path.is_file()
    assert result.predictions_path.is_file()
    assert (result.run_directory / "validation.json").is_file()

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(result.predictions_path)

    assert metrics["result_label"] == "fixture_smoke_test_not_scientific"
    assert metrics["model"] == "linear_regression"
    assert metrics["test_rows"] > 0
    assert manifest["run_mode"] == "sample"
    assert manifest["data_kind"] == "versioned_offline_fixtures"
    assert set(manifest["source_artifacts"]) == {
        "boundaries",
        "crop_mask",
        "sentinel",
        "weather",
        "finance",
        "crop_progress",
        "release_calendar",
    }
    target_starts = pd.to_datetime(predictions["target_start"])
    feature_cutoffs = pd.to_datetime(predictions["feature_cutoff"])
    assert (target_starts > feature_cutoffs).all()
    assert predictions["split"].eq("test").all()


def test_fixture_sample_rejects_nonempty_output_directory(tmp_path: Path) -> None:
    """A smoke run cannot silently overwrite prior artifacts."""
    output = tmp_path / "run"
    run_fixture_sample(Path("config/sample.yaml"), Path("tests/fixtures/sources"), output)

    with pytest.raises(FileExistsError, match="not empty"):
        run_fixture_sample(Path("config/sample.yaml"), Path("tests/fixtures/sources"), output)
