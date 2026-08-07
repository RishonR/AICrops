"""TDD coverage for Phase 20-21 experiment tracking contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aicrops.experiments import (
    ExperimentRun,
    ExperimentTrackingError,
    finalize_experiment_run,
    initialize_experiment_run,
    load_saved_run_config,
    verify_experiment_run,
)


def test_experiment_run_is_unique_replayable_and_traceable(tmp_path: Path) -> None:
    run = initialize_experiment_run(
        tmp_path,
        run_id="yf-proxy-smoke-001",
        resolved_config={"provider": "yahoo_finance_chart_exploratory", "symbol": "ZC=F"},
        environment={"python": "3.12", "platform": "windows"},
        result_label="development_proxy_not_scientific",
    )

    assert load_saved_run_config(run.directory) == {
        "provider": "yahoo_finance_chart_exploratory",
        "symbol": "ZC=F",
    }
    assert run.source_manifest_directory.is_dir()
    assert run.log_path.is_file()
    with pytest.raises(FileExistsError):
        initialize_experiment_run(
            tmp_path,
            run_id="yf-proxy-smoke-001",
            resolved_config={},
            environment={},
            result_label="development_proxy_not_scientific",
        )

    run.folds_path.write_text('{"folds": []}\n', encoding="utf-8")
    run.predictions_path.write_text("date,prediction\n", encoding="utf-8")
    run.metrics_path.write_text('{"mae": 1.0}\n', encoding="utf-8")
    (run.source_manifest_directory / "finance.json").write_text(
        '{"provider": "yahoo_finance_chart_exploratory"}\n', encoding="utf-8"
    )

    manifest_path = finalize_experiment_run(run)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["result_label"] == "development_proxy_not_scientific"
    assert set(manifest["artifact_sha256"]) == {
        "config",
        "environment",
        "folds",
        "log",
        "metrics",
        "predictions",
        "source_manifest:finance.json",
    }
    assert all(len(value) == 64 for value in manifest["artifact_sha256"].values())
    with pytest.raises(ExperimentTrackingError, match="already finalized"):
        finalize_experiment_run(run)

    verify_experiment_run(run.directory)
    original_manifest = run.manifest_path.read_text(encoding="utf-8")
    aliased_manifest = json.loads(original_manifest)
    aliased_manifest["artifact_paths"]["config"] = "./config.json"
    run.manifest_path.write_text(json.dumps(aliased_manifest) + "\n", encoding="utf-8")
    with pytest.raises(ExperimentTrackingError, match="canonical"):
        verify_experiment_run(run.directory)
    run.manifest_path.write_text(original_manifest, encoding="utf-8")

    run.config_path.write_text('{"provider": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ExperimentTrackingError, match="checksum"):
        verify_experiment_run(run.directory)
    with pytest.raises(ExperimentTrackingError, match="checksum"):
        load_saved_run_config(run.directory)


def test_experiment_finalization_rejects_missing_artifacts(tmp_path: Path) -> None:
    run = initialize_experiment_run(
        tmp_path,
        run_id="incomplete-001",
        resolved_config={},
        environment={},
        result_label="development_proxy_not_scientific",
    )

    with pytest.raises(ExperimentTrackingError, match="missing required"):
        finalize_experiment_run(run)


def test_experiment_environment_rejects_secret_like_fields(tmp_path: Path) -> None:
    with pytest.raises(ExperimentTrackingError, match="secret-like"):
        initialize_experiment_run(
            tmp_path,
            run_id="unsafe-001",
            resolved_config={},
            environment={"CME_API_KEY": "must-not-be-persisted"},
            result_label="development_proxy_not_scientific",
        )

    assert not (tmp_path / "unsafe-001").exists()

    with pytest.raises(ExperimentTrackingError, match="secret-like"):
        initialize_experiment_run(
            tmp_path,
            run_id="nested-unsafe-001",
            resolved_config={"providers": [{"api_token": "must-not-be-persisted"}]},
            environment={},
            result_label="development_proxy_not_scientific",
        )


def test_experiment_finalization_rejects_fabricated_run_identity(tmp_path: Path) -> None:
    run = initialize_experiment_run(
        tmp_path,
        run_id="owned-001",
        resolved_config={},
        environment={},
        result_label="development_proxy_not_scientific",
    )
    fabricated = ExperimentRun(run.directory, "different-id", run.result_label)
    with pytest.raises(ExperimentTrackingError, match="identity"):
        finalize_experiment_run(fabricated)


def test_experiment_verification_rejects_empty_completed_inventory(tmp_path: Path) -> None:
    directory = tmp_path / "empty-complete"
    directory.mkdir()
    (directory / "run_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "checksum_algorithm": "sha256",
                "artifact_paths": {},
                "artifact_sha256": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ExperimentTrackingError, match="inventory"):
        verify_experiment_run(directory)
