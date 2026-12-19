"""Reusable data-contract and provenance validation for generated artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd


class ArtifactValidationError(ValueError):
    """Raised when a generated artifact violates a required data or provenance contract."""


@dataclass(frozen=True)
class ValidationReport:
    """Location and summary of a successful artifact-validation run."""

    summary_path: Path
    artifact_count: int


_REQUIRED_COLUMNS: dict[str, set[str]] = {
    "features.csv": {
        "feature_cutoff", "ndvi", "tmax_c", "precip_mm", "condition_good_excellent_pct",
        "lagged_return",
    },
    "targets.csv": {"feature_cutoff", "target_start", "target_end", "target_return"},
    "predictions.csv": {
        "feature_cutoff", "target_start", "target_end", "target_return", "prediction", "split"
    },
}


def validate_fixture_run(run_directory: Path) -> ValidationReport:
    """Validate fixture-run schemas, timing, source lineage, and checksums.

    The function writes ``validation.json`` only after every required contract
    passes, so failed validation never produces a valid-looking report.
    """
    manifest_path = run_directory / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactValidationError(f"Missing required manifest: {manifest_path}")
    manifest = _load_json(manifest_path, "manifest.json")
    if manifest.get("data_kind") != "versioned_offline_fixtures":
        raise ArtifactValidationError("Manifest data_kind must be versioned_offline_fixtures.")
    artifacts = {
        name: _validate_csv(run_directory / name, columns)
        for name, columns in _REQUIRED_COLUMNS.items()
    }
    _validate_target_timing(run_directory / "predictions.csv")
    lineage = _validate_source_lineage(manifest)
    summary_path = run_directory / "validation.json"
    summary_path.write_text(
        json.dumps(
            {
                "validated": True,
                "schema_version": 1,
                "artifacts": artifacts,
                "source_lineage": lineage,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ValidationReport(summary_path=summary_path, artifact_count=len(artifacts))


def _validate_csv(path: Path, required_columns: set[str]) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactValidationError(f"Missing required artifact: {path.name}")
    frame = pd.read_csv(path)
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise ArtifactValidationError(f"{path.name} missing required columns: {missing_columns}")
    if frame.empty:
        raise ArtifactValidationError(f"{path.name} has no rows.")
    if frame["feature_cutoff"].duplicated().any():
        raise ArtifactValidationError(f"{path.name} has duplicate feature_cutoff values.")
    return {
        "rows": len(frame),
        "columns": list(frame.columns),
        "missingness": {column: int(value) for column, value in frame.isna().sum().items()},
        "sha256": _sha256(path),
    }


def _validate_target_timing(predictions_path: Path) -> None:
    predictions = pd.read_csv(predictions_path)
    cutoff = pd.to_datetime(predictions["feature_cutoff"], utc=True)
    target_start = pd.to_datetime(predictions["target_start"], utc=True)
    if cutoff.isna().any() or target_start.isna().any() or not (target_start > cutoff).all():
        raise ArtifactValidationError("predictions.csv has invalid post-cutoff target timing.")


def _validate_source_lineage(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    raw_lineage = manifest.get("source_artifacts")
    if not isinstance(raw_lineage, dict) or not raw_lineage:
        raise ArtifactValidationError("Manifest has no source_artifacts lineage.")
    lineage: dict[str, dict[str, str]] = {}
    for source, entry in raw_lineage.items():
        if not isinstance(entry, dict):
            raise ArtifactValidationError(f"Manifest lineage entry is invalid: {source}")
        payload = Path(str(entry.get("payload", "")))
        metadata = Path(str(entry.get("metadata", "")))
        if not payload.is_file() or not metadata.is_file():
            raise ArtifactValidationError(f"Manifest lineage is missing source files: {source}")
        metadata_document = _load_json(metadata, f"{source} metadata")
        if metadata_document.get("source") != source:
            raise ArtifactValidationError(f"Source metadata identity mismatch: {source}")
        lineage[source] = {"payload": str(payload), "metadata": str(metadata)}
    return lineage


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactValidationError(f"Cannot read {label}: {path}") from error
    if not isinstance(document, dict):
        raise ArtifactValidationError(f"{label} must be a JSON object.")
    return document


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()
