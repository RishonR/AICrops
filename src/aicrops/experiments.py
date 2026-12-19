"""Non-overwriting, replayable experiment-run artifact contracts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any


class ExperimentTrackingError(RuntimeError):
    """Raised when an experiment cannot be initialized, replayed, or finalized safely."""


@dataclass(frozen=True)
class ExperimentRun:
    """Canonical artifact paths for one immutable experiment run identity."""

    directory: Path
    run_id: str
    result_label: str

    @property
    def config_path(self) -> Path:
        return self.directory / "config.json"

    @property
    def environment_path(self) -> Path:
        return self.directory / "environment.json"

    @property
    def source_manifest_directory(self) -> Path:
        return self.directory / "source_manifests"

    @property
    def folds_path(self) -> Path:
        return self.directory / "folds.json"

    @property
    def predictions_path(self) -> Path:
        return self.directory / "predictions.csv"

    @property
    def metrics_path(self) -> Path:
        return self.directory / "metrics.json"

    @property
    def log_path(self) -> Path:
        return self.directory / "run.log"

    @property
    def manifest_path(self) -> Path:
        return self.directory / "run_manifest.json"


def initialize_experiment_run(
    experiment_root: Path,
    *,
    run_id: str,
    resolved_config: Mapping[str, Any],
    environment: Mapping[str, Any],
    result_label: str,
) -> ExperimentRun:
    """Create an exclusive run directory and persist replay metadata."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
        raise ExperimentTrackingError("run_id must be a safe 1-128 character identifier")
    if not isinstance(result_label, str) or not result_label.strip():
        raise ExperimentTrackingError("result_label must be a non-empty string")
    _reject_secret_like_value(result_label, "result_label")
    _reject_secret_like_keys(resolved_config, "resolved_config")
    _reject_secret_like_keys(environment, "environment")
    config_text = _serialize_mapping(resolved_config, "resolved_config")
    environment_text = _serialize_mapping(environment, "environment")

    directory = experiment_root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    run = ExperimentRun(directory, run_id, result_label)
    run.source_manifest_directory.mkdir()
    run.config_path.write_text(config_text, encoding="utf-8")
    run.environment_path.write_text(environment_text, encoding="utf-8")
    run.log_path.write_text("", encoding="utf-8")
    _write_json(
        run.manifest_path,
        {
            "run_id": run_id,
            "result_label": result_label,
            "status": "initialized",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    return run


def load_saved_run_config(run_directory: Path) -> dict[str, Any]:
    """Load the exact resolved configuration persisted for a prior run."""
    manifest_path = run_directory / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentTrackingError("saved run manifest is invalid") from error
    if not isinstance(manifest, dict) or manifest.get("status") not in {
        "initialized",
        "complete",
    }:
        raise ExperimentTrackingError("saved run manifest has an invalid status")
    if manifest["status"] == "complete":
        verify_experiment_run(run_directory)
    path = run_directory / "config.json"
    if not path.is_file():
        raise ExperimentTrackingError(f"saved run configuration is missing: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentTrackingError("saved run configuration is invalid") from error
    if not isinstance(document, dict):
        raise ExperimentTrackingError("saved run configuration must be a JSON object")
    return document


def finalize_experiment_run(run: ExperimentRun) -> Path:
    """Validate required artifacts and seal their checksums in the run manifest."""
    root = _validate_run_identity(run)
    try:
        initial_manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentTrackingError("run manifest is missing or invalid") from error
    if not isinstance(initial_manifest, dict) or initial_manifest.get("status") not in {
        "initialized",
        "complete",
    }:
        raise ExperimentTrackingError("run manifest has an invalid status")
    if initial_manifest["status"] == "complete":
        raise ExperimentTrackingError("experiment run is already finalized")
    if initial_manifest.get("run_id") != run.run_id or initial_manifest.get(
        "result_label"
    ) != run.result_label:
        raise ExperimentTrackingError("experiment run identity does not match its manifest")
    created_at = initial_manifest.get("created_at")
    try:
        created_instant = datetime.fromisoformat(str(created_at))
    except ValueError as error:
        raise ExperimentTrackingError("experiment run created_at is invalid") from error
    if created_instant.tzinfo is None or created_instant.utcoffset() is None:
        raise ExperimentTrackingError("experiment run created_at must be timezone-aware")
    required = {
        "config": run.config_path,
        "environment": run.environment_path,
        "folds": run.folds_path,
        "predictions": run.predictions_path,
        "metrics": run.metrics_path,
        "log": run.log_path,
    }
    missing = sorted(name for name, path in required.items() if not path.is_file())
    source_manifests = sorted(run.source_manifest_directory.glob("*.json"))
    if not source_manifests:
        missing.append("source_manifest")
    if missing:
        raise ExperimentTrackingError(f"missing required run artifacts: {missing}")

    artifacts = dict(required)
    artifacts.update(
        {f"source_manifest:{path.name}": path for path in source_manifests}
    )
    for path in artifacts.values():
        _validate_owned_file(root, path)
    checksums = {name: _sha256(path) for name, path in sorted(artifacts.items())}
    artifact_paths = {
        name: path.resolve().relative_to(root).as_posix()
        for name, path in sorted(artifacts.items())
    }
    lock_path = root / ".finalize.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as lock:
            lock.write(datetime.now(UTC).isoformat() + "\n")
        final_document = {
            "schema_version": 1,
            "run_id": run.run_id,
            "result_label": run.result_label,
            "status": "complete",
            "created_at": initial_manifest.get("created_at"),
            "finalized_at": datetime.now(UTC).isoformat(),
            "checksum_algorithm": "sha256",
            "artifact_paths": artifact_paths,
            "artifact_sha256": checksums,
        }
        temporary_manifest = root / ".run_manifest.final.json"
        _write_json_exclusive(temporary_manifest, final_document)
        temporary_manifest.replace(run.manifest_path)
    except FileExistsError as error:
        raise ExperimentTrackingError(
            "experiment run finalization is already in progress"
        ) from error
    except Exception:
        lock_path.unlink(missing_ok=True)
        raise
    return run.manifest_path


def verify_experiment_run(run_directory: Path) -> dict[str, Any]:
    """Verify a completed run's path ownership and every sealed artifact checksum."""
    if run_directory.is_symlink():
        raise ExperimentTrackingError("experiment run directory must not be a symlink")
    root = run_directory.resolve(strict=True)
    try:
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentTrackingError("completed run manifest is invalid") from error
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ExperimentTrackingError("experiment run is not complete")
    paths = manifest.get("artifact_paths")
    checksums = manifest.get("artifact_sha256")
    if (
        not isinstance(paths, dict)
        or not isinstance(checksums, dict)
        or paths.keys() != checksums.keys()
    ):
        raise ExperimentTrackingError("completed run artifact manifest is invalid")
    artifact_names = set(paths)
    required_names = {"config", "environment", "folds", "predictions", "metrics", "log"}
    source_names = {name for name in artifact_names if name.startswith("source_manifest:")}
    if (
        manifest.get("schema_version") != 1
        or manifest.get("checksum_algorithm") != "sha256"
        or not required_names.issubset(artifact_names)
        or not source_names
        or artifact_names != required_names | source_names
        or len(set(paths.values())) != len(paths)
    ):
        raise ExperimentTrackingError("completed run artifact inventory is invalid")
    canonical_paths = {
        "config": "config.json",
        "environment": "environment.json",
        "folds": "folds.json",
        "predictions": "predictions.csv",
        "metrics": "metrics.json",
        "log": "run.log",
    }
    for name in source_names:
        filename = name.removeprefix("source_manifest:")
        if not filename or Path(filename).name != filename or not filename.endswith(".json"):
            raise ExperimentTrackingError("completed run canonical artifact paths are invalid")
        canonical_paths[name] = f"source_manifests/{filename}"
    if paths != canonical_paths:
        raise ExperimentTrackingError("completed run canonical artifact paths are invalid")
    for name, relative in paths.items():
        expected = checksums[name]
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ExperimentTrackingError("completed run artifact manifest is invalid")
        path = root / relative
        _validate_owned_file(root, path)
        if _sha256(path) != expected:
            raise ExperimentTrackingError(f"experiment artifact checksum mismatch: {name}")
    return manifest


def _serialize_mapping(document: Mapping[str, Any], label: str) -> str:
    try:
        return json.dumps(dict(document), sort_keys=True, indent=2) + "\n"
    except (TypeError, ValueError) as error:
        raise ExperimentTrackingError(f"{label} must be JSON serializable") from error


def _reject_secret_like_keys(document: Mapping[str, Any], label: str) -> None:
    _reject_secret_like_value(document, label)


def _reject_secret_like_value(value: Any, label: str) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if re.search(
                r"api[_-]?key|secret|password|token|credential|cookie|authorization",
                str(key),
                re.IGNORECASE,
            ):
                raise ExperimentTrackingError(f"{label} contains a secret-like field")
            _reject_secret_like_value(nested, label)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_secret_like_value(nested, label)
    elif isinstance(value, str) and re.search(
        r"(?:api[_-]?key|secret|password|token|credential|cookie|authorization)\s*[:=]",
        value,
        re.IGNORECASE,
    ):
        raise ExperimentTrackingError(f"{label} contains a secret-like value")


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(dict(document), sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_json_exclusive(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(dict(document), sort_keys=True, indent=2) + "\n")


def _validate_run_identity(run: ExperimentRun) -> Path:
    if run.directory.is_symlink():
        raise ExperimentTrackingError("experiment run identity must not use a symlink")
    root = run.directory.resolve(strict=True)
    if root.name != run.run_id:
        raise ExperimentTrackingError("experiment run identity does not match its directory")
    return root


def _validate_owned_file(root: Path, path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ExperimentTrackingError("experiment artifact must be an owned regular file")
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ExperimentTrackingError("experiment artifact is outside the run directory") from error


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()
