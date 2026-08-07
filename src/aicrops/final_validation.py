"""Fail-closed verification for checksum-sealed final research runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd

_VOLATILE_ENVIRONMENT_PACKAGES = frozenset({"pip", "setuptools", "wheel"})


class FinalValidationError(RuntimeError):
    """Raised when a final research run fails integrity or isolation checks."""


def installed_package_environment() -> list[dict[str, str]]:
    """Return deterministic analysis-package identities, excluding installer tooling."""

    packages = [
        {"name": name, "version": distribution.version}
        for distribution in importlib.metadata.distributions()
        if (name := distribution.metadata["Name"])
        and name.lower() not in _VOLATILE_ENVIRONMENT_PACKAGES
    ]
    return sorted(packages, key=lambda row: row["name"].lower())


def verify_final_run(
    run_directory: Path,
    *,
    final_seasons: tuple[int, ...],
) -> dict[str, Any]:
    """Verify complete inventory checksums and development/final season isolation."""
    root = run_directory.resolve(strict=True)
    inventory_path = root / "manifests" / "artifact_inventory.json"
    if not inventory_path.is_file():
        raise FinalValidationError("final run is missing artifact inventory")
    try:
        document = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise FinalValidationError("artifact inventory is unreadable") from error
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise FinalValidationError("artifact inventory must contain artifacts")
    listed: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise FinalValidationError("artifact inventory row is invalid")
        relative = artifact.get("path")
        digest = artifact.get("sha256")
        byte_count = artifact.get("bytes")
        if not isinstance(relative, str) or not relative or relative in listed:
            raise FinalValidationError("artifact inventory paths must be unique and nonempty")
        if not isinstance(digest, str) or len(digest) != 64:
            raise FinalValidationError(f"artifact checksum is invalid: {relative}")
        path = (root / relative).resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise FinalValidationError(f"artifact escapes final run: {relative}")
        if path.stat().st_size != byte_count:
            raise FinalValidationError(f"artifact byte count changed: {relative}")
        if _sha256(path) != digest:
            raise FinalValidationError(f"artifact checksum changed: {relative}")
        listed.add(relative)
    ignored_inventory_files = {
        "manifests/artifact_inventory.csv",
        "manifests/artifact_inventory.json",
    }
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() not in ignored_inventory_files
    }
    if actual != listed:
        missing = sorted(listed.difference(actual))
        unlisted = sorted(actual.difference(listed))
        raise FinalValidationError(
            f"artifact inventory mismatch; missing={missing}, unlisted={unlisted}"
        )

    development_path = root / "tables" / "development_walk_forward_predictions.csv"
    final_path = root / "tables" / "final_2024_2025_predictions.csv"
    development = _prediction_seasons(development_path, "development")
    final = _prediction_seasons(final_path, "final")
    requested = set(final_seasons)
    if final != requested or not final:
        raise FinalValidationError("final prediction seasons do not match the final-season policy")
    if development.intersection(requested):
        raise FinalValidationError("development predictions contain sealed final seasons")
    if max(development) >= min(final):
        raise FinalValidationError("final predictions are not strictly after development")
    _verify_prediction_pairing(development_path, "development")
    _verify_prediction_pairing(final_path, "final")
    _verify_metric_coverage(
        development_path,
        root / "tables" / "development_walk_forward_metrics.csv",
        "development",
    )
    _verify_metric_coverage(
        final_path,
        root / "tables" / "final_2024_2025_metrics.csv",
        "final",
    )
    _verify_importance_seasons(
        root / "tables" / "permutation_importance_raw.csv", requested
    )
    _verify_run_provenance(root, requested)
    return {
        "status": "verified",
        "verified_artifacts": len(listed),
        "development_max_season": max(development),
        "final_seasons": sorted(final),
    }


def _prediction_seasons(path: Path, label: str) -> set[int]:
    if not path.is_file():
        raise FinalValidationError(f"{label} predictions are missing")
    frame = pd.read_csv(path, usecols=["feature_cutoff"])
    parsed = pd.to_datetime(frame["feature_cutoff"], utc=True, errors="coerce")
    if frame.empty or parsed.isna().any():
        raise FinalValidationError(f"{label} predictions have invalid cutoffs")
    return set(int(year) for year in parsed.dt.year.unique())


def _verify_prediction_pairing(path: Path, label: str) -> None:
    frame = pd.read_csv(path)
    required = {
        "feature_cutoff",
        "horizon_trading_days",
        "fold",
        "feature_set",
        "model",
        "target_return",
    }
    if missing := required.difference(frame.columns):
        raise FinalValidationError(f"{label} predictions lack pairing columns: {sorted(missing)}")
    primary = frame.loc[
        frame["feature_set"].isin(["conventional_controls", "controls_plus_indices"])
        & frame["model"].ne("naive_zero")
    ]
    if primary.empty:
        raise FinalValidationError(f"{label} predictions lack the primary comparison")
    group_columns = ["horizon_trading_days", "fold", "model"]
    for identity, group in primary.groupby(group_columns, sort=False):
        control = group.loc[
            group["feature_set"].eq("conventional_controls"),
            ["feature_cutoff", "target_return"],
        ].sort_values("feature_cutoff").reset_index(drop=True)
        augmented = group.loc[
            group["feature_set"].eq("controls_plus_indices"),
            ["feature_cutoff", "target_return"],
        ].sort_values("feature_cutoff").reset_index(drop=True)
        if control.empty or not control.equals(augmented):
            raise FinalValidationError(
                f"{label} paired prediction keys or targets differ: {identity}"
            )


def _verify_metric_coverage(predictions_path: Path, metrics_path: Path, label: str) -> None:
    if not metrics_path.is_file():
        raise FinalValidationError(f"{label} metrics are missing")
    predictions = pd.read_csv(predictions_path)
    metrics = pd.read_csv(metrics_path)
    keys = ["horizon_trading_days", "feature_set", "model"]
    if "fold" in metrics.columns:
        keys.insert(1, "fold")
    if missing := set([*keys, "test_rows"]).difference(metrics.columns):
        raise FinalValidationError(f"{label} metrics lack coverage columns: {sorted(missing)}")
    predicted = predictions.groupby(keys, dropna=False).size().rename("test_rows").reset_index()
    observed = metrics[[*keys, "test_rows"]].sort_values(keys).reset_index(drop=True)
    expected = predicted.sort_values(keys).reset_index(drop=True)
    if not observed.equals(expected):
        raise FinalValidationError(f"{label} metric coverage disagrees with predictions")


def _verify_importance_seasons(path: Path, final_seasons: set[int]) -> None:
    if not path.is_file():
        raise FinalValidationError("permutation importance rows are missing")
    frame = pd.read_csv(path, usecols=["test_start_cutoff", "test_end_cutoff"])
    start = pd.to_datetime(frame["test_start_cutoff"], utc=True, errors="coerce")
    end = pd.to_datetime(frame["test_end_cutoff"], utc=True, errors="coerce")
    if frame.empty or start.isna().any() or end.isna().any():
        raise FinalValidationError("permutation importance has invalid test cutoffs")
    if set(int(year) for year in start.dt.year).intersection(final_seasons) or set(
        int(year) for year in end.dt.year
    ).intersection(final_seasons):
        raise FinalValidationError("permutation importance contains sealed final seasons")


def _verify_run_provenance(root: Path, final_seasons: set[int]) -> None:
    repository = _repository_root(root)
    summary = _read_json_object(root / "research_summary.json", "research summary")
    if set(summary.get("sealed_final_seasons", [])) != final_seasons:
        raise FinalValidationError("research summary final seasons disagree with policy")
    if summary.get("primary_comparison") != "conventional_controls_vs_controls_plus_indices":
        raise FinalValidationError("research summary primary comparison is invalid")

    source_document = _read_json_object(
        root / "manifests" / "source_manifests.json", "source manifest"
    )
    source_rows = source_document.get("verified_sources")
    if not isinstance(source_rows, list) or not source_rows:
        raise FinalValidationError("source manifest has no verified sources")
    required_kinds = {
        "sentinel_state_season",
        "finance_payload",
        "finance_metadata",
        "weather_payload",
        "weather_metadata",
        "esmis_payload",
        "esmis_metadata",
        "input_multihorizon_panel",
    }
    observed_kinds: set[str] = set()
    for row in source_rows:
        if not isinstance(row, dict):
            raise FinalValidationError("source manifest row is invalid")
        kind, path, digest = row.get("kind"), row.get("path"), row.get("sha256")
        if not isinstance(kind, str):
            raise FinalValidationError("source manifest kind is invalid")
        if (
            not isinstance(path, str)
            or Path(path).is_absolute()
            or ".." in Path(path).parts
        ):
            raise FinalValidationError("source manifest paths must be repository-relative")
        if not isinstance(digest, str) or len(digest) != 64:
            raise FinalValidationError("source manifest checksum is invalid")
        source_path = (repository / path).resolve(strict=False)
        if repository not in source_path.parents or not source_path.is_file():
            raise FinalValidationError(f"source manifest path is missing: {path}")
        if _sha256(source_path) != digest:
            raise FinalValidationError(f"source manifest checksum changed: {path}")
        observed_kinds.add(kind)
    if missing := required_kinds.difference(observed_kinds):
        raise FinalValidationError(f"source manifest lacks sealed inputs: {sorted(missing)}")
    if source_rows != _expected_source_rows(repository):
        raise FinalValidationError("source manifest does not provide exact source coverage")

    reproducibility = _read_json_object(
        root / "manifests" / "reproducibility.json", "reproducibility manifest"
    )
    files = reproducibility.get("files")
    packages = reproducibility.get("packages")
    if not isinstance(files, list) or not isinstance(packages, list) or not packages:
        raise FinalValidationError("reproducibility manifest is incomplete")
    file_paths: set[str] = set()
    for row in files:
        if not isinstance(row, dict):
            raise FinalValidationError("reproducibility file row is invalid")
        path, digest, byte_count = row.get("path"), row.get("sha256"), row.get("bytes")
        if (
            not isinstance(path, str)
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or not isinstance(digest, str)
            or len(digest) != 64
            or not isinstance(byte_count, int)
        ):
            raise FinalValidationError("reproducibility file identity is invalid")
        reproducibility_path = (repository / path).resolve(strict=False)
        if repository not in reproducibility_path.parents or not reproducibility_path.is_file():
            raise FinalValidationError(f"reproducibility file is missing: {path}")
        if (
            reproducibility_path.stat().st_size != byte_count
            or _sha256(reproducibility_path) != digest
        ):
            raise FinalValidationError(f"reproducibility file identity changed: {path}")
        file_paths.add(path)
    if len(file_paths) != len(files):
        raise FinalValidationError("duplicate reproducibility file path")
    expected_files = {
        "scripts/run_final_research.py",
        "config/research_proxy.yaml",
        "config/source_scope.json",
        "docs/PREREGISTRATION.json",
        "data/datasets/research_proxy_multihorizon_2017_2025.csv",
        "pyproject.toml",
        "uv.lock",
        *(
            path.relative_to(repository).as_posix()
            for path in (repository / "src/aicrops").rglob("*.py")
        ),
        *(
            path.relative_to(repository).as_posix()
            for path in (repository / "scripts").glob("*.py")
        ),
    }
    if file_paths != expected_files:
        raise FinalValidationError(
            "reproducibility manifest does not exactly cover executable inputs"
        )

    if not all(
        isinstance(row, dict)
        and isinstance(row.get("name"), str)
        and isinstance(row.get("version"), str)
        for row in packages
    ):
        raise FinalValidationError("reproducibility package identity is invalid")
    recorded_packages = [
        row
        for row in packages
        if row["name"].lower() not in _VOLATILE_ENVIRONMENT_PACKAGES
    ]
    if recorded_packages != installed_package_environment():
        raise FinalValidationError("reproducibility package environment changed")

    commit = reproducibility.get("git_commit")
    dirty = reproducibility.get("git_dirty")
    dirty_paths = reproducibility.get("git_dirty_paths")
    if (
        not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or not isinstance(dirty, bool)
        or not isinstance(dirty_paths, list)
        or not all(isinstance(path, str) for path in dirty_paths)
    ):
        raise FinalValidationError("reproducibility Git identity is invalid")
    if not (repository / ".git").exists():
        raise FinalValidationError("reproducibility verification requires a Git checkout")
    current_commit = _git(repository, ["rev-parse", "HEAD"]).strip()
    current_dirty_paths = [
        line[3:].strip()
        for line in _git(repository, ["status", "--porcelain"]).splitlines()
        if len(line) > 3
    ]
    if (
        commit != current_commit
        or dirty != bool(current_dirty_paths)
        or dirty_paths != current_dirty_paths
    ):
        raise FinalValidationError("reproducibility Git state changed")


def _repository_root(run_root: Path) -> Path:
    for candidate in (run_root, *run_root.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FinalValidationError("repository root cannot be located from final run")


def _expected_source_rows(repository: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scope = _read_json_object(repository / "config/source_scope.json", "frozen source scope")
    if set(scope) != {
        "schema_version",
        "sentinel_state_seasons",
        "finance_requests",
        "weather_requests",
        "esmis_reports",
    } or scope.get("schema_version") != 1:
        raise FinalValidationError("frozen source scope schema is invalid")
    sentinel_manifest = repository / "data/metadata/research_proxy_sentinel_collection.json"
    sentinel_document = _read_json_object(sentinel_manifest, "Sentinel collection manifest")
    sentinel_artifacts = sentinel_document.get("artifacts")
    if not isinstance(sentinel_artifacts, list) or not sentinel_artifacts:
        raise FinalValidationError("Sentinel collection manifest has no artifacts")
    observed_sentinel_scope: list[dict[str, object]] = []
    for artifact in sentinel_artifacts:
        if not isinstance(artifact, dict):
            raise FinalValidationError("Sentinel collection artifact is invalid")
        path = _resolve_collection_path(repository, artifact.get("path"), "sentinel")
        state, season, digest = (
            artifact.get("state"),
            artifact.get("season"),
            artifact.get("sha256"),
        )
        if (
            not isinstance(state, str)
            or not isinstance(season, int)
            or not isinstance(digest, str)
        ):
            raise FinalValidationError("Sentinel collection identity is invalid")
        rows.append(
            {
                "kind": "sentinel_state_season",
                "path": path.relative_to(repository).as_posix(),
                "sha256": digest,
                "state": state,
                "season": season,
            }
        )
        observed_sentinel_scope.append({"state": state, "season": season})
    _verify_frozen_scope(scope, "sentinel_state_seasons", observed_sentinel_scope)
    rows.append(
        {
            "kind": "sentinel_manifest",
            "path": sentinel_manifest.relative_to(repository).as_posix(),
            "sha256": _sha256(sentinel_manifest),
        }
    )
    for name, cache_source in (
        ("finance", "finance"),
        ("weather", "weather"),
        ("esmis", "crop_progress"),
    ):
        collection = repository / f"data/metadata/research_proxy_{name}_collection.json"
        document = _read_json_object(collection, f"{name} collection manifest")
        artifacts = document.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise FinalValidationError(f"{name} collection manifest has no artifacts")
        rows.append(
            {
                "kind": f"{name}_manifest",
                "path": collection.relative_to(repository).as_posix(),
                "sha256": _sha256(collection),
            }
        )
        observed_request_scope: list[dict[str, object]] = []
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                raise FinalValidationError(f"{name} collection artifact is invalid")
            cache_key = artifact.get("cache_key")
            if not isinstance(cache_key, str) or not cache_key:
                raise FinalValidationError(f"{name} collection cache key is invalid")
            if name == "finance":
                observed_request_scope.append({"cache_key": cache_key})
            elif name == "weather":
                state = artifact.get("state")
                if not isinstance(state, str):
                    raise FinalValidationError("weather collection state is invalid")
                observed_request_scope.append({"cache_key": cache_key, "state": state})
            else:
                season = artifact.get("season")
                report_date = artifact.get("report_date")
                week_ending = artifact.get("week_ending")
                if (
                    not isinstance(season, int)
                    or not isinstance(report_date, str)
                    or not isinstance(week_ending, str)
                ):
                    raise FinalValidationError("ESMIS collection semantic identity is invalid")
                observed_request_scope.append(
                    {
                        "cache_key": cache_key,
                        "season": season,
                        "report_date": report_date,
                        "week_ending": week_ending,
                    }
                )
            for field in ("payload", "metadata"):
                path = _resolve_collection_path(repository, artifact.get(field), cache_source)
                if path.parent.name != cache_key:
                    raise FinalValidationError(f"{name} collection path disagrees with cache key")
                rows.append(
                    {
                        "kind": f"{name}_{field}",
                        "path": path.relative_to(repository).as_posix(),
                        "sha256": _sha256(path),
                    }
                )
        scope_key = {
            "finance": "finance_requests",
            "weather": "weather_requests",
            "esmis": "esmis_reports",
        }[name]
        _verify_frozen_scope(scope, scope_key, observed_request_scope)
    panel = repository / "data/datasets/research_proxy_multihorizon_2017_2025.csv"
    rows.append(
        {
            "kind": "input_multihorizon_panel",
            "path": panel.relative_to(repository).as_posix(),
            "sha256": _sha256(panel),
        }
    )
    paths = [row["path"] for row in rows]
    if len(paths) != len(set(paths)):
        raise FinalValidationError("expected source identities contain duplicate paths")
    return rows


def _verify_frozen_scope(
    scope: dict[str, Any], key: str, observed: list[dict[str, object]]
) -> None:
    expected = scope.get(key)
    if not isinstance(expected, list) or not expected:
        raise FinalValidationError(f"frozen source scope is missing {key}")
    if any(not isinstance(row, dict) for row in expected):
        raise FinalValidationError(f"frozen source scope {key} is invalid")
    identities = [json.dumps(row, sort_keys=True, separators=(",", ":")) for row in observed]
    if len(identities) != len(set(identities)):
        raise FinalValidationError(f"collection contains duplicate semantic identities: {key}")
    if observed != expected:
        raise FinalValidationError(f"collection disagrees with frozen source scope: {key}")


def _resolve_collection_path(repository: Path, value: object, source: str) -> Path:
    if not isinstance(value, str):
        raise FinalValidationError(f"{source} collection path is invalid")
    original = Path(value)
    candidates = [original if original.is_absolute() else repository / original]
    portable = PureWindowsPath(value)
    if source == "sentinel":
        candidates.append(repository / "data/features/sentinel_state_weekly" / portable.name)
    else:
        candidates.append(
            repository
            / "data/raw/research_proxy"
            / source
            / portable.parent.name
            / portable.name
        )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if repository in resolved.parents and resolved.is_file():
            return resolved
    raise FinalValidationError(f"{source} collection source is missing: {value}")


def _git(repository: Path, arguments: list[str]) -> str:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise FinalValidationError("Git identity cannot be verified") from error


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FinalValidationError(f"{label} is missing")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise FinalValidationError(f"{label} is unreadable") from error
    if not isinstance(document, dict):
        raise FinalValidationError(f"{label} must be an object")
    return document


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
