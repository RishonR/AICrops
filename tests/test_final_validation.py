"""Tests for final run checksum and season-isolation verification."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from aicrops.final_validation import FinalValidationError, verify_final_run


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _run(tmp_path: Path) -> Path:
    root = tmp_path / "experiments" / "run"
    tables = root / "tables"
    manifests = root / "manifests"
    tables.mkdir(parents=True)
    manifests.mkdir()
    for path, content in {
        "pyproject.toml": "[project]\nname='fixture'\nversion='0.0.0'\n",
        "uv.lock": "fixture\n",
        "config/research_proxy.yaml": "fixture: true\n",
        "docs/PREREGISTRATION.json": "{}\n",
        "data/datasets/research_proxy_multihorizon_2017_2025.csv": "value\n1\n",
        "scripts/run_final_research.py": "# fixture\n",
    }.items():
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    pd.DataFrame(
        {
            "feature_cutoff": ["2023-06-02T00:00:00+00:00"] * 2,
            "horizon_trading_days": [1, 1],
            "fold": [1, 1],
            "feature_set": ["conventional_controls", "controls_plus_indices"],
            "model": ["ridge", "ridge"],
            "target_return": [0.1, 0.1],
            "prediction": [0.0, 0.0],
        }
    ).to_csv(tables / "development_walk_forward_predictions.csv", index=False)
    pd.DataFrame(
        {
            "feature_cutoff": [
                "2024-06-07T00:00:00+00:00",
                "2024-06-07T00:00:00+00:00",
                "2025-06-06T00:00:00+00:00",
                "2025-06-06T00:00:00+00:00",
            ],
            "horizon_trading_days": [1] * 4,
            "fold": [1] * 4,
            "feature_set": [
                "conventional_controls",
                "controls_plus_indices",
                "conventional_controls",
                "controls_plus_indices",
            ],
            "model": ["ridge"] * 4,
            "target_return": [0.1, 0.1, 0.2, 0.2],
            "prediction": [0.0] * 4,
        }
    ).to_csv(tables / "final_2024_2025_predictions.csv", index=False)
    pd.DataFrame(
        {
            "test_start_cutoff": ["2023-06-02T00:00:00+00:00"],
            "test_end_cutoff": ["2023-06-30T00:00:00+00:00"],
        }
    ).to_csv(tables / "permutation_importance_raw.csv", index=False)
    pd.DataFrame(
        {
            "horizon_trading_days": [1, 1],
            "fold": [1, 1],
            "feature_set": ["conventional_controls", "controls_plus_indices"],
            "model": ["ridge", "ridge"],
            "test_rows": [1, 1],
        }
    ).to_csv(tables / "development_walk_forward_metrics.csv", index=False)
    pd.DataFrame(
        {
            "horizon_trading_days": [1, 1],
            "feature_set": ["conventional_controls", "controls_plus_indices"],
            "model": ["ridge", "ridge"],
            "test_rows": [2, 2],
        }
    ).to_csv(tables / "final_2024_2025_metrics.csv", index=False)
    (root / "research_summary.json").write_text(
        json.dumps(
            {
                "sealed_final_seasons": [2024, 2025],
                "primary_comparison": "conventional_controls_vs_controls_plus_indices",
            }
        ),
        encoding="utf-8",
    )
    source_rows: list[dict[str, object]] = []
    sentinel_path = tmp_path / "data/features/sentinel_state_weekly/iowa_2024.csv"
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_path.write_text("feature_cutoff,ndvi\n2024-06-01,0.5\n", encoding="utf-8")
    second_sentinel_path = sentinel_path.with_name("illinois_2024.csv")
    second_sentinel_path.write_text(
        "feature_cutoff,ndvi\n2024-06-01,0.6\n", encoding="utf-8"
    )
    sentinel_manifest = tmp_path / "data/metadata/research_proxy_sentinel_collection.json"
    sentinel_manifest.parent.mkdir(parents=True, exist_ok=True)
    sentinel_manifest.write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "path": sentinel_path.relative_to(tmp_path).as_posix(),
                        "sha256": _sha256(sentinel_path),
                        "state": "Iowa",
                        "season": 2024,
                    },
                    {
                        "path": second_sentinel_path.relative_to(tmp_path).as_posix(),
                        "sha256": _sha256(second_sentinel_path),
                        "state": "Illinois",
                        "season": 2024,
                    }
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )
    source_rows.extend(
        [
            {
                "kind": "sentinel_state_season",
                "path": sentinel_path.relative_to(tmp_path).as_posix(),
                "sha256": _sha256(sentinel_path),
                "state": "Iowa",
                "season": 2024,
            },
            {
                "kind": "sentinel_state_season",
                "path": second_sentinel_path.relative_to(tmp_path).as_posix(),
                "sha256": _sha256(second_sentinel_path),
                "state": "Illinois",
                "season": 2024,
            },
            {
                "kind": "sentinel_manifest",
                "path": sentinel_manifest.relative_to(tmp_path).as_posix(),
                "sha256": _sha256(sentinel_manifest),
            },
        ]
    )
    for name, cache_source in (
        ("finance", "finance"),
        ("weather", "weather"),
        ("esmis", "crop_progress"),
    ):
        cache = tmp_path / "data/raw/research_proxy" / cache_source / "fixture"
        cache.mkdir(parents=True, exist_ok=True)
        payload = cache / "payload.json"
        metadata = cache / "metadata.json"
        payload.write_text(json.dumps({"source": name}), encoding="utf-8")
        metadata.write_text(json.dumps({"source": name}), encoding="utf-8")
        collection = tmp_path / f"data/metadata/research_proxy_{name}_collection.json"
        collection.write_text(
            json.dumps(
                {
                    "artifacts": [
                        {
                            "cache_key": "fixture",
                            "payload": payload.relative_to(tmp_path).as_posix(),
                            "metadata": metadata.relative_to(tmp_path).as_posix(),
                            **({"state": "Iowa"} if name == "weather" else {}),
                            **(
                                {
                                    "season": 2024,
                                    "report_date": "2024-06-03",
                                    "week_ending": "2024-06-02",
                                }
                                if name == "esmis"
                                else {}
                            ),
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        source_rows.append(
            {
                "kind": f"{name}_manifest",
                "path": collection.relative_to(tmp_path).as_posix(),
                "sha256": _sha256(collection),
            }
        )
        for field, path in (("payload", payload), ("metadata", metadata)):
            source_rows.append(
                {
                    "kind": f"{name}_{field}",
                    "path": path.relative_to(tmp_path).as_posix(),
                    "sha256": _sha256(path),
                }
            )
    panel_path = tmp_path / "data/datasets/research_proxy_multihorizon_2017_2025.csv"
    source_rows.append(
        {
            "kind": "input_multihorizon_panel",
            "path": panel_path.relative_to(tmp_path).as_posix(),
            "sha256": _sha256(panel_path),
        }
    )
    source_scope_path = tmp_path / "config/source_scope.json"
    source_scope_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sentinel_state_seasons": [
                    {"state": "Iowa", "season": 2024},
                    {"state": "Illinois", "season": 2024},
                ],
                "finance_requests": [{"cache_key": "fixture"}],
                "weather_requests": [{"cache_key": "fixture", "state": "Iowa"}],
                "esmis_reports": [
                    {
                        "cache_key": "fixture",
                        "season": 2024,
                        "report_date": "2024-06-03",
                        "week_ending": "2024-06-02",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifests / "source_manifests.json").write_text(
        json.dumps({"verified_sources": source_rows}), encoding="utf-8"
    )
    reproducibility_paths = [
        "scripts/run_final_research.py",
        "config/research_proxy.yaml",
        "config/source_scope.json",
        "docs/PREREGISTRATION.json",
        "data/datasets/research_proxy_multihorizon_2017_2025.csv",
        "pyproject.toml",
        "uv.lock",
    ]
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "fixture@example.invalid")
    _git(tmp_path, "config", "user.name", "Fixture")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "fixture baseline")
    git_commit = _git(tmp_path, "rev-parse", "HEAD")
    git_dirty_paths = [
        "experiments/run/manifests/artifact_inventory.json",
        "experiments/run/manifests/reproducibility.json",
    ]
    packages = sorted(
        [
            {"name": name, "version": distribution.version}
            for distribution in importlib.metadata.distributions()
            if (name := distribution.metadata["Name"])
        ],
        key=lambda row: row["name"].lower(),
    )
    packages.append({"name": "pip", "version": "volatile-fixture-version"})
    packages.sort(key=lambda row: row["name"].lower())
    (manifests / "reproducibility.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": path,
                        "bytes": (tmp_path / path).stat().st_size,
                        "sha256": _sha256(tmp_path / path),
                    }
                    for path in reproducibility_paths
                ],
                "packages": packages,
                "git_commit": git_commit,
                "git_dirty": True,
                "git_dirty_paths": git_dirty_paths,
            }
        ),
        encoding="utf-8",
    )
    files = sorted(path for path in root.rglob("*") if path.is_file())
    artifacts = [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    (manifests / "artifact_inventory.json").write_text(
        json.dumps({"artifacts": artifacts}), encoding="utf-8"
    )
    return root


def test_verify_final_run_checks_hashes_and_season_isolation(tmp_path: Path) -> None:
    result = verify_final_run(_run(tmp_path), final_seasons=(2024, 2025))

    assert result["verified_artifacts"] == 8
    assert result["development_max_season"] == 2023
    assert result["final_seasons"] == [2024, 2025]


def test_verify_final_run_requires_git_checkout(tmp_path: Path) -> None:
    root = _run(tmp_path)
    (tmp_path / ".git").rename(tmp_path / ".git-disabled")

    with pytest.raises(FinalValidationError, match="Git checkout"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_duplicate_reproducibility_path(tmp_path: Path) -> None:
    root = _run(tmp_path)
    manifest_path = root / "manifests/reproducibility.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["files"].append(document["files"][0])
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    _reseal(root)

    with pytest.raises(FinalValidationError, match="duplicate reproducibility"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_requires_every_final_season(tmp_path: Path) -> None:
    root = _run(tmp_path)
    final_path = root / "tables" / "final_2024_2025_predictions.csv"
    final = pd.read_csv(final_path)
    final.loc[pd.to_datetime(final["feature_cutoff"], utc=True).dt.year.eq(2024)].to_csv(
        final_path, index=False
    )
    _reseal(root)

    with pytest.raises(FinalValidationError, match="final-season policy"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_mismatched_primary_targets(tmp_path: Path) -> None:
    root = _run(tmp_path)
    final_path = root / "tables" / "final_2024_2025_predictions.csv"
    final = pd.read_csv(final_path)
    final.loc[final["feature_set"].eq("controls_plus_indices"), "target_return"] += 1.0
    final.to_csv(final_path, index=False)
    _reseal(root)

    with pytest.raises(FinalValidationError, match="paired prediction"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_escaping_source_manifest_paths(tmp_path: Path) -> None:
    root = _run(tmp_path)
    manifest_path = root / "manifests" / "source_manifests.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["verified_sources"][0]["path"] = "../private/source.csv"
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    _reseal(root)

    with pytest.raises(FinalValidationError, match="repository-relative"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_fabricated_source_coverage(tmp_path: Path) -> None:
    root = _run(tmp_path)
    manifest_path = root / "manifests" / "source_manifests.json"
    shared_path = tmp_path / "pyproject.toml"
    required_kinds = [
        "sentinel_state_season",
        "finance_payload",
        "finance_metadata",
        "weather_payload",
        "weather_metadata",
        "esmis_payload",
        "esmis_metadata",
        "input_multihorizon_panel",
    ]
    manifest_path.write_text(
        json.dumps(
            {
                "verified_sources": [
                    {
                        "kind": kind,
                        "path": shared_path.relative_to(tmp_path).as_posix(),
                        "sha256": _sha256(shared_path),
                    }
                    for kind in required_kinds
                ]
            }
        ),
        encoding="utf-8",
    )
    _reseal(root)

    with pytest.raises(FinalValidationError, match="exact source coverage"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_omitted_source_identity(tmp_path: Path) -> None:
    root = _run(tmp_path)
    manifest_path = root / "manifests" / "source_manifests.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["verified_sources"] = [
        row for row in document["verified_sources"] if row["kind"] != "sentinel_manifest"
    ]
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    _reseal(root)

    with pytest.raises(FinalValidationError, match="exact source coverage"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_upstream_collection_omission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _run(tmp_path)
    collection_path = tmp_path / "data/metadata/research_proxy_sentinel_collection.json"
    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    collection["artifacts"] = collection["artifacts"][:1]
    collection_path.write_text(json.dumps(collection), encoding="utf-8")

    manifest_path = root / "manifests/source_manifests.json"
    source_document = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_document["verified_sources"] = [
        row
        for row in source_document["verified_sources"]
        if not (
            row["kind"] == "sentinel_state_season" and row.get("state") == "Illinois"
        )
    ]
    sentinel_manifest = next(
        row
        for row in source_document["verified_sources"]
        if row["kind"] == "sentinel_manifest"
    )
    sentinel_manifest["sha256"] = _sha256(collection_path)
    manifest_path.write_text(json.dumps(source_document), encoding="utf-8")
    _reseal(root)
    reproducibility = json.loads(
        (root / "manifests/reproducibility.json").read_text(encoding="utf-8")
    )

    def git_result(_repository: Path, arguments: list[str]) -> str:
        if arguments == ["rev-parse", "HEAD"]:
            return str(reproducibility["git_commit"])
        return "\n".join(f"?? {path}" for path in reproducibility["git_dirty_paths"])

    monkeypatch.setattr("aicrops.final_validation._git", git_result)

    with pytest.raises(FinalValidationError, match="frozen source scope"):
        verify_final_run(root, final_seasons=(2024, 2025))


def test_verify_final_run_rejects_changed_external_source(tmp_path: Path) -> None:
    root = _run(tmp_path)
    manifest = json.loads(
        (root / "manifests/source_manifests.json").read_text(encoding="utf-8")
    )
    finance_payload = next(
        row for row in manifest["verified_sources"] if row["kind"] == "finance_payload"
    )
    source = tmp_path / finance_payload["path"]
    source.write_text("tampered", encoding="utf-8")

    with pytest.raises(FinalValidationError, match="source manifest checksum changed"):
        verify_final_run(root, final_seasons=(2024, 2025))


@pytest.mark.parametrize("corruption", ["file_hash", "packages", "git"])
def test_verify_final_run_rejects_fabricated_reproducibility(
    tmp_path: Path, corruption: str
) -> None:
    root = _run(tmp_path)
    manifest_path = root / "manifests" / "reproducibility.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if corruption == "file_hash":
        document["files"][0]["sha256"] = "0" * 64
    elif corruption == "packages":
        document["packages"] = [{"name": "fabricated", "version": "0"}]
    else:
        document.pop("git_commit")
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    _reseal(root)

    with pytest.raises(FinalValidationError, match="reproducibility"):
        verify_final_run(root, final_seasons=(2024, 2025))


def _reseal(root: Path) -> None:
    inventory_path = root / "manifests" / "artifact_inventory.json"
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path != inventory_path
    )
    artifacts = [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in paths
    ]
    inventory_path.write_text(json.dumps({"artifacts": artifacts}), encoding="utf-8")


def test_verify_final_run_rejects_changed_or_unlisted_artifact(tmp_path: Path) -> None:
    root = _run(tmp_path)
    (root / "tables" / "development_walk_forward_predictions.csv").write_text(
        "corrupt", encoding="utf-8"
    )
    with pytest.raises(FinalValidationError, match="changed"):
        verify_final_run(root, final_seasons=(2024, 2025))

    root = _run(tmp_path / "second")
    (root / "tables" / "unlisted.csv").write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(FinalValidationError, match="inventory mismatch"):
        verify_final_run(root, final_seasons=(2024, 2025))
