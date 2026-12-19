"""Run the complete deterministic Phase 1 Corn-futures audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import subprocess
from pathlib import Path

from aicrops.audit.futures_phase1 import (
    protocol_identity,
    run_phase1_audit,
    sha256_path,
    utc_now,
    validate_phase1_outputs,
)

LOGGER = logging.getLogger("phase1_futures_audit")


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def _csv_count(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _verify_phase0(root: Path) -> None:
    manifest_path = root / "artifacts/phase0/phase0_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["deliverable_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise RuntimeError(f"Phase 0 artifact changed: {relative}")
    checksum = (
        (root / "artifacts/phase0/phase0_manifest.sha256").read_text(encoding="utf-8").split()[0]
    )
    if sha256_path(manifest_path) != checksum:
        raise RuntimeError("Phase 0 manifest checksum is invalid")


def _write_manifest(root: Path, summary: dict[str, object], validation_lines: list[str]) -> None:
    out = root / "artifacts/phase1"
    protocol_version, protocol_hash = protocol_identity(root)
    inventory = _csv_rows(out / "contract_inventory.csv")
    results = _csv_rows(out / "settlement_validation_results.csv")
    decision = json.loads((out / "phase1_readiness_decision.json").read_text(encoding="utf-8"))
    artifacts = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.name not in {"phase1_manifest.json", "phase1_manifest.sha256"}
    )
    artifact_hashes = {path.relative_to(root).as_posix(): sha256_path(path) for path in artifacts}
    implementation_paths = [
        root / "src/aicrops/audit/__init__.py",
        root / "src/aicrops/audit/futures_phase1.py",
        root / "scripts/run_phase1_futures_audit.py",
        root / "scripts/validate_phase1_futures_audit.py",
        root / "tests/phase1/test_futures_audit.py",
    ]
    implementation_hashes = {
        path.relative_to(root).as_posix(): sha256_path(path) for path in implementation_paths
    }
    dirty = _git(root, "status", "--porcelain=v1")
    copied_reference_documents = (
        sorted(path for path in (out / "reference_documents").rglob("*") if path.is_file())
        if (out / "reference_documents").exists()
        else []
    )
    used_reference_documents = sorted(
        {root / row["reference_document"] for row in results if row["reference_document"]}
    )
    reference_documents = sorted(set(copied_reference_documents + used_reference_documents))
    manifest = {
        "schema_version": 1,
        "phase": 1,
        "protocol_version": protocol_version,
        "protocol_sha256": protocol_hash,
        "repository_commit": _git(root, "rev-parse", "HEAD"),
        "repository_branch": _git(root, "branch", "--show-current"),
        "repository_dirty_state": bool(dirty),
        "repository_status_sha256": hashlib.sha256(dirty.encode()).hexdigest(),
        "creation_timestamp": utc_now(),
        "files_inspected": _csv_count(out / "files_inspected.csv"),
        "raw_files_inventoried": len(inventory),
        "raw_file_hashes": {row["relative_path"]: row["sha256"] for row in inventory},
        "reference_documents": [path.relative_to(root).as_posix() for path in reference_documents],
        "reference_document_hashes": {
            path.relative_to(root).as_posix(): sha256_path(path) for path in reference_documents
        },
        "files_created": sorted(
            [
                *artifact_hashes,
                *implementation_hashes,
                "artifacts/phase1/phase1_manifest.json",
                "artifacts/phase1/phase1_manifest.sha256",
            ]
        ),
        "files_modified": ["pyproject.toml", "uv.lock"],
        "authoritative_artifact_hashes": artifact_hashes,
        "implementation_file_hashes": implementation_hashes,
        "validation_command": "uv run python scripts/validate_phase1_futures_audit.py",
        "reproduction_command": "uv run python scripts/run_phase1_futures_audit.py",
        "validation_result": "PASS",
        "validation_details": validation_lines,
        "settlement_sample_size": len(results),
        "exact_match_count": sum(row["adjudication_status"] == "exact_match" for row in results),
        "discrepancy_count": _csv_count(out / "settlement_discrepancies.csv"),
        "unresolved_discrepancy_count": sum(
            row["adjudication_status"] == "unresolved" for row in results
        ),
        "primary_december_authorization": decision["phase2_primary_panel_authorization"],
        "secondary_panel_authorization": decision["secondary_panel_readiness"],
        "volume_open_interest_status": decision["volume_open_interest_readiness"],
        "redistribution_status": decision["redistribution_readiness"],
        "no_model_training": True,
        "no_satellite_processing": True,
        "no_phase2_execution": True,
        "summary": summary,
    }
    manifest_path = out / "phase1_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    digest = sha256_path(manifest_path)
    (out / "phase1_manifest.sha256").write_bytes(
        f"{digest}  phase1_manifest.json\n".encode("ascii")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    root = args.root.resolve()
    _verify_phase0(root)
    summary = run_phase1_audit(root)
    validation_lines = validate_phase1_outputs(root)
    output_lines = [*validation_lines, "PHASE1_FUTURES_AUDIT_VALIDATION=PASS"]
    (root / "artifacts/phase1/phase1_validation_output.txt").write_text(
        "\n".join(output_lines) + "\n", encoding="utf-8"
    )
    _write_manifest(root, summary, output_lines)
    LOGGER.info("Phase 1 audit complete: %s", json.dumps(summary, sort_keys=True))
    print("\n".join(output_lines))


if __name__ == "__main__":
    main()
