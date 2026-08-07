"""Fail-closed validation for completed Phase 1 futures-audit artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from aicrops.audit.futures_phase1 import sha256_path, validate_phase1_outputs


def _validate_phase0(root: Path) -> None:
    manifest_path = root / "artifacts/phase0/phase0_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["deliverable_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise RuntimeError(f"Phase 0 hash mismatch: {relative}")
    expected_manifest = (
        (root / "artifacts/phase0/phase0_manifest.sha256").read_text(encoding="utf-8").split()[0]
    )
    if sha256_path(manifest_path) != expected_manifest:
        raise RuntimeError("Phase 0 manifest sidecar mismatch")


def _validate_manifest(root: Path) -> list[str]:
    out = root / "artifacts/phase1"
    manifest_path = out / "phase1_manifest.json"
    sidecar = (out / "phase1_manifest.sha256").read_text(encoding="utf-8").split()[0]
    if sha256_path(manifest_path) != sidecar:
        raise RuntimeError("Phase 1 manifest sidecar mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["phase"] != 1 or manifest["validation_result"] != "PASS":
        raise RuntimeError("Phase 1 manifest identity/result is invalid")
    for relative, expected in manifest["authoritative_artifact_hashes"].items():
        path = root / relative
        if not path.is_file() or sha256_path(path) != expected:
            raise RuntimeError(f"Phase 1 authoritative artifact mismatch: {relative}")
    for relative, expected in manifest["implementation_file_hashes"].items():
        path = root / relative
        if not path.is_file() or sha256_path(path) != expected:
            raise RuntimeError(f"Phase 1 implementation mismatch: {relative}")
    if set(manifest["raw_file_hashes"]) != {
        row["relative_path"] for row in _inventory(root / "artifacts/phase1/contract_inventory.csv")
    }:
        raise RuntimeError("Phase 1 manifest raw-file universe mismatch")
    for relative, expected in manifest["raw_file_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise RuntimeError(f"raw provider file changed: {relative}")
    return [
        f"manifest_artifacts={len(manifest['authoritative_artifact_hashes'])}",
        f"implementation_files={len(manifest['implementation_file_hashes'])}",
        "phase0_unchanged=true",
        "raw_provider_files_unchanged=true",
        "phase2_artifacts_absent=true",
    ]


def _inventory(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    root = Path.cwd().resolve()
    try:
        _validate_phase0(root)
        lines = validate_phase1_outputs(root)
        lines.extend(_validate_manifest(root))
    except Exception as error:
        print(f"ERROR={error}")
        print("PHASE1_FUTURES_AUDIT_VALIDATION=FAIL")
        raise SystemExit(1) from error
    print("\n".join(lines))
    print("PHASE1_FUTURES_AUDIT_VALIDATION=PASS")


if __name__ == "__main__":
    main()
