"""Validate the frozen AICrops Phase 0 research protocol and deliverables."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "docs/frozen_research_protocol.md",
    "docs/phase0_repository_design_audit.md",
    "configs/research_protocol.yaml",
    "artifacts/phase0/protocol_checklist.csv",
    "artifacts/phase0/repository_evidence.csv",
    "artifacts/phase0/unresolved_decisions.csv",
    "artifacts/phase0/phase0_manifest.json",
)
REQUIRED_SECTIONS = tuple(f"## {number}." for number in range(1, 26))
REQUIRED_YAML_KEYS = {
    "protocol",
    "study",
    "contracts",
    "weekly_price_rule",
    "prediction_targets",
    "geography",
    "feature_availability",
    "features",
    "models",
    "evaluation",
    "metrics",
    "statistics",
    "pattern_analysis",
    "market_assimilation",
    "robustness_checks",
    "missing_data",
    "reproducibility",
    "decision_rules",
    "scope_boundaries",
    "unresolved",
}


class ProtocolValidationError(RuntimeError):
    """Raised when the frozen protocol is incomplete or inconsistent."""


def require(condition: bool, message: str) -> None:
    """Raise an informative validation error when a condition is false."""
    if not condition:
        raise ProtocolValidationError(message)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load and validate a mapping-valued YAML document."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(document, dict), f"YAML root must be a mapping: {path}")
    return document


def validate() -> list[str]:
    """Validate required files, protocol structure, and frozen design invariants."""
    checks: list[str] = []
    for relative in REQUIRED_FILES:
        path = ROOT / relative
        require(
            path.is_file() and path.stat().st_size > 0,
            f"required file missing/empty: {relative}",
        )
    checks.append(f"required_files={len(REQUIRED_FILES)}")

    markdown = (ROOT / REQUIRED_FILES[0]).read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        require(section in markdown, f"required Markdown section missing: {section}")
    require("## 25. Amendment procedure" in markdown, "amendment procedure is missing")
    require("M3 versus M2" in markdown, "primary comparison is not M3 versus M2")
    require(
        "Random train/test splits are prohibited" in markdown,
        "random splitting prohibition missing",
    )
    checks.append("markdown_sections=25")

    config = load_yaml(ROOT / "configs/research_protocol.yaml")
    require(REQUIRED_YAML_KEYS <= set(config), "YAML is missing required top-level keys")
    require(config["protocol"]["primary_comparison"] == "M3_vs_M2", "primary comparison mismatch")
    require(config["prediction_targets"]["horizons_weeks"] == [1, 2, 4], "target horizons mismatch")
    require(
        config["feature_availability"]["primary_satellite_lag_complete_weeks"] >= 1,
        "primary satellite lag must be at least one complete week",
    )
    require(config["evaluation"]["final_test_year"] == 2025, "final test year must be 2025")
    require(
        config["evaluation"]["final_test_marked_untouched"] is True,
        "final test not marked untouched",
    )
    require(
        config["protocol"]["random_split_prohibited"] is True,
        "random splitting not prohibited",
    )
    require(config["models"]["prithvi"]["encoder_weights_frozen"] is True, "Prithvi not frozen")
    require(
        config["models"]["prithvi"]["end_to_end_finetuning_prohibited"] is True,
        "Prithvi fine-tuning not prohibited",
    )
    require(
        config["contracts"]["primary"]["maturity_month"] == "December",
        "primary contract is not December",
    )
    robustness = config["robustness_checks"]
    require(
        isinstance(robustness, list) and 1 <= len(robustness) <= 20,
        "robustness list must be finite and nonempty",
    )
    require(config["metrics"]["primary_ranking"] == "rmse", "primary metric mismatch")
    require(
        config["prediction_targets"]["raw_price_level_primary"] is False,
        "raw price improperly primary",
    )
    checks.append("yaml_invariants=passed")

    with (ROOT / "artifacts/phase0/protocol_checklist.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        checklist = list(csv.DictReader(handle))
    require(len(checklist) >= 40, "protocol checklist is incomplete")
    require(
        all(row["status"] in {"complete", "passed"} for row in checklist),
        "checklist has nonpassing rows",
    )
    checks.append(f"checklist_rows={len(checklist)}")

    with (ROOT / "artifacts/phase0/repository_evidence.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        evidence = list(csv.DictReader(handle))
    require(len(evidence) >= 20, "repository evidence map is incomplete")
    checks.append(f"evidence_rows={len(evidence)}")

    with (ROOT / "artifacts/phase0/unresolved_decisions.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        unresolved = list(csv.DictReader(handle))
    require(len(unresolved) > 0, "material unresolved decisions were not recorded")
    require(
        len(unresolved) == len(config["unresolved"]),
        "YAML and CSV unresolved-decision counts differ",
    )
    checks.append(f"unresolved_rows={len(unresolved)}")

    manifest = json.loads(
        (ROOT / "artifacts/phase0/phase0_manifest.json").read_text(encoding="utf-8")
    )
    require(
        manifest["protocol_version"] == config["protocol"]["version"],
        "manifest protocol version mismatch",
    )
    require(
        manifest["unresolved_decision_count"] == len(unresolved),
        "manifest unresolved count mismatch",
    )
    require(isinstance(manifest.get("deliverable_hashes"), dict), "manifest hashes missing")
    for relative, expected_sha256 in manifest["deliverable_hashes"].items():
        artifact = ROOT / relative
        require(artifact.is_file(), f"hashed deliverable missing: {relative}")
        observed_sha256 = hashlib.sha256(artifact.read_bytes()).hexdigest()
        require(observed_sha256 == expected_sha256, f"deliverable hash mismatch: {relative}")
    require(
        len(manifest["deliverable_hashes"]) >= 8,
        "manifest does not hash all Phase 0 deliverables",
    )
    checks.append("manifest=consistent")
    return checks


def main() -> int:
    """Run protocol validation and print deterministic evidence."""
    try:
        checks = validate()
    except (OSError, ValueError, KeyError, TypeError, ProtocolValidationError) as error:
        print(f"PHASE0_PROTOCOL_VALIDATION=FAIL\nERROR={error}")
        return 1
    print("PHASE0_PROTOCOL_VALIDATION=PASS")
    for check in checks:
        print(check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
