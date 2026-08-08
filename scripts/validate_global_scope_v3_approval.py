"""Validate and seal the approved v3 global-scope methodology amendment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "artifacts/global_scope_v3_approval"
MANIFEST = PACKET / "manifest.json"
SIDECAR = PACKET / "manifest.sha256"
VALIDATION_REPORT = PACKET / "validation_report.md"
EXPECTED_HEAD = "e2cb8cc8fcd34411f086f7f777e421b2cbda93df"
EXPECTED_BRANCH = "research"
INITIAL_STATE_HASH = "c4bba39090d2d2cd485d9c980573b80c4adc6a1af2c39216ec04c43512c10d1d"
APPROVAL_DATE = "2026-08-07"
ORIGINAL_REVIEW_MANIFEST_SHA256 = "bdc9cc02d5b31958c480924096027b406da3bd4c6d6f4d090ef13dfa7157d9ce"
FINALIZATION_MANIFEST_SHA256 = "cb44bd27e7c0762fd17350712015e020654809b0d0400e14a4e0072f83de8d2a"

BASELINE_MANIFESTS = {
    "phase0": (
        "artifacts/phase0/phase0_manifest.json",
        "ae1686b582b7d786cfba62743f76c58785c57bcbcddc5885196a870db6826d61",
        ("deliverable_hashes",),
    ),
    "phase1": (
        "artifacts/phase1/phase1_manifest.json",
        "7ccde334a8ea00ce695af5d3d1a78dd1644e724a8b39e735c5d1b0a0cad74384",
        ("authoritative_artifact_hashes", "raw_file_hashes"),
    ),
    "phase1b": (
        "artifacts/phase1_remediation/phase1_remediation_manifest.json",
        "51102dce85561b6f59c32206f2c6e9dc5e43974d752b0ef293b9d521238002cd",
        ("authoritative_output_hashes", "raw_file_hashes"),
    ),
    "phase2": (
        "artifacts/phase2/phase2_manifest.json",
        "947a2f74f311907b3cfe721c3bc486c5ea70096d5ad414838af2172786e2e318",
        ("output_hashes",),
    ),
}
V1_HASHES = {
    "docs/protocol_amendments/global_geography_and_weighting_amendment_PROPOSED.md": (
        "8d301cb70f197e5b0a0f1012b56e77a16c2561e4989dec38602fc4ac41a5ca4b"
    ),
    "configs/global_scope_amendment_PROPOSED.yaml": (
        "28e6f32f5efcd6d7b70528335239864d8f468437988d92dffcee96a2c6bd9058"
    ),
}
V2_HASHES = {
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v2_PROPOSED.md": (
        "eae0dd9518218aafc4796ce6c8fdafc42ea8f1c7ac30751d2faaa7b1245a4791"
    ),
    "configs/global_scope_amendment_v2_PROPOSED.yaml": (
        "d37008b32c99e5f7273cd96b36645020c045119ecea991839f0b1b96bd4b5dd0"
    ),
}
TOP10 = [
    "Iowa",
    "Illinois",
    "Nebraska",
    "Minnesota",
    "Indiana",
    "South Dakota",
    "Kansas",
    "Ohio",
    "Wisconsin",
    "Missouri",
]
FOUR_STATES = ["Iowa", "Illinois", "Nebraska", "Minnesota"]
UNIVERSE = ["United States", "China", "Brazil", "European Union", "Argentina", "Ukraine"]
PRODUCTION_WEIGHTS = {
    "United States": 0.4571023009614346,
    "China": 0.28465680025926327,
    "Brazil": 0.10024846062439235,
    "European Union": 0.08609743977530518,
    "Argentina": 0.0361672248028519,
    "Ukraine": 0.035727773576752726,
}
EXPORT_WEIGHTS = {
    "United States": 0.43020332834823566,
    "Brazil": 0.2294842014828014,
    "Ukraine": 0.16274367437380133,
    "Argentina": 0.1532150987714675,
    "European Union": 0.024240881465560884,
    "China": 0.00011281555813327856,
}
NEW_FILES = {
    "artifacts/global_scope_v3_approval/approval_record.md",
    "artifacts/global_scope_v3_approval/methodology_delta.md",
    "artifacts/global_scope_v3_approval/multiplicity_update.md",
    "artifacts/global_scope_v3_approval/protocol_authority_snapshot.yaml",
    "artifacts/global_scope_v3_approval/validation_report.md",
    "configs/global_scope_amendment_v3_PROPOSED.yaml",
    "configs/global_scope_amendment_v3_APPROVED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_PROPOSED.md",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_APPROVED.md",
    "scripts/validate_global_scope_v3_approval.py",
}
ALLOWED_CHANGED_PREFIXES = (
    "artifacts/global_scope_finalization/",
    "configs/global_scope_amendment_v2_PROPOSED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v2_PROPOSED.md",
    "scripts/build_global_scope_finalization.py",
    "scripts/validate_global_scope_finalization.py",
    "artifacts/global_scope_v3_approval/",
    "configs/global_scope_amendment_v3_PROPOSED.yaml",
    "configs/global_scope_amendment_v3_APPROVED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_PROPOSED.md",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_APPROVED.md",
    "scripts/validate_global_scope_v3_approval.py",
)
BLOCKED_CHANGED_FRAGMENTS = (
    "artifacts/phase3/",
    "artifacts/phase4/",
    "data/processed/weather",
    "data/processed/satellite",
    "embeddings/",
    "models/",
    "experiments/",
)


class V3ApprovalValidationError(RuntimeError):
    """Raised when an approved-v3 validation gate fails."""


def require(condition: bool, message: str) -> None:
    """Fail closed when a mandatory condition is false."""
    if not condition:
        raise V3ApprovalValidationError(message)


def sha256_path(path: Path) -> str:
    """Return the SHA-256 digest of a file's persisted bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    """Run git and return stripped standard output."""
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def load_yaml(relative: str) -> dict[str, Any]:
    """Load a repository-relative YAML mapping."""
    value = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"YAML root is not a mapping: {relative}")
    return value


def load_json(relative: str) -> dict[str, Any]:
    """Load a repository-relative JSON mapping."""
    value = json.loads((ROOT / relative).read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"JSON root is not a mapping: {relative}")
    return value


def replay_hash_mapping(document: dict[str, Any], key: str) -> None:
    """Replay one repository-relative manifest hash mapping."""
    mapping = document.get(key)
    require(isinstance(mapping, dict), f"manifest key is not a mapping: {key}")
    for relative, expected in mapping.items():
        path = ROOT / relative
        require(path.is_file(), f"sealed file missing: {relative}")
        require(sha256_path(path) == expected, f"sealed file changed: {relative}")


def replay_phase(name: str) -> None:
    """Replay one prior phase's manifest identity and authoritative payloads."""
    relative, expected, keys = BASELINE_MANIFESTS[name]
    path = ROOT / relative
    require(sha256_path(path) == expected, f"{name} manifest changed")
    document = load_json(relative)
    for key in keys:
        replay_hash_mapping(document, key)


def replay_original_review() -> None:
    """Replay the original global review, sidecar identity, and all listed files."""
    relative = "artifacts/global_scope_review/global_scope_review_manifest.json"
    require(
        sha256_path(ROOT / relative) == ORIGINAL_REVIEW_MANIFEST_SHA256,
        "original review manifest changed",
    )
    sidecar = ROOT / "artifacts/global_scope_review/global_scope_review_manifest.sha256"
    require(
        sidecar.read_text(encoding="ascii").split()[0] == ORIGINAL_REVIEW_MANIFEST_SHA256,
        "original review sidecar changed",
    )
    replay_hash_mapping(load_json(relative), "review_file_hashes")


def replay_finalization() -> None:
    """Replay the complete sealed pre-v3 finalization packet."""
    relative = "artifacts/global_scope_finalization/manifest.json"
    require(
        sha256_path(ROOT / relative) == FINALIZATION_MANIFEST_SHA256,
        "global finalization manifest changed",
    )
    sidecar = ROOT / "artifacts/global_scope_finalization/manifest.sha256"
    require(
        sidecar.read_text(encoding="ascii").split()[0] == FINALIZATION_MANIFEST_SHA256,
        "global finalization sidecar changed",
    )
    replay_hash_mapping(load_json(relative), "file_hashes")


def verify_named_hashes(expected: dict[str, str], label: str) -> None:
    """Verify a set of named immutable files."""
    for relative, digest in expected.items():
        require(sha256_path(ROOT / relative) == digest, f"{label} changed: {relative}")


def changed_paths() -> list[str]:
    """Return normalized modified and untracked paths."""
    rows = git("status", "--porcelain=v1", "-uall").splitlines()
    return [row[3:].replace("\\", "/") for row in rows if len(row) >= 4]


def read_weight_csv(relative: str, value_column: str) -> dict[str, float]:
    """Read one sealed fixed-weight CSV as a country-to-weight mapping."""
    with (ROOT / relative).open(encoding="utf-8", newline="") as handle:
        return {row["Country_Name"]: float(row[value_column]) for row in csv.DictReader(handle)}


def validate_pre_manifest() -> list[str]:
    """Run the 29 non-circular approval gates."""
    results: list[str] = []
    require(git("rev-parse", "HEAD") == EXPECTED_HEAD, "repository HEAD changed unexpectedly")
    require(git("branch", "--show-current") == EXPECTED_BRANCH, "repository branch changed")

    replay_phase("phase0")
    results.append("1 Phase 0 artifacts unchanged=PASS")
    replay_phase("phase1")
    results.append("2 Phase 1 artifacts unchanged=PASS")
    replay_phase("phase1b")
    results.append("3 Phase 1B artifacts unchanged=PASS")
    replay_phase("phase2")
    results.append("4 Phase 2 artifacts unchanged=PASS")
    replay_original_review()
    results.append("5 original global review unchanged=PASS")
    replay_finalization()
    results.append("6 global finalization packet unchanged=PASS")
    verify_named_hashes(V1_HASHES, "v1 proposal")
    results.append("7 v1 proposal preserved=PASS")
    verify_named_hashes(V2_HASHES, "v2 proposal")
    results.append("8 v2 proposal preserved=PASS")

    proposed_doc = (
        ROOT / "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_PROPOSED.md"
    )
    proposed_config = ROOT / "configs/global_scope_amendment_v3_PROPOSED.yaml"
    require(proposed_doc.is_file() and proposed_config.is_file(), "v3 proposed successor missing")
    proposed = load_yaml("configs/global_scope_amendment_v3_PROPOSED.yaml")
    require(
        proposed["status"] == "PROPOSED" and proposed["approved"] is False,
        "v3 proposal status invalid",
    )
    results.append("9 v3 proposed successor exists=PASS")

    approved_doc = (
        ROOT / "docs/protocol_amendments/global_geography_and_weighting_amendment_v3_APPROVED.md"
    )
    approved_config = ROOT / "configs/global_scope_amendment_v3_APPROVED.yaml"
    require(approved_doc.is_file() and approved_config.is_file(), "v3 approved successor missing")
    authority = load_yaml("configs/global_scope_amendment_v3_APPROVED.yaml")
    require(
        authority["status"] == "APPROVED"
        and authority["approved"] is True
        and authority["active"] is True,
        "v3 approval status invalid",
    )
    results.append("10 v3 approved successor exists=PASS")

    approval_text = (PACKET / "approval_record.md").read_text(encoding="utf-8")
    approved_text = approved_doc.read_text(encoding="utf-8")
    require(
        authority["approver"] == "user" and authority["approval_date"] == APPROVAL_DATE,
        "machine approval record invalid",
    )
    require(
        "**Approver:** user" in approval_text and "**Approval date:** 2026-08-07" in approval_text,
        "packet approval record invalid",
    )
    require(
        "**approver:** `user`" in approved_text
        and "**approval_date:** `2026-08-07`" in approved_text,
        "human approval record invalid",
    )
    results.append("11 user approval recorded=PASS")

    tests = authority["primary_satellite_tests"]
    require(tests["us_top10"]["status"] == "primary_confirmatory", "U.S. test is not primary")
    require(tests["us_top10"]["activation"] == "unconditional", "U.S. primary is not unconditional")
    require(tests["us_top10"]["states"] == TOP10, "U.S. top-10 changed")
    results.append("12 U.S. top-10 unconditional primary=PASS")

    require(
        tests["selective_global"]["status"] == "conditional_co_primary",
        "global status is not conditional co-primary",
    )
    require(
        tests["selective_global"]["activation_gate"] == "foreign_satellite_feasibility_gate",
        "global activation gate changed",
    )
    results.append("13 selective-global conditional co-primary=PASS")

    rule = authority["conditional_activation_rule"]
    gate = authority["foreign_satellite_feasibility_gate"]
    require(
        rule["permitted_basis"] == "data_quality_and_feasibility_only",
        "activation is not feasibility-only",
    )
    require(
        gate["execution_timing"] == "before_any_M3_or_M4_outcome_modeling", "gate timing changed"
    )
    require(gate["minimum_active_stage_week_coverage"] == 0.80, "80% gate threshold changed")
    require(
        gate["maximum_consecutive_missing_vegetative_or_reproductive_weeks"] == 4,
        "missing-week threshold changed",
    )
    require(
        gate["minimum_retained_static_maize_support_weight"] == 0.70,
        "70% support threshold changed",
    )
    results.append("14 global activation uses frozen feasibility gate only=PASS")

    require(gate["target_outcomes_permitted"] is False, "gate permits outcomes")
    prohibited = set(rule["prohibited_basis"])
    require(
        {
            "futures_returns",
            "price_correlations",
            "RMSE",
            "significance",
            "directional_accuracy",
            "predictive_results",
        }
        <= prohibited,
        "outcome prohibitions incomplete",
    )
    results.append("15 feasibility cannot depend on outcomes=PASS")

    failure = authority["failure_behavior"]
    require(failure["selective_global"] == "secondary_or_exploratory", "failure downgrade changed")
    require(
        failure["automatic"] is True and failure["favorable_outcome_override_prohibited"] is True,
        "failure downgrade is not automatic",
    )
    results.append("16 failed global gate auto-downgrades=PASS")

    robustness = authority["required_robustness"]
    require(robustness["original_four_states"] == FOUR_STATES, "four-state robustness changed")
    require(robustness["status"] == "required_prespecified", "four-state robustness not required")
    results.append("17 original four-state robustness required=PASS")

    require(authority["global_economic_universe"] == UNIVERSE, "economic universe changed")
    require(
        authority["fixed_production_weights"] == PRODUCTION_WEIGHTS, "production weights changed"
    )
    require(authority["fixed_export_weights"] == EXPORT_WEIGHTS, "export weights changed")
    require(
        read_weight_csv(
            "artifacts/global_scope_finalization/frozen_production_weights.csv",
            "fixed_production_weight",
        )
        == PRODUCTION_WEIGHTS,
        "sealed production weights mismatch",
    )
    require(
        read_weight_csv(
            "artifacts/global_scope_finalization/frozen_export_weights.csv", "fixed_export_weight"
        )
        == EXPORT_WEIGHTS,
        "sealed export weights mismatch",
    )
    results.append("18 fixed production and export weights unchanged=PASS")

    weight_policy = authority["weight_policy"]
    require(weight_policy["production_and_export_separate"] is True, "weight channels blended")
    require(
        weight_policy["fixed_pre_study_weights_confirmatory_primary"] is True,
        "fixed weights not primary",
    )
    require(
        weight_policy["learned_adjustment"]["status"] == "exploratory_only",
        "learned weights not exploratory",
    )
    results.append("19 production/export weighting remains separate=PASS")

    controls = authority["M2_global_controls"]
    require(controls["maximum_additions"] == 16, "M2 global-control cap changed")
    require(controls["release_vintage_integrity_required"] is True, "M2 vintage integrity missing")
    require(controls["revised_hindsight_values_prohibited"] is True, "M2 revised hindsight allowed")
    results.append("20 M2 global controls authorized with vintage integrity=PASS")

    framework = authority["satellite_condition_framework"]
    require(
        framework["families"] == ["ABSOLUTE_CONDITION", "EXPECTED_CONDITION", "CONDITION_ANOMALY"],
        "condition framework changed",
    )
    require(framework["absolute_condition_retained"] is True, "absolute condition removed")
    require(
        framework["expectation_outer_training_years_only"] is True,
        "expected condition is not fold-safe",
    )
    require(
        framework["full_sample_2017_2025_climatology_prohibited"] is True,
        "full-sample normal allowed",
    )
    results.append("21 satellite normal/anomaly framework preserved=PASS")

    placebos = authority["placebos"]
    require(
        placebos["expected_condition_only"] == "mandatory_later", "expected-only placebo changed"
    )
    require(
        placebos["same_region_same_stage_wrong_year"] == "mandatory_later",
        "wrong-year placebo changed",
    )
    require(
        placebos["within_region_stage_crop_year_shuffle"]["seed"] == 1729, "shuffle seed changed"
    )
    require(placebos["executed_by_this_amendment"] is False, "placebos were marked executed")
    results.append("22 shortcut placebo tests preserved and unexecuted=PASS")

    calendars = authority["crop_calendars"]
    required_calendars = {
        "US_crop_season",
        "China_regional_maize",
        "Brazil_first_crop",
        "Brazil_safrinha",
        "Argentina_early_crop",
        "Argentina_late_crop",
        "Ukraine",
        "EU_producing_strata",
        "cross_calendar_year_crop_seasons",
    }
    require(
        required_calendars <= set(calendars["required_systems"]), "crop-calendar systems incomplete"
    )
    require(
        calendars["global_US_calendar_imposition_prohibited"] is True,
        "global U.S. calendar allowed",
    )
    results.append("23 crop-calendar rules preserved=PASS")

    limits = authority["dimensionality_limits"]
    require(
        limits
        == {
            "global_M2_additions": 16,
            "M3_satellite_increment": 32,
            "M4_reduced_embedding_block": 24,
            "maximum_new_non_market_variables_confirmatory_fit": 48,
        },
        "dimensionality limits changed",
    )
    results.append("24 dimensionality limits preserved=PASS")

    multiplicity = authority["multiplicity"]
    require(authority["primary_horizons"] == [1, 2, 4], "primary horizons changed")
    require(multiplicity["correction"] == "Holm_family_wise_error_rate", "Holm correction changed")
    require(
        multiplicity["if_global_activated"]["primary_family_size"] == 6,
        "activated family is not six",
    )
    require(multiplicity["otherwise"]["primary_family_size"] == 3, "U.S.-only family is not three")
    require(
        multiplicity["report_best_without_adjustment_prohibited"] is True,
        "best-result reporting not prohibited",
    )
    results.append("25 conditional two-geography multiplicity plan preserved=PASS")

    paths = changed_paths()
    unexpected = [path for path in paths if not path.startswith(ALLOWED_CHANGED_PREFIXES)]
    require(not unexpected, f"unexpected changed paths: {unexpected}")
    require(
        not any(fragment in path for path in paths for fragment in BLOCKED_CHANGED_FRAGMENTS),
        "downstream output path changed",
    )
    boundaries = authority["hard_boundaries"]
    require(
        boundaries["phase3_started"] is False
        and boundaries["authoritative_weather_processed"] is False,
        "Phase 3/weather boundary failed",
    )
    results.append("26 no Phase 3 weather outputs from this run=PASS")

    require(
        boundaries["authoritative_satellite_processed"] is False
        and boundaries["satellite_features_produced"] is False,
        "satellite boundary failed",
    )
    results.append("27 no satellite outputs from this run=PASS")

    require(
        boundaries["Prithvi_embeddings_extracted"] is False
        and boundaries["predictive_models_trained"] is False,
        "embedding/model boundary failed",
    )
    results.append("28 no embedding or model outputs from this run=PASS")

    require(
        boundaries["predictive_metrics_calculated"] is False
        and boundaries["significance_tests_calculated"] is False
        and boundaries["target_return_correlations_inspected"] is False,
        "predictive-result boundary failed",
    )
    results.append("29 no predictive metrics, correlations, or significance calculated=PASS")
    return results


def write_validation_report(results: list[str]) -> None:
    """Write the human-readable validation report before sealing it."""
    lines = [
        "# Global-Scope v3 Approval Validation Report",
        "",
        "The following gates were replayed by `scripts/validate_global_scope_v3_approval.py`.",
        "",
        *[f"- {result}" for result in results],
        "- 30 approval manifest replay succeeds=PASS",
        "",
        "`GLOBAL_SCOPE_V3_APPROVAL_VALIDATION=PASS`",
        "",
        (
            "This validation approves methodology only. It records no Phase 3 execution, "
            "authoritative weather/satellite processing, embeddings, models, predictive metrics, "
            "correlations, p-values, or significance tests."
        ),
    ]
    VALIDATION_REPORT.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def write_manifest() -> None:
    """Seal all v3 approval files except the manifest and sidecar themselves."""
    missing = sorted(relative for relative in NEW_FILES if not (ROOT / relative).is_file())
    require(not missing, f"v3 approval files missing: {missing}")
    hashes = {relative: sha256_path(ROOT / relative) for relative in sorted(NEW_FILES)}
    manifest = {
        "schema_version": 1,
        "phase": "pre_phase3_global_scope_v3_methodology_approval",
        "status": "APPROVED",
        "approver": "user",
        "approval_date": APPROVAL_DATE,
        "protocol_version": "1.0.2-global-scope-v3",
        "repository_head": EXPECTED_HEAD,
        "repository_branch": EXPECTED_BRANCH,
        "initial_repository_state_sha256": INITIAL_STATE_HASH,
        "prior_manifest_hashes": {
            "phase0": BASELINE_MANIFESTS["phase0"][1],
            "phase1": BASELINE_MANIFESTS["phase1"][1],
            "phase1b": BASELINE_MANIFESTS["phase1b"][1],
            "phase2": BASELINE_MANIFESTS["phase2"][1],
            "global_scope_review": ORIGINAL_REVIEW_MANIFEST_SHA256,
            "global_scope_finalization": FINALIZATION_MANIFEST_SHA256,
        },
        "methodology": {
            "us_top10": "unconditional_primary_confirmatory",
            "selective_global": "conditional_co_primary",
            "failed_global_gate": "secondary_or_exploratory",
            "primary_horizons": [1, 2, 4],
            "primary_family_size_if_global": 6,
            "primary_family_size_otherwise": 3,
            "multiplicity": "Holm_family_wise_error_rate",
        },
        "hard_boundaries": {
            "phase3_started": False,
            "authoritative_weather_processed": False,
            "authoritative_satellite_processed": False,
            "satellite_features_produced": False,
            "Prithvi_embeddings_extracted": False,
            "predictive_models_trained": False,
            "predictive_metrics_calculated": False,
            "target_return_correlations_inspected": False,
            "significance_tests_calculated": False,
        },
        "file_hashes": hashes,
        "validation_command": "uv run python scripts/validate_global_scope_v3_approval.py",
    }
    MANIFEST.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    SIDECAR.write_bytes(f"{sha256_path(MANIFEST)}  manifest.json\n".encode("ascii"))


def replay_approval_manifest() -> None:
    """Verify the approval manifest, sidecar, exact inventory, and every file hash."""
    require(MANIFEST.is_file() and SIDECAR.is_file(), "approval manifest or sidecar missing")
    expected = SIDECAR.read_text(encoding="ascii").split()[0]
    require(expected == sha256_path(MANIFEST), "approval manifest sidecar mismatch")
    manifest = load_json("artifacts/global_scope_v3_approval/manifest.json")
    require(
        manifest["status"] == "APPROVED" and manifest["approver"] == "user",
        "manifest approval invalid",
    )
    require(set(manifest["file_hashes"]) == NEW_FILES, "approval manifest inventory mismatch")
    replay_hash_mapping(manifest, "file_hashes")
    packet_files = {path.name for path in PACKET.iterdir() if path.is_file()}
    expected_packet = {
        Path(path).name
        for path in NEW_FILES
        if path.startswith("artifacts/global_scope_v3_approval/")
    } | {"manifest.json", "manifest.sha256"}
    require(
        packet_files == expected_packet,
        f"approval packet has missing/extra files: {sorted(packet_files ^ expected_packet)}",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal", action="store_true", help="write validation report, manifest, and sidecar"
    )
    return parser.parse_args()


def main() -> int:
    """Run validation and emit the required machine-readable final line."""
    args = parse_args()
    try:
        results = validate_pre_manifest()
        if args.seal:
            write_validation_report(results)
            write_manifest()
        replay_approval_manifest()
        results.append("30 approval manifest replay succeeds=PASS")
        print("\n".join(results))
        print("GLOBAL_SCOPE_V3_APPROVAL_VALIDATION=PASS")
        return 0
    except (
        V3ApprovalValidationError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"GLOBAL_SCOPE_V3_APPROVAL_VALIDATION=FAIL: {exc}", file=sys.stderr)
        print("GLOBAL_SCOPE_V3_APPROVAL_VALIDATION=FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
