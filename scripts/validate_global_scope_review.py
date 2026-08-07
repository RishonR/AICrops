"""Validate and seal the pre-Phase-3 global-scope review packet."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "artifacts/global_scope_review"
MANIFEST = REVIEW / "global_scope_review_manifest.json"
CHECKSUM = REVIEW / "global_scope_review_manifest.sha256"
EXPECTED_HEAD = "75605222323c684aba04b86afd4cfcd6c7011578"
EXPECTED_BRANCH = "research"
BASELINE_MANIFESTS = {
    "phase0": (
        ROOT / "artifacts/phase0/phase0_manifest.json",
        "ae1686b582b7d786cfba62743f76c58785c57bcbcddc5885196a870db6826d61",
    ),
    "phase1": (
        ROOT / "artifacts/phase1/phase1_manifest.json",
        "7ccde334a8ea00ce695af5d3d1a78dd1644e724a8b39e735c5d1b0a0cad74384",
    ),
    "phase1b": (
        ROOT / "artifacts/phase1_remediation/phase1_remediation_manifest.json",
        "51102dce85561b6f59c32206f2c6e9dc5e43974d752b0ef293b9d521238002cd",
    ),
    "phase2": (
        ROOT / "artifacts/phase2/phase2_manifest.json",
        "947a2f74f311907b3cfe721c3bc486c5ea70096d5ad414838af2172786e2e318",
    ),
}
REQUIRED_PACKET = {
    "pre_review_verification.txt",
    "global_corn_market_inventory.csv",
    "us_corn_state_coverage.csv",
    "international_subregions.csv",
    "market_relevance_framework.md",
    "region_feasibility_matrix.csv",
    "global_maize_mask_feasibility.csv",
    "global_maize_mask_report.md",
    "global_corn_crop_calendars.csv",
    "crop_calendar_design.md",
    "satellite_sampling_framework.md",
    "weight_learning_design.md",
    "global_control_framework.md",
    "dimensionality_budget.md",
    "computational_feasibility.md",
    "design_comparison.md",
    "recommended_global_design.md",
    "proposed_selection_rule.yaml",
    "global_scope_review_report.md",
}
EXTERNAL_REVIEW_FILES = {
    "configs/global_scope_amendment_PROPOSED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_PROPOSED.md",
    "scripts/build_global_scope_review.py",
    "scripts/validate_global_scope_review.py",
}
ALLOWED_CHANGED_PREFIXES = (
    "artifacts/global_scope_review/",
    "configs/global_scope_amendment_PROPOSED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_PROPOSED.md",
    "scripts/build_global_scope_review.py",
    "scripts/validate_global_scope_review.py",
)
BLOCKED_CHANGED_FRAGMENTS = (
    "artifacts/phase3/",
    "artifacts/phase4/",
    "data/processed/weather",
    "data/processed/satellite",
    "embeddings",
    "models/",
    "experiments/",
)


class ReviewValidationError(RuntimeError):
    """Raised when the review packet violates a required gate."""


def sha256_path(path: Path) -> str:
    """Return SHA-256 for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    """Run git and return normalized stdout."""
    completed = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def require(condition: bool, message: str) -> None:
    """Raise a validation error when *condition* is false."""
    if not condition:
        raise ReviewValidationError(message)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping and reject non-mapping documents."""
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"YAML root is not a mapping: {path}")
    return value


def verify_hash_map(document: dict[str, Any], key: str) -> None:
    """Verify every repository-relative path in a manifest hash mapping."""
    values = document.get(key, {})
    require(isinstance(values, dict), f"manifest {key} is not a mapping")
    for relative, expected in values.items():
        path = ROOT / relative
        require(path.is_file(), f"sealed prior-phase file missing: {relative}")
        require(sha256_path(path) == expected, f"sealed prior-phase file changed: {relative}")


def verify_prior_phases() -> None:
    """Verify Phase 0, Phase 1, Phase 1B, and Phase 2 manifests and payloads."""
    hash_keys = {
        "phase0": ("deliverable_hashes",),
        "phase1": (
            "authoritative_artifact_hashes",
            "raw_file_hashes",
        ),
        "phase1b": ("authoritative_output_hashes", "raw_file_hashes"),
        "phase2": ("output_hashes",),
    }
    for phase, (path, expected) in BASELINE_MANIFESTS.items():
        require(sha256_path(path) == expected, f"{phase} manifest changed")
        document = json.loads(path.read_text(encoding="utf-8"))
        for key in hash_keys[phase]:
            verify_hash_map(document, key)


def changed_paths() -> list[str]:
    """Return modified/untracked paths from porcelain status."""
    rows = git("status", "--porcelain=v1", "-uall").splitlines()
    return [row[3:].replace("\\", "/") for row in rows if len(row) >= 4]


def write_manifest() -> None:
    """Write the deterministic review manifest and checksum sidecar."""
    files = sorted(REQUIRED_PACKET)
    external = sorted(EXTERNAL_REVIEW_FILES)
    for name in files:
        require((REVIEW / name).is_file(), f"required review file missing: {name}")
    for relative in external:
        require((ROOT / relative).is_file(), f"required external review file missing: {relative}")
    market = pd.read_csv(REVIEW / "global_corn_market_inventory.csv")
    states = pd.read_csv(REVIEW / "us_corn_state_coverage.csv")
    document = {
        "schema_version": 1,
        "status": "PROPOSED_UNAPPROVED",
        "phase": "pre_phase3_global_scope_review",
        "repository_head": git("rev-parse", "HEAD"),
        "repository_branch": git("branch", "--show-current"),
        "base_protocol_version": "1.0.0-phase0",
        "approved_phase1_amendment_version": "1.0.1-phase1b-settlement-amendment",
        "current_frozen_geography": ["Iowa", "Illinois", "Nebraska", "Minnesota"],
        "proposed_US_top10": [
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
        ],
        "provisional_global_geographies": [
            "United States",
            "China",
            "Brazil",
            "European Union",
            "Argentina",
            "Ukraine",
        ],
        "selection_metrics": {
            "production_threshold": 0.70,
            "export_threshold": 0.80,
            "revised_feasibility_production_share": 0.7813835462,
            "revised_feasibility_TY_export_share": 0.8523297084,
            "revised_feasibility_TY_import_share": 0.1463769227,
            "US_top4_2015_share": float(states["top_4_coverage"].iloc[0]),
            "US_top10_2015_share": float(states["top_10_coverage"].iloc[0]),
            "US_top15_2015_share": float(states["top_15_coverage"].iloc[0]),
        },
        "table_counts": {
            "market_inventory_rows": len(market),
            "market_inventory_countries": int(market["Country_Name"].nunique()),
            "market_inventory_years": sorted(int(x) for x in market["Market_Year"].unique()),
            "US_state_rows": len(states),
            "international_subregion_rows": len(
                pd.read_csv(REVIEW / "international_subregions.csv")
            ),
            "region_feasibility_rows": len(pd.read_csv(REVIEW / "region_feasibility_matrix.csv")),
        },
        "prior_phase_manifest_hashes": {
            phase: expected for phase, (_, expected) in BASELINE_MANIFESTS.items()
        },
        "review_file_hashes": {
            f"artifacts/global_scope_review/{name}": sha256_path(REVIEW / name) for name in files
        }
        | {relative: sha256_path(ROOT / relative) for relative in external},
        "hard_boundaries": {
            "no_weather_processing": True,
            "no_satellite_processing": True,
            "no_model_training": True,
            "no_significance_testing": True,
            "no_target_return_selection": True,
            "no_target_return_weight_fitting": True,
            "phase3_started": False,
            "user_approval_required": True,
            "amendment_approved": False,
        },
        "validation_command": "uv run python scripts/validate_global_scope_review.py",
    }
    MANIFEST.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    CHECKSUM.write_text(
        f"{sha256_path(MANIFEST)}  global_scope_review_manifest.json\n", encoding="ascii"
    )


def validate() -> list[str]:
    """Run all 20 requested methodological and invariance checks."""
    lines: list[str] = []
    require(git("rev-parse", "HEAD") == EXPECTED_HEAD, "repository HEAD changed")
    require(git("branch", "--show-current") == EXPECTED_BRANCH, "repository branch changed")
    verify_prior_phases()
    lines.append("1-4 prior_phase_invariance=PASS")

    paths = changed_paths()
    review_paths = [path for path in paths if path.startswith(ALLOWED_CHANGED_PREFIXES)]
    disallowed = [
        path
        for path in paths
        if path.startswith(
            (
                "artifacts/phase0/",
                "artifacts/phase1/",
                "artifacts/phase1_remediation/",
                "artifacts/phase2/",
            )
        )
    ]
    require(not disallowed, f"prior-phase paths changed: {disallowed}")
    blocked = [
        path
        for path in paths
        if any(fragment in path.lower() for fragment in BLOCKED_CHANGED_FRAGMENTS)
    ]
    require(not blocked, f"blocked Phase 3/4/model output changed: {blocked}")
    require(review_paths, "no review outputs found")
    lines.append("5-7 no_phase3_phase4_model_outputs=PASS")

    config = load_yaml(ROOT / "configs/global_scope_amendment_PROPOSED.yaml")
    rule = load_yaml(REVIEW / "proposed_selection_rule.yaml")
    amendment = (
        ROOT / "docs/protocol_amendments/global_geography_and_weighting_amendment_PROPOSED.md"
    ).read_text(encoding="utf-8")
    report = (REVIEW / "global_scope_review_report.md").read_text(encoding="utf-8")
    relevance = (REVIEW / "market_relevance_framework.md").read_text(encoding="utf-8")
    sampling = (REVIEW / "satellite_sampling_framework.md").read_text(encoding="utf-8")
    weights = (REVIEW / "weight_learning_design.md").read_text(encoding="utf-8")
    dimension = (REVIEW / "dimensionality_budget.md").read_text(encoding="utf-8")

    require(
        config["status"] == "PROPOSED_UNAPPROVED" and config["approved"] is False,
        "amendment is not unapproved",
    )
    require(
        config["selection_rule"]["target_outcomes_permitted"] is False, "target outcomes permitted"
    )
    require(
        rule["selection_rule"]["outcome_prohibition"].startswith("no futures"),
        "selection outcome prohibition missing",
    )
    require(
        config["fixed_weight_rules"]["realized_2017_2025_values_allowed"] is False,
        "future realized weights permitted",
    )
    lines.append("8-11 target_blind_selection_weights_and_unapproved_status=PASS")

    require(
        config["US_states"]["original_robustness"] == ["Iowa", "Illinois", "Nebraska", "Minnesota"],
        "original four states not preserved",
    )
    require(
        "GLOBAL_PRODUCTION_CONDITION" in amendment and "GLOBAL_EXPORTER_CONDITION" in amendment,
        "weight summaries not distinct",
    )
    require(
        "Corn density" in amendment and "Economic weights are separate" in amendment,
        "sampling/economic separation missing",
    )
    require(
        config["learned_weight_policy"]["status"] == "exploratory_secondary",
        "learned weights not secondary",
    )
    require(
        config["learned_weight_policy"]["training_fold_only"] is True,
        "learned weights not fold-only",
    )
    lines.append("12-15 robustness_and_weight_separation=PASS")

    masks = pd.read_csv(REVIEW / "global_maize_mask_feasibility.csv")
    calendars = pd.read_csv(REVIEW / "global_corn_crop_calendars.csv")
    require(
        not masks.empty
        and set(masks["classification"]).issubset(
            {
                "annual_maize_mask_available",
                "static_maize_mask_only",
                "generic_cropland_only",
                "no_defensible_mask",
            }
        ),
        "mask feasibility invalid",
    )
    require(
        not calendars.empty and calendars["multiple_crop_cycles"].any(),
        "multiple crop calendars missing",
    )
    require(
        "Hard cap" in amendment and "32" in dimension and "48" in dimension,
        "feature budget missing",
    )
    lines.append("16-18 masks_calendars_dimensionality=PASS")

    feasibility = pd.read_csv(REVIEW / "region_feasibility_matrix.csv")
    required_columns = {
        "country",
        "subregion",
        "spatial_resolution",
        "recommended_primary",
        "recommended_secondary",
        "inclusion_rationale",
        "exclude_reason",
    }
    require(required_columns.issubset(feasibility.columns), "region rationale columns missing")
    require(
        feasibility["recommended_primary"].notna().all(),
        "recommended region lacks primary decision",
    )
    require(
        feasibility["inclusion_rationale"].str.len().gt(20).all(),
        "recommended region lacks explicit inclusion rationale",
    )
    require(
        feasibility["exclude_reason"].notna().all(),
        "recommended region lacks explicit limitation/rationale",
    )
    lines.append("19 region_inclusion_rationale=PASS")

    require(MANIFEST.is_file() and CHECKSUM.is_file(), "manifest/checksum missing")
    expected_checksum = CHECKSUM.read_text(encoding="ascii").split()[0]
    require(sha256_path(MANIFEST) == expected_checksum, "manifest sidecar checksum failed")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for relative, expected in manifest["review_file_hashes"].items():
        require(
            sha256_path(ROOT / relative) == expected,
            f"review artifact changed after sealing: {relative}",
        )
    require("PROPOSED / UNAPPROVED" in amendment, "proposed amendment status missing")
    require("Phase 3 remains blocked" in report, "Phase 3 block missing")
    require(
        "production_share" in relevance and "export_share" in relevance,
        "market relevance channels missing",
    )
    require("Corn density" in sampling, "density sampling policy missing")
    require("fold" in weights, "fold-only learned-weight policy missing")
    lines.append("20 manifest_checksum_and_packet_semantics=PASS")
    return lines


def parse_args() -> argparse.Namespace:
    """Parse arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-manifest", action="store_true", help="seal the current packet before validation"
    )
    return parser.parse_args()


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    try:
        if args.write_manifest:
            write_manifest()
        for line in validate():
            print(line)
        print("GLOBAL_SCOPE_REVIEW_VALIDATION=PASS")
        return 0
    except (
        ReviewValidationError,
        FileNotFoundError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        print(f"GLOBAL_SCOPE_REVIEW_VALIDATION_ERROR={exc}")
        print("GLOBAL_SCOPE_REVIEW_VALIDATION=FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
