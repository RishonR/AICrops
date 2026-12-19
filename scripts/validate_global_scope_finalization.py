"""Validate and seal the final pre-Phase-3 global-scope finalization."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from build_global_scope_finalization import build_selection, read_corn_baseline, sha256_path

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "artifacts/global_scope_finalization"
MANIFEST = PACKET / "manifest.json"
SIDECAR = PACKET / "manifest.sha256"
EXPECTED_HEAD = "e2cb8cc8fcd34411f086f7f777e421b2cbda93df"
EXPECTED_BRANCH = "research"
PSD_SHA256 = "df2d7f2629168fab415eed516defef402def560465b61cbaa69d13042a19bfaa"
ORIGINAL_REVIEW_MANIFEST_SHA256 = "bdc9cc02d5b31958c480924096027b406da3bd4c6d6f4d090ef13dfa7157d9ce"
ORIGINAL_V1_HASHES = {
    "docs/protocol_amendments/global_geography_and_weighting_amendment_PROPOSED.md": (
        "8d301cb70f197e5b0a0f1012b56e77a16c2561e4989dec38602fc4ac41a5ca4b"
    ),
    "configs/global_scope_amendment_PROPOSED.yaml": (
        "28e6f32f5efcd6d7b70528335239864d8f468437988d92dffcee96a2c6bd9058"
    ),
}
BASELINE_MANIFESTS = {
    "phase0": (
        ROOT / "artifacts/phase0/phase0_manifest.json",
        "ae1686b582b7d786cfba62743f76c58785c57bcbcddc5885196a870db6826d61",
        ("deliverable_hashes",),
    ),
    "phase1": (
        ROOT / "artifacts/phase1/phase1_manifest.json",
        "7ccde334a8ea00ce695af5d3d1a78dd1644e724a8b39e735c5d1b0a0cad74384",
        ("authoritative_artifact_hashes", "raw_file_hashes"),
    ),
    "phase1_remediation": (
        ROOT / "artifacts/phase1_remediation/phase1_remediation_manifest.json",
        "51102dce85561b6f59c32206f2c6e9dc5e43974d752b0ef293b9d521238002cd",
        ("authoritative_output_hashes", "raw_file_hashes"),
    ),
    "phase2": (
        ROOT / "artifacts/phase2/phase2_manifest.json",
        "947a2f74f311907b3cfe721c3bc486c5ea70096d5ad414838af2172786e2e318",
        ("output_hashes",),
    ),
}
REQUIRED_PACKET = {
    "precheck.txt",
    "dec2016_psd_source_audit.md",
    "frozen_global_selection.csv",
    "frozen_production_weights.csv",
    "frozen_export_weights.csv",
    "foreign_mask_gate.csv",
    "foreign_mask_policy.md",
    "satellite_normal_anomaly_design.md",
    "satellite_placebo_design.md",
    "revised_geographic_hierarchy.md",
    "finalization_report.md",
}
EXTERNAL_FILES = {
    "configs/global_scope_amendment_v2_PROPOSED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v2_PROPOSED.md",
    "scripts/build_global_scope_finalization.py",
    "scripts/validate_global_scope_finalization.py",
}
ALLOWED_CHANGED_PREFIXES = (
    ".hermes/tmp/psd_grains_pulses_csv_2016_12.zip",
    "artifacts/global_scope_finalization/",
    "configs/global_scope_amendment_v2_PROPOSED.yaml",
    "docs/protocol_amendments/global_geography_and_weighting_amendment_v2_PROPOSED.md",
    "scripts/build_global_scope_finalization.py",
    "scripts/validate_global_scope_finalization.py",
)
BLOCKED_FRAGMENTS = (
    "artifacts/phase3/",
    "artifacts/phase4/",
    "data/processed/weather",
    "data/processed/satellite",
    "embeddings/",
    "models/",
    "experiments/",
)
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
UNION = ["United States", "China", "Brazil", "European Union", "Argentina", "Ukraine"]
MASK_CLASSES = {
    "ANNUAL_CORN_MASK",
    "PRESTUDY_STATIC_MAIZE_SUPPORT",
    "GENERIC_CROPLAND_ONLY",
    "UNUSABLE",
}


class FinalizationValidationError(RuntimeError):
    """Raised when a mandatory finalization gate fails."""


def require(condition: bool, message: str) -> None:
    """Raise an informative validation error if *condition* is false."""
    if not condition:
        raise FinalizationValidationError(message)


def git(*args: str) -> str:
    """Run git and return normalized standard output."""
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"YAML root is not a mapping: {path}")
    return value


def verify_hash_mapping(document: dict[str, Any], key: str) -> None:
    """Replay a repository-relative manifest hash mapping."""
    values = document.get(key, {})
    require(isinstance(values, dict), f"manifest field is not a mapping: {key}")
    for relative, expected in values.items():
        path = ROOT / relative
        require(path.is_file(), f"sealed file missing: {relative}")
        require(sha256_path(path) == expected, f"sealed file changed: {relative}")


def verify_prior_phases() -> None:
    """Replay Phase 0-2 manifest and payload identities."""
    for phase, (path, expected, keys) in BASELINE_MANIFESTS.items():
        require(sha256_path(path) == expected, f"{phase} manifest changed")
        document = json.loads(path.read_text(encoding="utf-8"))
        for key in keys:
            verify_hash_mapping(document, key)


def verify_original_review() -> None:
    """Replay the entire original review packet and v1 proposal identities."""
    original_manifest = ROOT / "artifacts/global_scope_review/global_scope_review_manifest.json"
    original_sidecar = ROOT / "artifacts/global_scope_review/global_scope_review_manifest.sha256"
    require(
        sha256_path(original_manifest) == ORIGINAL_REVIEW_MANIFEST_SHA256,
        "original global-scope manifest changed",
    )
    require(
        original_sidecar.read_text(encoding="ascii").split()[0] == ORIGINAL_REVIEW_MANIFEST_SHA256,
        "original global-scope sidecar changed",
    )
    document = json.loads(original_manifest.read_text(encoding="utf-8"))
    for relative, expected in document["review_file_hashes"].items():
        require(sha256_path(ROOT / relative) == expected, f"original review changed: {relative}")
    for relative, expected in ORIGINAL_V1_HASHES.items():
        require(sha256_path(ROOT / relative) == expected, f"v1 proposal changed: {relative}")


def changed_paths() -> list[str]:
    """Return normalized modified and untracked paths."""
    rows = git("status", "--porcelain=v1", "-uall").splitlines()
    return [row[3:].replace("\\", "/") for row in rows if len(row) >= 4]


def verify_source_replay(archive: Path) -> None:
    """Recompute selection from the verified historical PSD archive."""
    require(archive.is_file(), f"PSD archive missing: {archive}")
    require(sha256_path(archive) == PSD_SHA256, "PSD archive SHA-256 mismatch")
    expected = build_selection(read_corn_baseline(archive))
    files = (
        "frozen_global_selection.csv",
        "frozen_production_weights.csv",
        "frozen_export_weights.csv",
    )
    for name, calculated in zip(files, expected, strict=True):
        sealed = pd.read_csv(PACKET / name)
        calculated["source_archive_sha256"] = PSD_SHA256
        pd.testing.assert_frame_equal(
            sealed.reset_index(drop=True),
            calculated.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-13,
            atol=1e-13,
        )


def write_manifest() -> None:
    """Write a deterministic manifest covering packet and external proposal files."""
    for name in REQUIRED_PACKET:
        require((PACKET / name).is_file(), f"required packet file missing: {name}")
    for relative in EXTERNAL_FILES:
        require((ROOT / relative).is_file(), f"required external file missing: {relative}")
    selection = pd.read_csv(PACKET / "frozen_global_selection.csv")
    chosen = selection.loc[selection["selected_union"]]
    manifest = {
        "schema_version": 1,
        "status": "PROPOSED_UNAPPROVED",
        "phase": "final_pre_phase3_global_scope_finalization",
        "repository_head": git("rev-parse", "HEAD"),
        "repository_branch": git("branch", "--show-current"),
        "source": {
            "name": "USDA FAS PSD December 2016 grains archive",
            "sha256": PSD_SHA256,
            "last_modified_utc": "2016-12-09T17:05:49Z",
            "official_url": (
                "https://apps.fas.usda.gov/psdonline/downloads/archives/2016/12/"
                "psd_grains_pulses_csv.zip"
            ),
            "immutable_fallback_url": (
                "https://web.archive.org/web/20250217083028id_/https://apps.fas.usda.gov/"
                "psdonline/downloads/archives/2016/12/psd_grains_pulses_csv.zip"
            ),
        },
        "selection": {
            "baseline_market_years": [2013, 2014, 2015],
            "minimum_valid_years": 2,
            "production_threshold": 0.70,
            "ty_export_threshold": 0.80,
            "union": UNION,
            "production_coverage": float(chosen["production_world_share"].sum()),
            "ty_export_coverage": float(chosen["export_world_share"].sum()),
        },
        "design": {
            "primary_satellite_geography": TOP10,
            "required_robustness": TOP10[:4],
            "global_extension": "high_priority_secondary_subject_to_target_blind_gate",
            "learned_reweighting": "exploratory_only",
        },
        "prior_phase_manifest_hashes": {
            phase: expected for phase, (_, expected, _) in BASELINE_MANIFESTS.items()
        },
        "original_global_scope_manifest_sha256": ORIGINAL_REVIEW_MANIFEST_SHA256,
        "file_hashes": {
            **{
                f"artifacts/global_scope_finalization/{name}": sha256_path(PACKET / name)
                for name in sorted(REQUIRED_PACKET)
            },
            **{relative: sha256_path(ROOT / relative) for relative in sorted(EXTERNAL_FILES)},
        },
        "hard_boundaries": {
            "phase3_started": False,
            "authoritative_weather_processed": False,
            "authoritative_satellite_processed": False,
            "satellite_features_produced": False,
            "prithvi_embeddings_extracted": False,
            "predictive_model_trained": False,
            "predictive_performance_calculated": False,
            "target_return_correlations_inspected": False,
            "futures_outcomes_used_for_selection": False,
            "amendment_approved": False,
            "user_approval_required": True,
        },
        "validation_command": "uv run python scripts/validate_global_scope_finalization.py",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    SIDECAR.write_bytes(f"{sha256_path(MANIFEST)}  manifest.json\n".encode("ascii"))


def validate() -> list[str]:
    """Execute the 20 requested finalization gates."""
    lines: list[str] = []
    require(git("rev-parse", "HEAD") == EXPECTED_HEAD, "repository HEAD changed unexpectedly")
    require(git("branch", "--show-current") == EXPECTED_BRANCH, "repository branch changed")
    verify_prior_phases()
    verify_original_review()
    lines.append("1 prior_artifact_and_original_review_invariance=PASS")

    paths = changed_paths()
    disallowed = [path for path in paths if not path.startswith(ALLOWED_CHANGED_PREFIXES)]
    blocked = [
        path for path in paths if any(fragment in path.lower() for fragment in BLOCKED_FRAGMENTS)
    ]
    require(not disallowed, f"unexpected changed paths: {disallowed}")
    require(not blocked, f"blocked Phase 3/model paths changed: {blocked}")

    config = load_yaml(ROOT / "configs/global_scope_amendment_v2_PROPOSED.yaml")
    amendment = (
        ROOT / "docs/protocol_amendments/global_geography_and_weighting_amendment_v2_PROPOSED.md"
    ).read_text(encoding="utf-8")
    report = (PACKET / "finalization_report.md").read_text(encoding="utf-8")
    policy = (PACKET / "foreign_mask_policy.md").read_text(encoding="utf-8")
    normal = (PACKET / "satellite_normal_anomaly_design.md").read_text(encoding="utf-8")
    placebos = (PACKET / "satellite_placebo_design.md").read_text(encoding="utf-8")

    require(config["status"] == "PROPOSED_UNAPPROVED", "v2 status is not proposed")
    require(config["active"] is False and config["approval"]["approved"] is False, "v2 activated")
    require("PROPOSED_UNAPPROVED" in amendment, "human amendment status missing")
    lines.append("2-3_original_review_preserved_and_v2_unapproved=PASS")

    boundaries = config["prohibitions"]
    require(all(boundaries.values()), "one or more finalization prohibitions disabled")
    for phrase in (
        "did not process authoritative weather",
        "retrieve/process satellite imagery",
        "extract Prithvi embeddings",
        "train or score a model",
        "inspect futures-return correlations",
    ):
        require(phrase in report, f"hard-boundary attestation missing: {phrase}")
    lines.append("4-8_no_weather_satellite_embeddings_models_or_outcome_selection=PASS")

    selection = pd.read_csv(PACKET / "frozen_global_selection.csv")
    chosen = selection.loc[selection["selected_union"]]
    require(chosen["Country_Name"].tolist() == UNION, "frozen union mismatch")
    require(set(selection["source_archive_sha256"]) == {PSD_SHA256}, "PSD source hash mismatch")
    require(
        abs(chosen["production_world_share"].sum() - 0.7803987966835623) < 1e-12,
        "production coverage mismatch",
    )
    require(
        abs(chosen["export_world_share"].sum() - 0.8555945778048374) < 1e-12,
        "export coverage mismatch",
    )
    require(
        selection.loc[selection["selected_union"], "production_valid_years"].ge(2).all(),
        "production baseline coverage failed",
    )
    require(
        selection.loc[selection["selected_union"], "export_valid_years"].ge(2).all(),
        "export baseline coverage failed",
    )
    lines.append("9_exact_historical_psd_selection=PASS")

    require(
        [row["name"] for row in config["primary_satellite_geography"]["states"]] == TOP10,
        "primary U.S. top-10 mismatch",
    )
    require(config["required_robustness"]["states"] == TOP10[:4], "four-state robustness mismatch")
    require(
        config["selective_global_satellite_extension"]["role"]
        == "prespecified_high_priority_secondary",
        "global satellite extension not secondary",
    )
    require(
        config["selective_global_satellite_extension"]["default_status"] == "PENDING_NOT_ADMITTED",
        "foreign region admitted before gate",
    )
    lines.append("10-11_primary_top10_and_secondary_global_gate=PASS")

    gates = pd.read_csv(PACKET / "foreign_mask_gate.csv")
    require(set(gates["mask_classification"]).issubset(MASK_CLASSES), "invalid mask class")
    static_rows = gates["mask_classification"].eq("PRESTUDY_STATIC_MAIZE_SUPPORT")
    require(
        (~gates.loc[static_rows, "annual_field_claim_permitted"]).all(),
        "static support permits annual claim",
    )
    require(
        (~gates.loc[static_rows, "future_crop_map_backfill_permitted"]).all(),
        "future-map backfill permitted",
    )
    require(
        gates.loc[static_rows, "required_feature_language"]
        .eq("satellite condition of historically maize-intensive producing landscapes")
        .all(),
        "static-support semantics mismatch",
    )
    require(
        "all conditions pass" in policy and "No partial or favorable-outcome override" in policy,
        "deterministic gate incomplete",
    )
    lines.append("12_static_support_and_foreign_gate_semantics=PASS")

    for token in ("ABSOLUTE_CONDITION", "EXPECTED_CONDITION", "CONDITION_ANOMALY"):
        require(token in normal, f"satellite feature family missing: {token}")
    require("outer training set" in normal, "fold-safe expected condition missing")
    require("leave-one-crop-year-out" in normal, "training-row cross-fitting missing")
    require(
        "2017–2025 full-sample climatology" in normal, "full-sample climatology prohibition missing"
    )
    lines.append("13-14_absolute_expected_anomaly_and_fold_safety=PASS")

    for token in (
        "Expected-condition-only",
        "Same-region/same-stage wrong-year",
        "Within-region/stage year shuffle",
    ):
        require(token in placebos, f"placebo missing: {token}")
    require(config["placebos"]["shuffle_seed"] == 1729, "placebo seed mismatch")
    lines.append("15_shortcut_placebos_frozen=PASS")

    context = set(config["m2_context"]["deterministic_context"])
    require(
        {"week_and_season", "crop_stage", "crop_season_identity", "market_information"}.issubset(
            context
        ),
        "M2 deterministic context incomplete",
    )
    require(
        config["m3"]["definition"] == "M2_plus_interpretable_current_satellite_information",
        "M3 definition mismatch",
    )
    require(
        config["m4"]["definition"] == "M2_plus_frozen_prithvi_representations",
        "M4 definition mismatch",
    )
    require(config["m4"]["prithvi_fine_tuning"] == "prohibited", "Prithvi fine-tuning permitted")
    lines.append("16_m2_context_and_m3_m4_definitions=PASS")

    production = pd.read_csv(PACKET / "frozen_production_weights.csv")
    exports = pd.read_csv(PACKET / "frozen_export_weights.csv")
    require(
        abs(production["fixed_production_weight"].sum() - 1.0) < 1e-12,
        "production weights do not sum to one",
    )
    require(
        abs(exports["fixed_export_weight"].sum() - 1.0) < 1e-12, "export weights do not sum to one"
    )
    require(
        config["weighting"]["production_and_export_weights_separate"] is True,
        "economic weights conflated",
    )
    learned = config["weighting"]["learned_adjustment"]
    require(
        learned["status"] == "exploratory_only" and learned["training_fold_only"] is True,
        "learned weights not exploratory/fold-only",
    )
    lines.append("17-18_fixed_weight_separation_and_exploratory_learning=PASS")

    require(
        config["crop_calendars"]["crop_stage_distinct_from_calendar_week"] is True,
        "crop stage/calendar conflated",
    )
    require(len(config["crop_calendars"]["required_systems"]) == 7, "crop systems incomplete")
    dimensions = config["dimensionality"]
    require(
        dimensions
        == {
            "global_m2_additions_max": 16,
            "m3_satellite_increment_max": 32,
            "m4_reduced_embedding_block_max": 24,
            "confirmatory_new_nonmarket_variables_max": 48,
            "country_band_stage_week_explosion": "prohibited",
        },
        "dimensionality limits changed",
    )
    lines.append("19-20_crop_calendar_and_dimensionality=PASS")

    require(MANIFEST.is_file() and SIDECAR.is_file(), "manifest or sidecar missing")
    expected = SIDECAR.read_text(encoding="ascii").split()[0]
    require(sha256_path(MANIFEST) == expected, "manifest sidecar mismatch")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    require(manifest["status"] == "PROPOSED_UNAPPROVED", "manifest approval status invalid")
    for relative, expected_hash in manifest["file_hashes"].items():
        require(
            sha256_path(ROOT / relative) == expected_hash,
            f"sealed finalization file changed: {relative}",
        )
    lines.append("manifest_and_packet_replay=PASS")
    return lines


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--psd-archive", type=Path)
    return parser.parse_args()


def main() -> int:
    """Run source replay, optional sealing, and validation."""
    args = parse_args()
    try:
        if args.psd_archive is not None:
            verify_source_replay(args.psd_archive)
            print("DEC2016_PSD_SOURCE_REPLAY=PASS")
        if args.write_manifest:
            require(args.psd_archive is not None, "--write-manifest requires --psd-archive")
            write_manifest()
        for line in validate():
            print(line)
        print("GLOBAL_SCOPE_FINALIZATION_VALIDATION=PASS")
        return 0
    except (
        FinalizationValidationError,
        AssertionError,
        FileNotFoundError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        print(f"GLOBAL_SCOPE_FINALIZATION_VALIDATION_ERROR={exc}")
        print("GLOBAL_SCOPE_FINALIZATION_VALIDATION=FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
