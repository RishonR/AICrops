"""Independent validator for Phase 4A satellite-source feasibility."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase4a"
ALLOWED_READINESS = {"pass", "pass_with_documented_limitations", "blocked", "not_applicable"}
FORBIDDEN_GATE_COLUMNS = (
    "target",
    "return",
    "rmse",
    "mae",
    "r2",
    "correlation",
    "directional_accuracy",
    "feature_importance",
    "p_value",
    "prediction",
)


def digest(path: Path) -> str:
    """Return SHA-256 of persisted bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: object, message: str) -> None:
    """Raise a fail-closed validation exception."""

    if not bool(condition):
        raise RuntimeError(message)


def replay_payloads(manifest_path: Path, key: str) -> None:
    """Replay one predecessor manifest's payload map."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(key in manifest and manifest[key], f"empty predecessor manifest: {manifest_path}")
    for relative, expected in manifest[key].items():
        path = ROOT / relative
        require(path.is_file(), f"missing predecessor payload: {relative}")
        require(digest(path) == expected, f"changed predecessor payload: {relative}")


def validate_authority_and_predecessors() -> list[str]:
    """Verify approved v3 authority and Phase 3/3B readiness/invariance."""

    authority = yaml.safe_load(
        (ROOT / "configs/global_scope_amendment_v3_APPROVED.yaml").read_text(encoding="utf-8")
    )
    require(authority["status"] == "APPROVED" and authority["approved"], "v3 not approved")
    require(authority["active"] and authority["outcome_blind"], "v3 authority not active/blind")
    require(
        authority["foreign_satellite_feasibility_gate"]["minimum_active_stage_week_coverage"]
        == 0.80,
        "80% threshold drift",
    )
    require(
        authority["foreign_satellite_feasibility_gate"][
            "maximum_consecutive_missing_vegetative_or_reproductive_weeks"
        ]
        == 4,
        "missing-week threshold drift",
    )
    require(
        authority["foreign_satellite_feasibility_gate"][
            "minimum_retained_static_maize_support_weight"
        ]
        == 0.70,
        "retained-support threshold drift",
    )
    require(authority["dimensionality_limits"]["M3_satellite_increment"] == 32, "M3 limit drift")
    require(
        authority["dimensionality_limits"]["M4_reduced_embedding_block"] == 24, "M4 limit drift"
    )

    specs = (
        (ROOT / "artifacts/phase2/phase2_manifest.json", "output_hashes"),
        (
            ROOT / "artifacts/global_scope_review/global_scope_review_manifest.json",
            "review_file_hashes",
        ),
        (ROOT / "artifacts/global_scope_finalization/manifest.json", "file_hashes"),
        (ROOT / "artifacts/global_scope_v3_approval/manifest.json", "file_hashes"),
        (ROOT / "artifacts/phase3/phase3_manifest.json", "file_hashes"),
        (ROOT / "artifacts/phase3_remediation/manifest.json", "file_hashes"),
    )
    for manifest_path, key in specs:
        replay_payloads(manifest_path, key)

    phase3 = subprocess.run(
        [sys.executable, "scripts/validate_phase3_controls.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    require(phase3.returncode == 0, f"Phase 3 replay failed: {phase3.stdout}{phase3.stderr}")
    require(
        phase3.stdout.rstrip().endswith("PHASE3_CONTROL_DATA_VALIDATION=PASS"),
        "Phase 3 final line invalid",
    )
    remediation = subprocess.run(
        [sys.executable, "scripts/validate_phase3_remediation.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    require(
        remediation.returncode == 0,
        f"Phase 3B replay failed: {remediation.stdout}{remediation.stderr}",
    )
    require(
        remediation.stdout.rstrip().endswith("PHASE3_REMEDIATION_VALIDATION=PASS"),
        "Phase 3B final line invalid",
    )
    phase3_decision = json.loads(
        (ROOT / "artifacts/phase3_remediation/final_readiness_decision.json").read_text(
            encoding="utf-8"
        )
    )
    require(
        phase3_decision["phase4_us_authorization"] in {"pass", "pass_with_documented_limitations"},
        "Phase 3 U.S. authorization absent",
    )
    features = pd.read_csv(ROOT / "artifacts/phase3_remediation/final_model_ready_features.csv")
    require(len(features) == 13 and features.feature_name.is_unique, "Phase 3 feature freeze drift")
    return ["governing_v3_authority=pass", "phase3_phase3b_and_prior_invariance=pass"]


def validate_sources_and_timing() -> list[str]:
    """Verify source authority, exact complete-week timing, and CDL authority."""

    matrix = pd.read_csv(OUT / "satellite_source_matrix.csv")
    require(len(matrix) >= 3, "source matrix incomplete")
    primary = matrix[matrix.verdict == "PRIMARY_COMMON_BAND_SOURCE"]
    require(len(primary) == 1, "single primary source not frozen")
    require(
        "HLSS30" in primary.iloc[0].collection_id and "HLSL30" in primary.iloc[0].collection_id,
        "HLS identity invalid",
    )
    sentinel = matrix[matrix.candidate.str.contains("Sentinel-2 SR Harmonized", regex=False)]
    require(
        len(sentinel) == 1 and "2017-2018" in sentinel.iloc[0]["2017_2025_coverage"],
        "Sentinel early-coverage limitation absent",
    )

    timing = pd.read_csv(OUT / "satellite_timing_windows.csv")
    calendar = pd.read_parquet(ROOT / "data/processed/december_weekly_calendar.parquet")
    require(len(timing) == len(calendar) == 242, "timing origin count mismatch")
    require(timing.week_id.is_unique, "duplicate timing origin")
    current = pd.to_datetime(timing.week_id)
    primary_start = pd.to_datetime(timing.primary_window_start_inclusive)
    primary_cutoff = pd.to_datetime(timing.primary_allowed_cutoff_exclusive, utc=True)
    robustness_start = pd.to_datetime(timing.two_week_window_start_inclusive)
    robustness_cutoff = pd.to_datetime(timing.two_week_allowed_cutoff_exclusive, utc=True)
    origin = pd.to_datetime(timing.forecast_origin_timestamp, utc=True)
    require(((current - primary_start).dt.days == 7).all(), "one-week window drift")
    require(((primary_start - robustness_start).dt.days == 7).all(), "two-week window drift")
    require(((primary_cutoff - robustness_cutoff).dt.days == 7).all(), "lag cutoff drift")
    require(
        (primary_cutoff <= origin).all() and (robustness_cutoff <= origin).all(),
        "cutoff after origin",
    )
    require(
        (timing.latest_observation_rule == "observation_timestamp < allowed_cutoff").all(),
        "exclusive observation rule drift",
    )

    cdl = pd.read_csv(OUT / "us_corn_mask_coverage.csv", dtype={"state_fips": str})
    require(len(cdl) == 90, "CDL top-10 x 9 ledger incomplete")
    require(set(cdl.year) == set(range(2017, 2026)), "CDL years incomplete")
    require(cdl.mask_available.all() and (cdl.corn_class == 1).all(), "CDL mask/class failure")
    require((cdl.corn_area_m2 > 0).all(), "non-positive CDL represented area")
    require((cdl.valid_pixel_count >= 100).all(), "CDL native pixel threshold failure")
    require(
        cdl.valid_pixel_count_semantics.eq(
            "exact CroplandCROS class-1 native-resolution histogram count"
        ).all(),
        "CDL pixel semantics are not exact",
    )
    require(
        ((cdl.year <= 2023) == (cdl.native_resolution_m == 30)).all()
        and ((cdl.year >= 2024) == (cdl.native_resolution_m == 10)).all(),
        "CDL native-resolution regime drift",
    )
    publication_year = pd.to_datetime(cdl.metadata_publication_date).dt.year
    require((publication_year > cdl.year).all(), "same-year CDL publication timing misrepresented")
    require((cdl.mask_anomaly == "none").all(), "CDL anomaly present")
    raw_cdl = json.loads(
        (ROOT / "data/raw/phase4a/cdl_croplandcros_histograms.json").read_text(encoding="utf-8")
    )
    require(len(raw_cdl.get("rows", {})) == 90, "raw CDL histogram scope incomplete")
    for row in cdl.itertuples(index=False):
        source = raw_cdl["rows"][f"{int(str(row.state_fips)):02d}_{row.year}"]
        histogram = source["histogram"]
        counts = histogram["value"]["histograms"][0]["counts"]
        require(
            int(counts[1]) == int(str(row.valid_pixel_count)),
            "CDL raw/ledger count mismatch",
        )
        response_hash = hashlib.sha256(
            json.dumps(histogram, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        require(response_hash == row.source_response_sha256, "CDL response hash mismatch")

    us_hls = pd.read_csv(OUT / "us_hls_catalogue_coverage.csv")
    require(
        len(us_hls) == 90 and us_hls.catalogue_coverage_pass.all(), "U.S. HLS coverage incomplete"
    )
    cmr = json.loads(
        (ROOT / "data/raw/phase4a/hls_cmr_metadata_pilot.json").read_text(encoding="utf-8")
    )
    require(len(cmr.get("queries", {})) == 25, "CMR point scope incomplete")
    for query in cmr["queries"].values():
        for sensor in ("HLSS30", "HLSL30"):
            require(
                query[sensor]["cmr_hits"] == len(query[sensor]["entries"]),
                "CMR pagination truncation",
            )
    audit = (OUT / "us_cdl_authority_audit.md").read_text(encoding="utf-8")
    require(
        "retrospective crop-location measurement" in audit, "same-year CDL timing misrepresented"
    )
    require("prior-year CDL" in audit, "prior-year CDL primary missing")
    return ["satellite_identity_and_timing=pass", "cdl_authority_and_top10_coverage=pass"]


def validate_foreign_gate() -> list[str]:
    """Verify map identity, target-blind metrics, thresholds, rights, compute and activation."""

    identity = pd.read_csv(OUT / "foreign_map_identity_ledger.csv")
    gate = pd.read_csv(OUT / "foreign_satellite_gate.csv")
    coverage = pd.read_csv(OUT / "crop_stage_coverage.csv")
    require(len(identity) == len(gate) == 19, "foreign macrostratum-season count mismatch")
    require(set(identity.map_class) == {"PRESTUDY_STATIC_MAIZE_SUPPORT"}, "map vocabulary drift")
    require(
        identity.map_identity_pass.all() and identity.map_reproducibility_pass.all(),
        "map identity failure",
    )
    require(
        identity.maize_raster_sha256.str.fullmatch(r"[0-9a-f]{64}").all(),
        "map checksum invalid",
    )
    require(
        identity.file_doi.eq("10.7910/DVN/PRFF8V/33PNTG").all()
        and identity.archive_byte_size.eq(143_651_190).all()
        and identity.dataverse_archive_md5.eq(
            "378c1c2699517e82d9f4cf44ccec332b"
        ).all(),
        "MapSPAM archive identity drift",
    )
    require((identity.baseline_year == 2010).all(), "MapSPAM baseline drift")
    require(not identity.annual_field_claim_permitted.any(), "static support mislabeled annual")
    require(
        not any(
            token in column.lower() for column in gate.columns for token in FORBIDDEN_GATE_COLUMNS
        ),
        "outcome/model column in gate",
    )
    require(
        not any(
            token in column.lower()
            for column in coverage.columns
            for token in FORBIDDEN_GATE_COLUMNS
        ),
        "outcome/model column in coverage",
    )

    expected_coverage = gate.active_stage_week_coverage >= 0.80
    expected_missing = gate.max_consecutive_active_stage_missing <= 4
    require(
        (gate.coverage_threshold_pass == expected_coverage).all(), "80% gate implementation invalid"
    )
    require(
        (gate.consecutive_missing_threshold_pass == expected_missing).all(),
        "<=4 gate implementation invalid",
    )
    require(not gate.retained_support_threshold_pass.any(), ">=70% support falsely passed")
    require((gate.snow_pass == "BLOCKED_UNRESOLVED").all(), "snow evidence falsely resolved")
    require(
        (gate.spatial_representation_pass == "BLOCKED_UNRESOLVED").all(),
        "spatial evidence falsely resolved",
    )
    require(
        (gate.final_gate_status == "BLOCKED_UNRESOLVED").all(),
        "foreign blocked status inconsistent",
    )
    require(gate.rights_pass.eq("PASS").all(), "foreign rights gate failure")
    require(gate.compute_pass.eq("PASS_bounded_metadata_pilot").all(), "compute gate failure")

    rights = pd.read_csv(OUT / "source_rights_ledger.csv")
    require(
        {"NASA LP DAAC", "USDA NASS", "IFPRI/Harvard Dataverse"} <= set(rights.provider),
        "rights sources incomplete",
    )
    require(rights.rights_status.str.startswith("pass").all(), "rights status invalid")
    lineage = pd.read_csv(OUT / "source_lineage.csv")
    require(
        (lineage.record_count >= 0).all() and lineage.request_url.notna().all(),
        "lineage incomplete",
    )

    decision = json.loads((OUT / "phase4a_readiness_decision.json").read_text(encoding="utf-8"))
    status_keys = (
        "satellite_source_authority",
        "satellite_timing",
        "us_cdl_authority",
        "us_top10_mask_coverage",
        "us_satellite_authorization",
        "foreign_map_identity",
        "foreign_coverage_gate",
        "foreign_rights_gate",
        "foreign_compute_gate",
        "interpretable_feature_spec",
        "absolute_expected_anomaly_spec",
        "phase4b_authorization",
    )
    require(
        all(decision[key] in ALLOWED_READINESS for key in status_keys),
        "readiness status vocabulary invalid",
    )
    require(
        decision["selective_global_activation_status"] == "BLOCKED_PENDING_REQUIRED_EVIDENCE",
        "global activation logic invalid",
    )
    require(
        decision["phase4b_authorization"] == "pass_with_documented_limitations",
        "U.S.-only Phase 4B authorization drift",
    )
    require(
        decision["us_satellite_authorization"] == "pass_with_documented_limitations",
        "U.S. satellite authorization drift",
    )
    require(
        decision["no_predictive_modeling"] and decision["no_prithvi_extraction"],
        "hard boundary false",
    )
    return ["foreign_map_gate_rights_compute=pass", "global_activation_logic=pass"]


def validate_feature_and_hard_boundaries() -> list[str]:
    """Verify compact budgets, fold-safe anomaly recipe, and no forbidden outputs."""

    feature = (OUT / "interpretable_satellite_feature_spec.md").read_text(encoding="utf-8")
    require("Compact M3 increment budget (30 <= 32)" in feature, "M3 budget missing/exceeded")
    require(
        "Red-edge measures are excluded from the primary" in feature,
        "red-edge consistency rule absent",
    )
    normal = (OUT / "satellite_normal_anomaly_spec.md").read_text(encoding="utf-8")
    require("Phase 5 constructs fold-indexed" in normal, "anomaly phase decision invalid")
    require(
        "leave-one-crop-year-out" in normal and "At least three" in normal,
        "fold-safe normal contract incomplete",
    )
    prithvi = (OUT / "prithvi_sampling_plan.md").read_text(encoding="utf-8")
    require(
        "No embeddings were extracted" in prithvi and "capped at 24 components" in prithvi,
        "Prithvi boundary/budget invalid",
    )

    forbidden_paths = []
    for path in OUT.rglob("*"):
        lowered = path.name.lower()
        if path.is_file() and any(
            token in lowered
            for token in ("prediction", "metric", "rmse", "embedding", "p_value", "correlation")
        ):
            forbidden_paths.append(str(path))
    require(not forbidden_paths, f"forbidden model/result artifacts: {forbidden_paths}")
    return ["feature_anomaly_prithvi_budgets=pass", "no_outcomes_models_or_embeddings=pass"]


def validate_manifest() -> list[str]:
    """Replay the Phase 4A sidecar and complete packet inventory."""

    manifest_path = OUT / "phase4a_manifest.json"
    sidecar = (OUT / "phase4a_manifest.sha256").read_text(encoding="ascii").split()[0]
    require(digest(manifest_path) == sidecar, "Phase 4A manifest sidecar mismatch")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["file_hashes"].items():
        path = ROOT / relative
        require(
            path.is_file() and digest(path) == expected, f"Phase 4A payload mismatch: {relative}"
        )
    expected_out = {
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in OUT.iterdir()
        if path.is_file() and path.name not in {"phase4a_manifest.json", "phase4a_manifest.sha256"}
    }
    recorded_out = {key for key in manifest["file_hashes"] if key.startswith("artifacts/phase4a/")}
    require(expected_out == recorded_out, "Phase 4A artifact inventory incomplete/extra")
    boundaries = manifest["hard_boundaries"]
    require(not any(boundaries.values()), "manifest hard boundary indicates forbidden execution")
    require(
        manifest["phase4b_authorization"] == "pass_with_documented_limitations",
        "manifest Phase 4B status drift",
    )
    return ["phase4a_manifest_replay=pass"]


def validate() -> list[str]:
    """Run all independent Phase 4A validations."""

    messages: list[str] = []
    messages.extend(validate_authority_and_predecessors())
    messages.extend(validate_sources_and_timing())
    messages.extend(validate_foreign_gate())
    messages.extend(validate_feature_and_hard_boundaries())
    messages.extend(validate_manifest())
    return messages


def main() -> int:
    """Print deterministic final validation status."""

    try:
        for message in validate():
            print(message)
    except Exception as exc:
        print(f"validation_error={exc}")
        print("PHASE4A_SATELLITE_FEASIBILITY_VALIDATION=FAIL")
        return 1
    print("PHASE4A_SATELLITE_FEASIBILITY_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
