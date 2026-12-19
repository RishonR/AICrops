"""Independent validator for Phase 3B scientific blocker remediation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase3_remediation"
PROCESSED = ROOT / "data/processed"
ALLOWED = {"pass", "pass_with_documented_limitations", "blocked", "not_applicable"}


def digest(path: Path) -> str:
    """Return SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: object, message: str) -> None:
    """Raise a validation error when a condition is false."""
    if not bool(condition):
        raise RuntimeError(message)


def validate() -> list[str]:
    """Independently replay identity, timing, budget, and readiness claims."""
    messages: list[str] = []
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
        "Phase 3 validator final line invalid",
    )
    messages.append("phase0_through_phase3_replay=pass")

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sidecar = (OUT / "manifest.sha256").read_text(encoding="utf-8").split()[0]
    require(digest(manifest_path) == sidecar, "remediation manifest sidecar mismatch")
    require(
        digest(ROOT / "artifacts/phase3/phase3_manifest.json")
        == manifest["prior_phase3_manifest_sha256"],
        "sealed Phase 3 manifest changed",
    )
    for relative, expected in manifest["file_hashes"].items():
        path = ROOT / relative
        require(
            path.is_file() and digest(path) == expected, f"manifest payload mismatch: {relative}"
        )
    require(
        not manifest["satellite_processed"]
        and not manifest["model_trained"]
        and not manifest["predictive_results_computed"],
        "forbidden boundary flag",
    )
    messages.append("manifest_and_prior_invariance=pass")

    decision = json.loads((OUT / "final_readiness_decision.json").read_text(encoding="utf-8"))
    status_keys = [
        "phase3_core_controls",
        "phase3_us_controls",
        "phase3_global_controls",
        "phase4_us_authorization",
        "phase4_global_precondition_status",
        "weather",
        "crop_stage",
        "public_global_controls",
        "release_vintage_integrity",
        "phase2_join",
        "leakage",
        "lineage",
        "rights",
    ]
    require(set(decision) >= set(status_keys), "readiness decision missing required field")
    require(all(decision[key] in ALLOWED for key in status_keys), "invalid readiness status")
    require(
        decision["phase4_us_authorization"] in {"pass", "pass_with_documented_limitations"},
        "U.S. authorization is not supported",
    )

    features = pd.read_csv(OUT / "final_model_ready_features.csv")
    require(features.feature_name.is_unique and features.included.all(), "feature freeze invalid")
    require(
        len(features) == decision["model_ready_feature_count"] <= 16, "global M2 budget exceeded"
    )
    require(len(features) <= 48, "confirmatory non-market budget exceeded")
    require(
        not features.feature_name.str.lower()
        .str.contains("anomaly|soil|vpd|drought|ndvi|evi|prithvi")
        .any(),
        "excluded/forbidden feature admitted",
    )
    messages.append("readiness_and_feature_budget=pass")

    panel = pd.read_parquet(PROCESSED / "global_public_corn_controls_remediated.parquet")
    controls = pd.read_parquet(PROCESSED / "phase3_control_features_remediated.parquet")
    calendar = pd.read_parquet(PROCESSED / "december_weekly_calendar.parquet")
    keys = ["crop_year", "week_id", "forecast_origin_timestamp"]
    require(
        not panel.duplicated(keys).any() and not controls.duplicated(keys).any(),
        "duplicate Phase 2 join key",
    )
    require(
        set(map(tuple, controls[keys].astype(str).to_numpy()))
        == set(map(tuple, calendar[keys].astype(str).to_numpy())),
        "Phase 2 origin mismatch",
    )
    available = panel.report_vintage.notna()
    require(
        (
            pd.to_datetime(panel.loc[available, "availability_timestamp"], utc=True)
            <= pd.to_datetime(panel.loc[available, "forecast_origin_timestamp"], utc=True)
        ).all(),
        "public timing leakage",
    )
    vintage_year = panel.loc[available, "report_vintage"].str.extract(r"(20\d{2})")[0].astype(int)
    require(
        (vintage_year.to_numpy() <= panel.loc[available, "crop_year"].astype(int).to_numpy()).all(),
        "future marketing-year vintage",
    )
    require(
        (
            panel.loc[available, "marketing_year"].astype(int)
            <= panel.loc[available, "crop_year"].astype(int)
        ).all(),
        "future value marketing year",
    )
    require(
        (
            panel.loc[available, "conservative_cutoff_date"].astype(str).str[-2:].astype(int) >= 28
        ).all(),
        "non-conservative cutoff",
    )
    require(
        panel.loc[available, "source_hash"].str.fullmatch(r"[0-9a-f]{64}").all(),
        "source hash absent",
    )
    require(
        panel.loc[available, "release_date"].isna().all()
        and panel.loc[available, "release_time"].isna().all(),
        "unresolved release timing guessed",
    )
    messages.append("public_vintage_timing_and_phase2_join=pass")

    numeric_public = [column for column in controls if str(column).startswith("psd_")]
    require(len(numeric_public) == 6, "final compact public block is not six features")
    require(
        (panel.loc[available, "psd_six_geography_stocks_to_use"] >= 0).all(),
        "invalid same-vintage ratio",
    )
    forbidden = (
        "target_",
        "return",
        "prediction",
        "rmse",
        "mae",
        "r2",
        "correlation",
        "p_value",
        "ndvi",
        "evi",
        "red_edge",
        "swir",
        "prithvi",
    )
    require(
        not any(any(token in column.lower() for token in forbidden) for column in controls.columns),
        "target/model/satellite column present",
    )
    messages.append("same_vintage_and_scientific_boundaries=pass")

    inventory = pd.read_csv(OUT / "initial_blocker_inventory.csv")
    resolutions = pd.read_csv(OUT / "blocker_resolution_log.csv")
    require(
        set(inventory.blocker_id) == set(resolutions.blocker_id),
        "blocker inventory/resolution mismatch",
    )
    required_docs = [
        "minimum_defensible_m2.md",
        "us_vs_global_readiness.md",
        "source_remediation_report.md",
        "leakage_reaudit.md",
        "phase2_boundary_test_note.md",
        "phase3_remediation_report.md",
    ]
    require(
        all((OUT / name).stat().st_size > 0 for name in required_docs), "empty remediation document"
    )
    messages.append("inventory_lineage_rights_documents=pass")
    return messages


def main() -> int:
    """Print deterministic validation result."""
    try:
        for message in validate():
            print(message)
    except Exception as exc:
        print(f"validation_error={exc}")
        print("PHASE3_REMEDIATION_VALIDATION=FAIL")
        return 1
    print("PHASE3_REMEDIATION_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
