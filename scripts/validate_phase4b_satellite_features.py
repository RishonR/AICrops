"""Independent fail-closed validator for AICrops Phase 4B satellite features."""

# ruff: noqa: E501 -- explicit scientific assertions retain their complete literals.

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase4b"
PROCESSED = ROOT / "data/processed"
US_STATES = {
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
}
FOUR_STATES = {"Iowa", "Illinois", "Nebraska", "Minnesota"}
FOREIGN_STATUS = "BLOCKED_PENDING_REQUIRED_EVIDENCE"
MISSINGNESS = {
    "NO_SOURCE_OBSERVATION",
    "CLOUD_FAILURE",
    "SNOW_FAILURE",
    "INSUFFICIENT_PIXELS",
    "QUALITY_FAILURE",
    "MISSING_BAND",
    "PROCESSING_FAILURE",
    "VALID",
}
TARGET_TOKENS = ("target", "return", "selected_close", "close_ticks", "future_return")
EXPECTED_FEATURES = {
    "us_top10_ndvi_mean",
    "us_top10_evi_mean",
    "us_top10_ndmi_mean",
    "us_top10_nbr2_mean",
    "us_top10_ndvi_mean_change_1w",
    "us_top10_ndmi_mean_change_1w",
    "us_top10_ndvi_p10",
    "us_top10_ndmi_p10",
    "us_top10_ndvi_iqr",
    "us_top10_ndmi_iqr",
    "us_four_state_ndvi_mean",
    "us_four_state_evi_mean",
    "us_four_state_ndmi_mean",
    "us_four_state_nbr2_mean",
    "us_top10_quality_pass_share",
    "us_top10_missing_state_share",
}


class ValidationFailure(RuntimeError):
    """Raised when a Phase 4B acceptance requirement is not met."""


def require(condition: bool, message: str) -> None:
    """Raise a stable validation failure when a condition is false."""
    if not condition:
        raise ValidationFailure(message)


def sha256_file(path: Path) -> str:
    """Return a streaming file SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict[str, Any]:
    """Verify manifest sidecar and every sealed file before semantic checks."""
    path = OUT / "phase4b_manifest.json"
    sidecar = OUT / "phase4b_manifest.sha256"
    require(path.is_file() and sidecar.is_file(), "Phase 4B manifest or sidecar missing")
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    require(sha256_file(path) == expected, "Phase 4B manifest sidecar mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    hashes = manifest.get("file_hashes", {})
    require(bool(hashes), "Phase 4B manifest inventory empty")
    for relative, digest in hashes.items():
        candidate = (ROOT / relative).resolve()
        require(candidate.is_relative_to(ROOT.resolve()), f"Manifest path escapes repository: {relative}")
        require(candidate.is_file(), f"Manifest payload missing: {relative}")
        require(sha256_file(candidate) == digest, f"Manifest payload changed: {relative}")
    return manifest


def verify_authority(manifest: dict[str, Any]) -> None:
    """Verify Phase 4A authorization, HLS/CDL identities, and inherited replay."""
    phase4a = json.loads((ROOT / "artifacts/phase4a/phase4a_readiness_decision.json").read_text(encoding="utf-8"))
    require(phase4a["phase4b_authorization"] == "pass_with_documented_limitations", "Phase 4A authorization invalid")
    require(phase4a["selective_global_activation_status"] == FOREIGN_STATUS, "Global gate changed")
    require(manifest["collections"] == {"HLSS30": "NASA/HLS/HLSS30/v002", "HLSL30": "NASA/HLS/HLSL30/v002"}, "HLS collections changed")
    require(manifest["dois"] == {"HLSS30": "10.5067/HLS/HLSS30.002", "HLSL30": "10.5067/HLS/HLSL30.002"}, "HLS DOIs changed")
    require(manifest["crop_support"] == "prior-year USDA/NASS/CDL Corn class 1", "CDL authority changed")
    replay = manifest.get("prior_manifest_replay", {})
    require(len(replay) == 7 and all(row.get("status") == "pass" for row in replay.values()), "Prior manifests did not replay")


def verify_tables(manifest: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify state, aggregate, and source-ledger contracts."""
    ledger = pd.read_parquet(PROCESSED / "us_hls_observation_ledger.parquet")
    state = pd.read_parquet(PROCESSED / "us_state_weekly_satellite.parquet")
    top10 = pd.read_parquet(PROCESSED / "us_top10_weekly_satellite.parquet")
    four = pd.read_parquet(PROCESSED / "us_four_state_weekly_satellite.parquet")
    for name, frame in (("ledger", ledger), ("state", state), ("top10", top10), ("four", four)):
        prohibited = [column for column in frame.columns if any(token in column.lower() for token in TARGET_TOKENS)]
        require(not prohibited, f"Target-like columns entered {name}: {prohibited}")
    require(len(state) == 2420, "State table must contain 242 x 10 rows")
    require(not state.duplicated(["forecast_origin", "state"]).any(), "Duplicate state/origin keys")
    require(set(state.state) == US_STATES, "State scope changed")
    require(len(top10) == 242 and not top10.forecast_origin.duplicated().any(), "Top-10 keys invalid")
    require(len(four) == 242 and not four.forecast_origin.duplicated().any(), "Four-state keys invalid")
    require(set(EXPECTED_FEATURES).issubset(set(top10.columns) | set(four.columns)), "Constructed feature block incomplete")
    require(not any("expected_condition" in column or "anomaly" in column for column in [*state.columns, *top10.columns, *four.columns]), "Expected/anomaly features constructed too early")
    require(set(state.missingness_category).issubset(MISSINGNESS), "Unknown missingness category")
    require(set(ledger.sensor_stream) == {"HLSS30", "HLSL30"}, "Both HLS streams not preserved")
    require(set(ledger.state).issubset(US_STATES), "Non-U.S. imagery entered observation ledger")
    require(
        ledger.scene_granule_identity.str.fullmatch(
            r"HLS\.(?:S30|L30)\.T[0-9A-Z]{5}\.\d{7}T\d{6}(?:\.v2\.0)?"
        ).all(),
        "Invalid HLS granule identity",
    )
    require(ledger.source_doi.isin(["10.5067/HLS/HLSS30.002", "10.5067/HLS/HLSL30.002"]).all(), "Unexpected HLS DOI")
    return ledger, state, top10, four


def verify_timing_and_cdl(ledger: pd.DataFrame, state: pd.DataFrame) -> None:
    """Verify exact complete-week timing and prospective crop support."""
    sensing = pd.to_datetime(ledger.sensing_time, utc=True)
    start = pd.to_datetime(ledger.window_start, utc=True)
    cutoff = pd.to_datetime(ledger.allowed_satellite_cutoff, utc=True)
    origin = pd.to_datetime(ledger.forecast_origin, utc=True)
    require((sensing >= start).all() and (sensing < cutoff).all(), "Source scene outside assigned complete week")
    require((cutoff <= origin).all(), "Satellite cutoff follows forecast origin")
    require((cutoff - start).eq(pd.Timedelta(days=7)).all(), "Observation window is not exactly one week")
    require(ledger.crop_support_year.eq(ledger.crop_year - 1).all(), "Same-year CDL used prospectively")
    expected_resolution = np.where(ledger.crop_support_year >= 2024, 10, 30)
    require(np.array_equal(ledger.crop_support_native_resolution_m.to_numpy(), expected_resolution), "CDL native resolution transition invalid")
    require(state.crop_support_year.eq(state.crop_year - 1).all(), "State table CDL year invalid")
    require(state.hls_grid_resolution_m.eq(30).all(), "State table is not on a 30 m HLS grid")


def verify_quality_and_indices(state: pd.DataFrame) -> None:
    """Verify Fmask-derived thresholds, formulas' outputs, and no future filling."""
    valid = state[state.missingness_category.eq("VALID")]
    require(not valid.empty, "No scientifically usable U.S. state-weeks")
    require(valid.valid_pixel_count.ge(100).all(), "VALID row has fewer than 100 pixels")
    require(valid.quality_pass_share.ge(0.50).all(), "VALID row is below 50% quality-pass share")
    require(valid.cloud_fraction.le(0.50).all(), "VALID row exceeds cloud threshold")
    require(set(["ndvi_mean", "evi_mean", "ndmi_mean", "nbr2_mean"]).issubset(state.columns), "Frozen indices missing")
    missing = state.missingness_category.ne("VALID")
    index_columns = [f"{index}_{suffix}" for index in ("ndvi", "evi", "ndmi", "nbr2") for suffix in ("mean", "median", "p10", "p25", "p75", "p90", "stdDev", "iqr")]
    require(state.loc[missing, index_columns].isna().all(axis=None), "Invalid state-week index values were not kept missing")
    ordered = state.sort_values(["state", "forecast_origin"]).reset_index(drop=True)
    for index in ("ndvi", "ndmi"):
        expected = ordered.groupby("state")[f"{index}_mean"].diff()
        exact = ordered.groupby("state").forecast_origin.diff().eq(pd.Timedelta(days=7))
        both_valid = ordered.missingness_category.eq("VALID") & ordered.groupby("state").missingness_category.shift().eq("VALID")
        expected = expected.where(exact & both_valid)
        actual = ordered[f"{index}_mean_change_1w"]
        require(np.allclose(actual.fillna(0), expected.fillna(0), rtol=0, atol=1e-12), f"{index} one-week changes invalid")
        require(actual.isna().equals(expected.isna()), f"{index} changes bridge missing weeks")


def verify_artifacts(manifest: dict[str, Any], state: pd.DataFrame) -> None:
    """Verify dictionary, rights, lineage, readiness, and hard boundaries."""
    dictionary = pd.read_csv(OUT / "satellite_feature_dictionary.csv")
    require(len(dictionary) == 30 and not dictionary.feature_name.duplicated().any(), "Frozen 30-slot dictionary invalid")
    constructed = set(dictionary.loc[dictionary.construction_status.eq("constructed"), "feature_name"])
    require(constructed == EXPECTED_FEATURES and len(constructed) <= 32, "Constructed feature block or budget invalid")
    require(dictionary.construction_status.eq("blocked").sum() == 14, "Foreign-dependent slots not fail-closed")
    lineage = pd.read_csv(OUT / "source_lineage.csv")
    rights = pd.read_csv(OUT / "source_rights_ledger.csv")
    require(set(lineage.sensor_stream) == {"HLSS30", "HLSL30"}, "Source lineage incomplete")
    require({"NASA LP DAAC", "USDA NASS", "Google"}.issubset(set(rights.provider)), "Rights ledger incomplete")
    require(rights.raw_data_redistribution.str.contains("not bundled|not a source-data license", regex=True).all(), "Raw redistribution boundary absent")
    decision = json.loads((OUT / "phase4b_readiness_decision.json").read_text(encoding="utf-8"))
    require(decision["global_satellite_status"] == "blocked", "Global satellite status changed")
    require(decision["selective_global_activation_status"] == FOREIGN_STATUS, "Foreign gate changed")
    require(decision["phase5_authorization"] in {"pass", "pass_with_documented_limitations"}, "Phase 5 not explicitly authorized")
    require(decision["no_predictive_modeling"] and decision["no_prithvi_extraction"] and decision["no_foreign_imagery"], "Hard boundary flags invalid")
    require(manifest["hard_boundaries"] == {
        "Prithvi_embeddings_extracted": False,
        "condition_anomaly_constructed": False,
        "expected_condition_constructed": False,
        "foreign_imagery_processed": False,
        "futures_outcomes_used": False,
        "predictive_metrics_calculated": False,
        "predictive_models_trained": False,
    }, "Manifest hard boundaries invalid")
    require(not any("prithvi" in path.name.lower() or "embedding" in path.name.lower() or "model" in path.name.lower() for path in OUT.rglob("*") if path.is_file()), "Prohibited model/Prithvi output found")
    require(not state.processing_failed.astype(bool).any(), "Earth Engine processing failures remain")


def main() -> int:
    """Run all independent checks and emit the required final status line."""
    try:
        manifest = load_manifest()
        verify_authority(manifest)
        print("phase4a_authority_and_prior_invariance=pass")
        ledger, state, top10, four = verify_tables(manifest)
        print("hls_sources_scope_and_keys=pass")
        verify_timing_and_cdl(ledger, state)
        print("timing_and_prior_year_cdl=pass")
        verify_quality_and_indices(state)
        print("fmask_quality_indices_and_changes=pass")
        verify_artifacts(manifest, state)
        print("feature_budget_lineage_rights_boundaries_manifest=pass")
        print("PHASE4B_SATELLITE_FEATURE_VALIDATION=PASS")
        return 0
    except Exception as error:  # noqa: BLE001 - validator must produce one fail status
        print(f"PHASE4B_VALIDATION_ERROR={type(error).__name__}: {error}")
        print("PHASE4B_SATELLITE_FEATURE_VALIDATION=FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
