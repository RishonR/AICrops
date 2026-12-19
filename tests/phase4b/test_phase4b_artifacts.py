"""Acceptance tests for the sealed Phase 4B U.S. satellite packet."""

# ruff: noqa: E501 -- acceptance predicates are intentionally explicit.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aicrops.hls_phase4b import FEATURE_NAMES, MISSINGNESS_CATEGORIES

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/phase4b"
DATA = ROOT / "data/processed"
STATES = {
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


def _state() -> pd.DataFrame:
    return pd.read_parquet(DATA / "us_state_weekly_satellite.parquet")


def _ledger() -> pd.DataFrame:
    return pd.read_parquet(DATA / "us_hls_observation_ledger.parquet")


def test_phase4a_governing_authority_and_prior_invariance() -> None:
    decision = json.loads((ROOT / "artifacts/phase4a/phase4a_readiness_decision.json").read_text())
    manifest = json.loads((OUT / "phase4b_manifest.json").read_text())
    assert decision["phase4b_authorization"] == "pass_with_documented_limitations"
    assert all(row["status"] == "pass" for row in manifest["prior_manifest_replay"].values())


def test_hls_identity_both_streams_and_no_sentinel_substitution() -> None:
    ledger = _ledger()
    assert set(ledger.sensor_stream) == {"HLSS30", "HLSL30"}
    assert set(ledger.source_identity) == {"NASA/HLS/HLSS30/v002", "NASA/HLS/HLSL30/v002"}
    assert not ledger.source_identity.str.contains("COPERNICUS").any()


def test_sensing_time_one_week_and_robustness_timing() -> None:
    ledger = _ledger()
    sensing = pd.to_datetime(ledger.sensing_time, utc=True)
    start = pd.to_datetime(ledger.window_start, utc=True)
    cutoff = pd.to_datetime(ledger.allowed_satellite_cutoff, utc=True)
    origin = pd.to_datetime(ledger.forecast_origin, utc=True)
    assert (sensing >= start).all()
    assert (sensing < cutoff).all()
    assert (cutoff <= origin).all()
    assert (cutoff - start).eq(pd.Timedelta(days=7)).all()
    assert set(ledger.observation_window) == {"PRIMARY", "ROBUSTNESS_PRIOR_WEEK"}


def test_prior_year_cdl_corn_class_and_resolution() -> None:
    state = _state()
    processing = (OUT / "hls_processing_specification.md").read_text()
    assert state.crop_support_year.eq(state.crop_year - 1).all()
    assert np.array_equal(
        state.crop_support_native_resolution_m,
        np.where(state.crop_support_year >= 2024, 10, 30),
    )
    assert "Corn class 1" in processing
    assert "same-year" not in state.columns


def test_fmask_quality_thresholds_and_aerosol_audit() -> None:
    state = _state()
    valid = state[state.missingness_category.eq("VALID")]
    processing = (OUT / "hls_processing_specification.md").read_text()
    assert valid.valid_pixel_count.ge(100).all()
    assert valid.quality_pass_share.ge(0.50).all()
    assert valid.cloud_fraction.le(0.50).all()
    assert all(f"aerosol_level_{level}_fraction" in state for level in range(4))
    for literal in ("fill 255", "bits 1", "2 adjacent", "3 shadow", "4 snow", "5 water"):
        assert literal in processing


def test_missingness_categories_and_no_future_filling() -> None:
    state = _state().sort_values(["state", "forecast_origin"]).reset_index(drop=True)
    assert set(state.missingness_category).issubset(set(MISSINGNESS_CATEGORIES))
    missing = state.missingness_category.ne("VALID")
    assert state.loc[missing, ["ndvi_mean", "evi_mean", "ndmi_mean", "nbr2_mean"]].isna().all(axis=None)
    for index in ("ndvi", "ndmi"):
        change = state[f"{index}_mean_change_1w"]
        both_valid = state.missingness_category.eq("VALID") & state.groupby("state").missingness_category.shift().eq("VALID")
        contiguous = state.groupby("state").forecast_origin.diff().eq(pd.Timedelta(days=7))
        assert change[~(both_valid & contiguous)].isna().all()


def test_index_formulas_spatial_summaries_and_no_red_edge() -> None:
    state = _state()
    for index in ("ndvi", "evi", "ndmi", "nbr2"):
        for summary in ("mean", "median", "p10", "p25", "p75", "p90", "stdDev", "iqr"):
            assert f"{index}_{summary}" in state
    assert not any("red_edge" in column for column in state.columns)


def test_state_top10_and_four_state_keys_are_recoverable() -> None:
    state = _state()
    top10 = pd.read_parquet(DATA / "us_top10_weekly_satellite.parquet")
    four = pd.read_parquet(DATA / "us_four_state_weekly_satellite.parquet")
    assert len(state) == 2420 and not state.duplicated(["forecast_origin", "state"]).any()
    assert set(state.state) == STATES
    assert len(top10) == 242 and top10.forecast_origin.is_unique
    assert len(four) == 242 and four.forecast_origin.is_unique
    assert set(FEATURE_NAMES).issubset(set(top10.columns) | set(four.columns))


def test_feature_budget_and_blocked_global_slots() -> None:
    dictionary = pd.read_csv(OUT / "satellite_feature_dictionary.csv")
    assert len(dictionary) == 30
    assert dictionary.feature_name.is_unique
    assert set(dictionary.loc[dictionary.construction_status.eq("constructed"), "feature_name"]) == set(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 16 <= 32
    assert dictionary.construction_status.eq("blocked").sum() == 14


def test_target_columns_foreign_imagery_and_expected_anomalies_absent() -> None:
    frames = [
        _ledger(),
        _state(),
        pd.read_parquet(DATA / "us_top10_weekly_satellite.parquet"),
        pd.read_parquet(DATA / "us_four_state_weekly_satellite.parquet"),
    ]
    prohibited_tokens = ("return", "selected_close", "close_ticks", "expected_condition", "anomaly")
    assert not any(any(token in column.lower() for token in prohibited_tokens) for frame in frames for column in frame.columns)
    assert set(frames[0].state).issubset(STATES)


def test_lineage_rights_and_scene_provenance() -> None:
    ledger = _ledger()
    lineage = pd.read_csv(OUT / "source_lineage.csv")
    rights = pd.read_csv(OUT / "source_rights_ledger.csv")
    assert ledger.scene_granule_identity.notna().all()
    assert ledger.sensing_time.notna().all()
    assert ledger.processing_time.notna().all()
    assert ledger.catalogue_timestamp.notna().all()
    assert set(lineage.sensor_stream) == {"HLSS30", "HLSL30"}
    assert {"NASA LP DAAC", "USDA NASS", "Google"}.issubset(set(rights.provider))


def test_phase2_phase3_compatibility_uses_keys_only() -> None:
    audit = (OUT / "phase2_phase3_compatibility_audit.md").read_text()
    assert "Canonical Phase 2 forecast origins: 242" in audit
    assert "242 x 10" in audit
    assert "No selected close" in audit


def test_prithvi_models_and_predictive_outputs_absent() -> None:
    decision = json.loads((OUT / "phase4b_readiness_decision.json").read_text())
    assert decision["no_predictive_modeling"] is True
    assert decision["no_prithvi_extraction"] is True
    assert decision["no_foreign_imagery"] is True
    assert not any(
        token in path.name.lower()
        for path in OUT.rglob("*")
        if path.is_file()
        for token in ("embedding", "predictions", "metrics", "model.pkl", "prithvi")
    )


def test_phase5_and_global_status_are_separate() -> None:
    decision = json.loads((OUT / "phase4b_readiness_decision.json").read_text())
    assert decision["global_satellite_status"] == "blocked"
    assert decision["selective_global_activation_status"] == "BLOCKED_PENDING_REQUIRED_EVIDENCE"
    assert decision["phase5_authorization"] in {"pass", "pass_with_documented_limitations"}
