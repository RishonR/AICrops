"""Regression tests for the sealed Phase 4A target-blind feasibility packet."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/phase4a"


def test_governing_thresholds_and_primary_authority_are_frozen() -> None:
    authority = yaml.safe_load(
        (ROOT / "configs/global_scope_amendment_v3_APPROVED.yaml").read_text(encoding="utf-8")
    )
    gate = authority["foreign_satellite_feasibility_gate"]
    assert gate["minimum_active_stage_week_coverage"] == 0.80
    assert gate["maximum_consecutive_missing_vegetative_or_reproductive_weeks"] == 4
    assert gate["minimum_retained_static_maize_support_weight"] == 0.70
    matrix = pd.read_csv(OUT / "satellite_source_matrix.csv")
    primary = matrix[matrix.verdict == "PRIMARY_COMMON_BAND_SOURCE"]
    assert len(primary) == 1
    assert "HLSS30" in primary.iloc[0].collection_id
    assert "HLSL30" in primary.iloc[0].collection_id
    assert "C2021957295-LPCLOUD" in primary.iloc[0].collection_id
    assert "C2021957657-LPCLOUD" in primary.iloc[0].collection_id
    audit = (OUT / "satellite_source_audit.md").read_text(encoding="utf-8")
    assert all(f"bit {bit}" in audit for bit in range(1, 6))
    assert "SENSING_TIME" in audit and "HLS_PROCESSING_TIME" in audit


def test_all_phase2_origins_have_exact_complete_week_lags() -> None:
    timing = pd.read_csv(OUT / "satellite_timing_windows.csv")
    assert len(timing) == 242
    current = pd.to_datetime(timing.week_id)
    primary_start = pd.to_datetime(timing.primary_window_start_inclusive)
    robustness_start = pd.to_datetime(timing.two_week_window_start_inclusive)
    assert ((current - primary_start).dt.days == 7).all()
    assert ((primary_start - robustness_start).dt.days == 7).all()
    assert timing.primary_cutoff_before_or_at_origin.all()
    assert timing.robustness_cutoff_before_or_at_origin.all()


def test_cdl_coverage_is_complete_and_honestly_bounded() -> None:
    cdl = pd.read_csv(OUT / "us_corn_mask_coverage.csv")
    assert len(cdl) == 90
    assert cdl.groupby("state").year.nunique().eq(9).all()
    assert cdl.mask_available.all()
    assert (cdl.corn_class == 1).all()
    assert (cdl.valid_pixel_count >= 100).all()
    assert cdl.valid_pixel_count_semantics.str.contains("exact CroplandCROS").all()
    assert ((cdl.year <= 2023) == (cdl.native_resolution_m == 30)).all()
    assert ((cdl.year >= 2024) == (cdl.native_resolution_m == 10)).all()
    audit = (OUT / "us_cdl_authority_audit.md").read_text(encoding="utf-8")
    assert "retrospective crop-location measurement" in audit
    assert "prior-year CDL" in audit


def test_foreign_gate_is_target_blind_and_fail_closed() -> None:
    gate = pd.read_csv(OUT / "foreign_satellite_gate.csv")
    identity = pd.read_csv(OUT / "foreign_map_identity_ledger.csv")
    assert len(gate) == len(identity) == 19
    assert set(identity.map_class) == {"PRESTUDY_STATIC_MAIZE_SUPPORT"}
    assert identity.map_identity_pass.all()
    forbidden = ("target", "return", "rmse", "mae", "r2", "correlation", "p_value", "prediction")
    assert not any(token in column.lower() for column in gate.columns for token in forbidden)
    assert (gate.coverage_threshold_pass == (gate.active_stage_week_coverage >= 0.80)).all()
    assert (
        gate.consecutive_missing_threshold_pass == (gate.max_consecutive_active_stage_missing <= 4)
    ).all()
    assert not gate.retained_support_threshold_pass.any()
    assert (gate.final_gate_status == "BLOCKED_UNRESOLVED").all()


def test_activation_and_phase4b_decisions_are_consistent() -> None:
    decision = json.loads((OUT / "phase4a_readiness_decision.json").read_text(encoding="utf-8"))
    assert decision["selective_global_activation_status"] == "BLOCKED_PENDING_REQUIRED_EVIDENCE"
    assert decision["us_satellite_authorization"] == "pass_with_documented_limitations"
    assert decision["phase4b_authorization"] == "pass_with_documented_limitations"
    assert decision["no_predictive_modeling"]
    assert decision["no_prithvi_extraction"]


def test_feature_and_embedding_budgets_are_preserved() -> None:
    feature = (OUT / "interpretable_satellite_feature_spec.md").read_text(encoding="utf-8")
    prithvi = (OUT / "prithvi_sampling_plan.md").read_text(encoding="utf-8")
    anomaly = (OUT / "satellite_normal_anomaly_spec.md").read_text(encoding="utf-8")
    assert "30 <= 32" in feature
    assert "capped at 24 components" in prithvi
    assert "No embeddings were extracted" in prithvi
    assert "Phase 5 constructs fold-indexed" in anomaly


def test_phase4a_manifest_replays_exactly() -> None:
    manifest_path = OUT / "phase4a_manifest.json"
    sidecar = (OUT / "phase4a_manifest.sha256").read_text(encoding="ascii").split()[0]
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == sidecar
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["file_hashes"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    assert not any(manifest["hard_boundaries"].values())
