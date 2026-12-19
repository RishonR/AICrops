"""Tests for the Phase 3B successor packet and split readiness decision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/phase3_remediation"


def test_blockers_are_exhaustively_resolved_or_preserved() -> None:
    inventory = pd.read_csv(OUT / "initial_blocker_inventory.csv")
    resolutions = pd.read_csv(OUT / "blocker_resolution_log.csv")
    assert set(inventory.blocker_id) == set(resolutions.blocker_id)
    assert set(inventory.status) == {"blocked", "pass_with_documented_limitations"}


def test_us_and_global_readiness_are_separate_and_honest() -> None:
    decision = json.loads((OUT / "final_readiness_decision.json").read_text(encoding="utf-8"))
    assert decision["phase4_us_authorization"] == "pass_with_documented_limitations"
    assert decision["phase4_global_precondition_status"] == "pass_with_documented_limitations"
    assert "foreign satellite feasibility gate" in decision["phase4_global_note"]


def test_final_feature_freeze_obeys_budgets_and_exclusions() -> None:
    features = pd.read_csv(OUT / "final_model_ready_features.csv")
    assert len(features) == 13
    assert features.feature_name.is_unique
    assert features.included.all()
    assert not features.feature_name.str.contains(
        "anomaly|soil|vpd|drought|ndvi|evi|prithvi", case=False
    ).any()


def test_remediated_public_controls_are_exact_vintage_and_leakage_safe() -> None:
    panel = pd.read_parquet(ROOT / "data/processed/global_public_corn_controls_remediated.parquet")
    available = panel.report_vintage.notna()
    assert available.any()
    assert (
        pd.to_datetime(panel.loc[available, "availability_timestamp"], utc=True)
        <= pd.to_datetime(panel.loc[available, "forecast_origin_timestamp"], utc=True)
    ).all()
    assert panel.loc[available, "source_hash"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert panel.loc[available, "release_date"].isna().all()
    assert panel.loc[available, "release_time"].isna().all()


def test_remediated_phase2_join_and_scientific_boundaries() -> None:
    controls = pd.read_parquet(ROOT / "data/processed/phase3_control_features_remediated.parquet")
    calendar = pd.read_parquet(ROOT / "data/processed/december_weekly_calendar.parquet")
    keys = ["crop_year", "week_id", "forecast_origin_timestamp"]
    assert not controls.duplicated(keys).any()
    assert set(map(tuple, controls[keys].astype(str).to_numpy())) == set(
        map(tuple, calendar[keys].astype(str).to_numpy())
    )
    forbidden = " ".join(controls.columns).lower()
    assert not any(
        token in forbidden
        for token in ("target_", "return", "ndvi", "evi", "prithvi", "prediction", "rmse", "mae")
    )


def test_phase2_seal_and_historical_boundary_are_preserved() -> None:
    manifest = json.loads(
        (ROOT / "artifacts/phase2/phase2_manifest.json").read_text(encoding="utf-8")
    )
    for relative, expected in manifest["output_hashes"].items():
        path = ROOT / relative
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_remediation_manifest_replays() -> None:
    manifest_path = OUT / "manifest.json"
    sidecar = (OUT / "manifest.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == sidecar
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["file_hashes"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    assert not manifest["satellite_processed"]
    assert not manifest["model_trained"]
    assert not manifest["predictive_results_computed"]
