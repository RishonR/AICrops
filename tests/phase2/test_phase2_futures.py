"""Tests for the deterministic Phase 2 December futures panel."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from aicrops.futures.phase2 import (
    AUTHORIZED_CLOSE,
    DECEMBER_CONTRACTS,
    Phase2Error,
    exact_ticks,
    validate_phase2_manifest,
    validate_phase2_outputs,
    verify_prerequisites,
)

ROOT = Path(__file__).resolve().parents[2]


def test_exact_ticks_uses_quarter_cent_grid() -> None:
    assert exact_ticks("326.25") == 1305
    assert exact_ticks(Decimal("566.50")) == 2266


def test_exact_ticks_rejects_off_grid_value() -> None:
    with pytest.raises(Phase2Error, match="off the quarter-cent grid"):
        exact_ticks("326.10")


def test_authorized_contracts_and_close_name_are_frozen() -> None:
    assert DECEMBER_CONTRACTS == {year: f"ZCZ{year % 100:02d}" for year in range(2017, 2026)}
    assert AUTHORIZED_CLOSE == "kinetick_settlement_adjusted_close"


def test_phase2_prerequisites_include_approved_phase1b() -> None:
    result = verify_prerequisites(ROOT)
    assert result["raw_file_count"] == 45
    assert result["phase2_authorization"] == "pass"
    assert result["authorized_close"] == AUTHORIZED_CLOSE


def test_final_phase2_outputs_validate() -> None:
    details = validate_phase2_outputs(ROOT)
    assert details[-1] == "PHASE2_FUTURES_PANEL_VALIDATION=PASS"
    assert validate_phase2_manifest(ROOT)[-1] == "manifest_consistent=true"


def test_primary_outputs_have_expected_contract_and_timing_invariants() -> None:
    weekly = pd.read_parquet(ROOT / "data/processed/december_contract_weekly.parquet")
    features = pd.read_parquet(ROOT / "data/processed/december_market_features.parquet")
    assert set(weekly["contract_symbol"]) == set(DECEMBER_CONTRACTS.values())
    for horizon in (1, 2, 4):
        valid = weekly[f"valid_target_{horizon}w"]
        assert (
            pd.to_datetime(weekly.loc[valid, f"target_endpoint_{horizon}w_timestamp"])
            > pd.to_datetime(weekly.loc[valid, "forecast_origin_timestamp"])
        ).all()
    information_time = pd.to_datetime(
        features["max_feature_information_timestamp"], errors="coerce"
    )
    forecast_time = pd.to_datetime(features["forecast_origin_timestamp"])
    assert (information_time <= forecast_time).dropna().all()
    assert not features["volume_model_ready"].any()
    assert not features["open_interest_model_ready"].any()
