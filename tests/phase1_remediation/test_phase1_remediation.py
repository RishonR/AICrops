"""Tests for Phase 1B settlement-validation remediation."""

# ruff: noqa: E501

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from aicrops.audit.phase1_remediation import (
    RemediationError,
    exact_ticks,
    read_csv,
    validate_outputs,
    verify_baseline,
)

ROOT = Path(__file__).resolve().parents[2]


def test_exact_ticks_enforces_quarter_cent_grid() -> None:
    assert exact_ticks("326.25") == 1305
    assert exact_ticks(Decimal("566.50")) == 2266
    with pytest.raises(RemediationError, match="off the quarter-cent grid"):
        exact_ticks("326.10")


def test_frozen_baseline_and_original_unresolved_ids() -> None:
    baseline = verify_baseline(ROOT)
    assert len(baseline["raw_hashes"]) == 45
    assert baseline["sample_sha256"] == "247ab256f9d5c8288c9f8a5ea6c2c530302aa7156d39cec6f87f169072c8ee2a"
    assert len(baseline["unresolved"]) == 36


def test_remediation_preserves_sealed_observations() -> None:
    sample = {row["validation_id"]: row for row in read_csv(ROOT / "artifacts/phase1/settlement_validation_sample_plan.csv")}
    targets = read_csv(ROOT / "artifacts/phase1_remediation/unresolved_reference_targets.csv")
    assert len(targets) == 36
    for target in targets:
        original = sample[target["validation_id"]]
        assert target["trade_date"] == original["trade_date"]
        assert target["contract_symbol"] == original["contract_symbol"]


def test_new_comparisons_are_exact_and_provenanced() -> None:
    comparisons = read_csv(ROOT / "artifacts/phase1_remediation/new_settlement_comparisons.csv")
    inventory = {row["reference_id"]: row for row in read_csv(ROOT / "artifacts/phase1_remediation/reference_inventory.csv")}
    assert len(comparisons) == 18
    assert all(row["tick_difference"] == "0" and row["exact_match"] == "True" for row in comparisons)
    assert all(row["reference_id"] in inventory for row in comparisons)


def test_finalized_remediation_outputs_validate() -> None:
    if (ROOT / "data/processed/corn_december_contract_daily.parquet").exists():
        # Once the separately authorized Phase 2 has begun, the historical
        # Phase 1B boundary validator must still reject Phase 2 products.
        with pytest.raises(RemediationError, match="forbidden Phase 2 processed product"):
            validate_outputs(ROOT)
    else:
        details = validate_outputs(ROOT)
        assert details[-1] == "PHASE1_REMEDIATION_VALIDATION=PASS"
        assert "phase2_processed_panel_absent=true" in details
        assert "approved_amendment_consistency=true" in details


def test_approved_amendment_authorizes_only_provider_qualified_field() -> None:
    readiness = json.loads(
        (ROOT / "artifacts/phase1_remediation/remediated_phase1_readiness_decision.json").read_text(
            encoding="utf-8"
        )
    )
    adjudication = json.loads(
        (ROOT / "artifacts/phase1_remediation/settlement_field_adjudication.json").read_text(
            encoding="utf-8"
        )
    )
    assert readiness["protocol_amendment_status"] == "approved"
    assert readiness["user_approval_required"] is False
    assert readiness["primary_december_settlement_validation"] == "pass_with_documented_limitations"
    assert readiness["phase2_primary_panel_authorization"] == "pass"
    assert readiness["authorized_close_field_name"] == "kinetick_settlement_adjusted_close"
    assert adjudication["provider_documentation_supports_settlement_adjustment"] is True
    assert adjudication["historical_applicability_supported"] == "pass_with_documented_limitations"
    assert "official_CME_settlement" in adjudication["prohibited_terminology"]


def test_archival_gaps_remain_visible_after_approval() -> None:
    targets = read_csv(ROOT / "artifacts/phase1_remediation/unresolved_reference_targets.csv")
    assert sum(row["final_status"] == "reference_unavailable" for row in targets) == 18
    assert sum(row["final_status"] == "exact_match" for row in targets) == 18
