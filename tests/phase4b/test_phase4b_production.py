from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from scripts.run_phase4b_full_production import (
    _calendar_launch_ready,
    _calendar_launch_token_valid,
)

from aicrops.phase4b_production import (
    FailureDisposition,
    ProductionContractError,
    ProductionUnit,
    acquire_unit_lock,
    boundary_reference_path,
    checkpoint_valid,
    classify_unit_failure,
    production_schedule,
    production_units,
)


def test_production_matrix_is_exact_and_deterministic() -> None:
    first = production_units()
    second = production_units()
    assert first == second
    assert len(first) == 90
    assert len(set(first)) == 90
    assert first[0] == ProductionUnit("Iowa", 2017)
    assert first[-1] == ProductionUnit("Missouri", 2025)


def test_production_schedule_groups_years_for_cross_state_source_reuse() -> None:
    schedule = production_schedule()
    assert len(schedule) == 90
    assert schedule[:3] == (
        ProductionUnit("Iowa", 2017),
        ProductionUnit("Illinois", 2017),
        ProductionUnit("Nebraska", 2017),
    )
    assert schedule[9] == ProductionUnit("Missouri", 2017)
    assert schedule[10] == ProductionUnit("Iowa", 2018)
    assert set(schedule) == set(production_units())


def test_iowa_retains_reconciled_boundary_while_other_states_use_portable() -> None:
    assert boundary_reference_path("Iowa").name == "iowa_epsg5070_boundary_weights.json"
    assert (
        boundary_reference_path("Illinois").name
        == "illinois_epsg5070_portable_weights.json"
    )


def test_checkpoint_skip_requires_exact_output_digest(tmp_path: Path) -> None:
    unit = ProductionUnit("Illinois", 2020)
    output = tmp_path / "weekly.json"
    output.write_text("authoritative")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "status": "PASS",
                "schema_version": 2,
                "unit_key": unit.key,
                "expected_windows": 1,
                "completed_windows": 1,
                "outputs": [
                    {
                        "path": str(output),
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    assert checkpoint_valid(checkpoint, unit)
    output.write_text("tampered")
    assert not checkpoint_valid(checkpoint, unit)


def test_checkpoint_rejects_pre_robustness_schema(tmp_path: Path) -> None:
    unit = ProductionUnit("Indiana", 2017)
    output = tmp_path / "weekly.json"
    output.write_text("authoritative")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "PASS",
                "unit_key": unit.key,
                "expected_windows": 1,
                "completed_windows": 1,
                "outputs": [
                    {
                        "path": str(output),
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    assert not checkpoint_valid(checkpoint, unit)


def test_unit_lock_rejects_duplicate_and_reclaims_stale(tmp_path: Path) -> None:
    lock = tmp_path / "unit.lock"
    assert acquire_unit_lock(lock) == os.getpid()
    with pytest.raises(ProductionContractError, match="already active"):
        acquire_unit_lock(lock)
    lock.write_text(json.dumps({"pid": 999_999_999}))
    assert acquire_unit_lock(lock) == os.getpid()


def test_unit_failure_classification_distinguishes_systemic_and_transient() -> None:
    systemic = classify_unit_failure(
        {
            "failure_details": {
                "child_error_type": "DiskBudgetError",
                "child_error": "Hard Phase 4B working-data ceiling would be crossed",
            }
        },
        returncode=1,
    )
    assert systemic == FailureDisposition(
        category="systemic_deterministic",
        transient=False,
        fingerprint="DiskBudgetError:Hard Phase 4B working-data ceiling would be crossed",
    )

    transient = classify_unit_failure(
        {
            "failure_details": {
                "child_error_type": "TransientSourceError",
                "child_error": "Transient range retries exhausted for scene|B02",
            }
        },
        returncode=1,
    )
    assert transient.category == "transient_source"
    assert transient.transient is True
    assert transient.fingerprint == "TransientSourceError:Transient range retries exhausted"

    authorization = classify_unit_failure(
        {
            "failure_details": {
                "child_error_type": "ProtectedSourceAuthorizationError",
                "child_error": "Protected-object authorization failed after retries",
            }
        },
        returncode=1,
    )
    assert authorization == FailureDisposition(
        category="authorization_source",
        transient=True,
        fingerprint="ProtectedSourceAuthorizationError:authorization",
    )


def test_full_production_requires_a_measured_local_calendar_decision(tmp_path: Path) -> None:
    decision = tmp_path / "calendar.json"
    assert _calendar_launch_ready(decision)["ready"] is False

    decision.write_text(
        json.dumps(
            {
                "status": "PASS_HARD_DECISION",
                "hard_decision": "LOCAL",
                "local_eta_hours": 167.9,
                "deadline_hours": 168.0,
                "scientific_semantics_changed": False,
            }
        ),
        encoding="utf-8",
    )
    assert _calendar_launch_ready(decision)["ready"] is True

    decision.write_text(
        json.dumps(
            {
                "status": "PASS_HARD_DECISION",
                "hard_decision": "DISTRIBUTED_REQUIRED",
                "local_eta_hours": 168.1,
                "deadline_hours": 168.0,
                "scientific_semantics_changed": False,
            }
        ),
        encoding="utf-8",
    )
    assert _calendar_launch_ready(decision)["ready"] is False


def test_full_production_allows_explicit_local_continuation_with_distributed_contingency(
    tmp_path: Path,
) -> None:
    decision = tmp_path / "calendar.json"
    decision.write_text(
        json.dumps(
            {
                "status": "PASS_HARD_DECISION",
                "hard_decision": "LOCAL_CONTINUING_DISTRIBUTED_REQUIRED",
                "local_eta_hours": 200.0,
                "deadline_hours": 168.0,
                "scientific_semantics_changed": False,
            }
        ),
        encoding="utf-8",
    )
    assert _calendar_launch_ready(decision)["ready"] is True


def test_calendar_launch_token_binds_production_to_exact_decision_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_phase4b_full_production as runner

    decision = tmp_path / "calendar.json"
    decision.write_text('{"approved":true}', encoding="utf-8")
    monkeypatch.setattr(runner, "CALENDAR_DECISION", decision)
    digest = hashlib.sha256(decision.read_bytes()).hexdigest()
    assert _calendar_launch_token_valid(digest)
    assert not _calendar_launch_token_valid("0" * 64)
    decision.write_text('{"approved":false}', encoding="utf-8")
    assert not _calendar_launch_token_valid(digest)
