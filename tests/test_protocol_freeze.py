from __future__ import annotations

import json
from pathlib import Path

from scripts.validate_protocol_freeze import OUT, ProtocolFreezeError, bundle_digest, validate


def test_protocol_freeze_verifies() -> None:
    result = validate()
    assert result["status"] == "PASS"
    assert result["checks"] == 22


def test_protocol_hash_replays_from_complete_bundle() -> None:
    expected = (OUT / "protocol.sha256").read_text(encoding="ascii").split()[0]
    assert bundle_digest() == expected


def test_global_scope_is_target_blind_and_above_threshold() -> None:
    scope = json.loads((OUT / "global_scope_rule.json").read_text(encoding="utf-8"))
    assert scope["target_blind"] is True
    assert scope["coverage_threshold"] == 0.90
    assert scope["cumulative_production_coverage"] >= scope["coverage_threshold"]
    assert "futures_returns" in scope["forbidden_inputs"]


def test_reconciliation_classifies_every_protocol_section() -> None:
    reconciliation = json.loads(
        (OUT / "reconciliation.json").read_text(encoding="utf-8")
    )
    sections = reconciliation["section_classification"]
    assert len(sections) == 26
    assert sections["N_statistical_inference"] == "CONFLICT_IMPLEMENTATION_ALIGNMENT_REQUIRED"


def test_corrupt_component_hash_fails_closed(tmp_path: Path, monkeypatch) -> None:
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    protocol["components"]["statistics_contract.json"] = "0" * 64
    copied = tmp_path / "protocol.json"
    copied.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr("scripts.validate_protocol_freeze.read_json", lambda name: protocol if name == "protocol.json" else json.loads((OUT / name).read_text(encoding="utf-8")))
    try:
        validate()
    except ProtocolFreezeError as error:
        assert "component hash drift" in str(error)
    else:
        raise AssertionError("hash drift must fail closed")
