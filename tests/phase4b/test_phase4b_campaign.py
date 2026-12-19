from __future__ import annotations

import json
import sys
from pathlib import Path

from aicrops.phase4b_campaign import Phase4BCampaignSupervisor
from aicrops.phase4b_production import ProductionUnit


def _deterministic_failure_command(unit_root: Path, unit: ProductionUnit) -> list[str]:
    status = unit_root / unit.key / "status.json"
    payload = {
        "status": "FAILED",
        "failure_details": {
            "child_error_type": "DiskBudgetError",
            "child_error": "Hard Phase 4B working-data ceiling would be crossed",
        },
    }
    code = (
        "from pathlib import Path; import json; "
        f"p=Path({str(status)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
        f"p.write_text({json.dumps(json.dumps(payload))}, encoding='utf-8'); "
        "raise SystemExit(1)"
    )
    return [sys.executable, "-c", code]


def _transient_then_pass_command(unit_root: Path, unit: ProductionUnit) -> list[str]:
    unit_dir = unit_root / unit.key
    counter = unit_dir / "attempt.txt"
    status = unit_dir / "status.json"
    output = unit_dir / "week.json"
    checkpoint = unit_dir / "checkpoint.json"
    transient = {
        "status": "FAILED",
        "failure_details": {
            "child_error_type": "TransientSourceError",
            "child_error": "Transient range retries exhausted for scene|B02",
        },
    }
    code = "\n".join(
        [
            "from pathlib import Path",
            "import json, hashlib",
            f"d=Path({str(unit_dir)!r})",
            "d.mkdir(parents=True, exist_ok=True)",
            f"c=Path({str(counter)!r})",
            "n=int(c.read_text()) if c.exists() else 0",
            "c.write_text(str(n+1))",
            f"s=Path({str(status)!r})",
            f"o=Path({str(output)!r})",
            f"cp=Path({str(checkpoint)!r})",
            f"transient={transient!r}",
            "if n == 0:",
            "    s.write_text(json.dumps(transient))",
            "    raise SystemExit(1)",
            "o.write_text('science')",
            "digest=hashlib.sha256(o.read_bytes()).hexdigest()",
            f"payload={{'schema_version':2,'status':'PASS','unit_key':{unit.key!r},'expected_windows':1,'completed_windows':1}}",
            "payload['outputs']=[{'path':str(o),'sha256':digest}]",
            "cp.write_text(json.dumps(payload))",
        ]
    )
    return [sys.executable, "-c", code]


def test_campaign_circuit_breaks_before_launching_all_systemic_failures(tmp_path: Path) -> None:
    units = tuple(ProductionUnit("Iowa", year) for year in range(2017, 2023))
    unit_root = tmp_path / "units"
    supervisor = Phase4BCampaignSupervisor(
        units=units,
        command_builder=lambda unit: _deterministic_failure_command(unit_root, unit),
        run_dir=tmp_path / "campaign",
        unit_root=unit_root,
        max_concurrent_units=1,
        transient_attempts=2,
        circuit_breaker_threshold=3,
        emergency_free_bytes=1,
        poll_seconds=0.01,
    )

    result = supervisor.run()

    assert result["status"] == "CIRCUIT_BROKEN"
    assert result["launched_units"] == 3
    assert result["failed_units"] == 3
    assert result["remaining_units"] == 3
    assert result["circuit_breaker"]["fingerprint"].startswith("DiskBudgetError:")
    assert all(row["child_error_type"] == "DiskBudgetError" for row in result["failures"].values())
    persisted = json.loads((tmp_path / "campaign/status.json").read_text(encoding="utf-8"))
    assert persisted == result


def test_campaign_retries_transient_then_checksum_skips_completed_unit(tmp_path: Path) -> None:
    unit = ProductionUnit("Illinois", 2020)
    unit_root = tmp_path / "units"

    first = Phase4BCampaignSupervisor(
        units=(unit,),
        command_builder=lambda value: _transient_then_pass_command(unit_root, value),
        run_dir=tmp_path / "campaign",
        unit_root=unit_root,
        max_concurrent_units=1,
        transient_attempts=2,
        circuit_breaker_threshold=3,
        emergency_free_bytes=1,
        poll_seconds=0.01,
    ).run()

    assert first["status"] == "PASS"
    assert first["attempt_counts"] == {unit.key: 2}
    assert len(first["retry_history"]) == 1
    assert first["failures"] == {}
    assert first["free_bytes"] > 0
    assert first["measured_completed_units_per_hour"] > 0
    assert first["estimated_remaining_seconds"] == 0

    second = Phase4BCampaignSupervisor(
        units=(unit,),
        command_builder=lambda value: _transient_then_pass_command(unit_root, value),
        run_dir=tmp_path / "campaign-resume",
        unit_root=unit_root,
        max_concurrent_units=1,
        emergency_free_bytes=1,
        poll_seconds=0.01,
    ).run()
    assert second["status"] == "PASS"
    assert second["skipped_units"] == 1
    assert second["launched_units"] == 0
    assert (unit_root / unit.key / "attempt.txt").read_text() == "2"
