from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.run_phase4b_full_production import _unit_command

from aicrops.phase4b_campaign import Phase4BCampaignSupervisor
from aicrops.phase4b_maintenance import MaintenanceControl
from aicrops.phase4b_production import ProductionUnit

ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "scripts/run_phase4b_production_service.py"


def test_maintenance_persists_across_service_restart_and_blocks_child_launch(
    tmp_path: Path,
) -> None:
    control_path = tmp_path / "maintenance.json"
    status_path = tmp_path / "service-status.json"
    command_path = tmp_path / "command.json"
    child_marker = tmp_path / "child-ran.txt"
    command_path.write_text(
        json.dumps(
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    f"Path({str(child_marker)!r}).write_text('ran')"
                ),
            ]
        ),
        encoding="utf-8",
    )
    base = [
        sys.executable,
        str(SERVICE),
        "--control",
        str(control_path),
        "--lineage",
        "phase4b-repaired-production",
        "--service-status",
        str(status_path),
    ]
    assert subprocess.run(base + ["--activate-maintenance", "cutover"], check=False).returncode == 0
    first = subprocess.run(base + ["--run-command-json", str(command_path)], check=False)
    second = subprocess.run(base + ["--run-command-json", str(command_path)], check=False)
    assert first.returncode == second.returncode == 3
    assert not child_marker.exists()
    assert json.loads(status_path.read_text(encoding="utf-8"))["status"] == "MAINTENANCE_ACTIVE"

    cleared = subprocess.run(
        base + ["--clear-maintenance", "validated restart"], check=False
    )
    launched = subprocess.run(
        base + ["--run-command-json", str(command_path)], check=False
    )
    assert cleared.returncode == launched.returncode == 0
    assert child_marker.read_text(encoding="utf-8") == "ran"


def test_campaign_guard_preserves_active_contract_and_schedules_no_successor(
    tmp_path: Path,
) -> None:
    control = MaintenanceControl(tmp_path / "maintenance.json", "phase4b-repaired-production")
    control.activate(reason="test maintenance")
    units = (ProductionUnit("Iowa", 2017), ProductionUnit("Iowa", 2018))
    launches: list[str] = []

    def command(unit: ProductionUnit) -> list[str]:
        launches.append(unit.key)
        return [sys.executable, "-c", "raise SystemExit(0)"]

    result = Phase4BCampaignSupervisor(
        units=units,
        command_builder=command,
        run_dir=tmp_path / "campaign",
        unit_root=tmp_path / "units",
        max_concurrent_units=1,
        emergency_free_bytes=1,
        poll_seconds=0.01,
        launch_guard=lambda: not control.active(),
    ).run()

    assert result["status"] == "MAINTENANCE_ACTIVE"
    assert result["maintenance_blocker"]["pending_units"] == [unit.key for unit in units]
    assert launches == []


def test_campaign_requests_stop_for_active_unit_and_treats_quiescence_as_safe(
    tmp_path: Path,
) -> None:
    units = (ProductionUnit("Iowa", 2017), ProductionUnit("Iowa", 2018))
    unit_root = tmp_path / "units"
    guard_calls = 0
    stop_requests: list[tuple[str, ...]] = []

    def guard() -> bool:
        nonlocal guard_calls
        guard_calls += 1
        return guard_calls == 1

    def command(unit: ProductionUnit) -> list[str]:
        status = unit_root / unit.key / "status.json"
        code = (
            "import json,time; from pathlib import Path; time.sleep(0.1); "
            f"p=Path({str(status)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
            "p.write_text(json.dumps({'status':'QUIESCED_AFTER_CURRENT'}))"
        )
        return [sys.executable, "-c", code]

    result = Phase4BCampaignSupervisor(
        units=units,
        command_builder=command,
        run_dir=tmp_path / "campaign",
        unit_root=unit_root,
        max_concurrent_units=2,
        emergency_free_bytes=1,
        poll_seconds=0.01,
        launch_guard=guard,
        maintenance_requester=lambda active: stop_requests.append(
            tuple(unit.key for unit in active)
        ),
    ).run()

    assert result["status"] == "MAINTENANCE_ACTIVE"
    assert result["failures"] == {}
    assert result["remaining_units"] == 2
    assert stop_requests[0] == (units[0].key,)


def test_full_production_propagates_per_unit_stop_control() -> None:
    unit = ProductionUnit("South Dakota", 2018)
    control_root = Path("controls")
    command = _unit_command(
        unit,
        processing_workers=6,
        processing_inflight_blocks=6,
        download_workers=6,
        block_size=256,
        source_read_mode="leased",
        control_root=control_root,
        lineage="phase4b-repaired-production",
    )
    stop_index = command.index("--stop-control")
    lineage_index = command.index("--recovery-lineage")
    workers_index = command.index("--processing-workers")
    inflight_index = command.index("--processing-inflight-blocks")
    source_mode_index = command.index("--source-read-mode")
    assert command[stop_index + 1].endswith("south_dakota_2018.json")
    assert command[lineage_index + 1] == "phase4b-repaired-production"
    assert command[workers_index + 1] == "6"
    assert command[inflight_index + 1] == "6"
    assert command[source_mode_index + 1] == "leased"


def test_full_production_stop_callback_persists_real_control(tmp_path: Path) -> None:
    from scripts.run_phase4b_full_production import _request_stop

    unit = ProductionUnit("Iowa", 2017)
    _request_stop((unit,), tmp_path, "scientific-hold")
    record = json.loads((tmp_path / "iowa_2017.json").read_text())
    assert record["requested_action"] == "STOP_AFTER_CURRENT"
    assert record["recovery_lineage"] == "scientific-hold"
