"""Run the resumable Phase 4B matrix from one clean repaired code identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from aicrops.phase4b_campaign import Phase4BCampaignSupervisor
from aicrops.phase4b_input_authority import resolve_boundary, resolve_cdl
from aicrops.phase4b_local import EMERGENCY_FREE_BYTES, HARD_WORKING_LIMIT_BYTES, BoundedCache
from aicrops.phase4b_maintenance import MaintenanceControl
from aicrops.phase4b_production import ProductionUnit, production_schedule
from aicrops.phase4b_stop_after_current import StopRequest, request_stop_after_current

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_ROOT = Path(os.environ.get("AICROPS_PHASE4B_RUNTIME_ROOT", str(CODE_ROOT)))
CALENDAR_DECISION = (
    DEFAULT_RUNTIME_ROOT / "artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json"
)


def _git_identity() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=CODE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=CODE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "dirty_paths": [line[3:] for line in status.stdout.splitlines() if line],
        "git_head_returncode": head.returncode,
        "git_status_returncode": status.returncode,
    }


def _configure_runtime(runtime_root: Path) -> None:
    os.environ["AICROPS_PHASE4B_RUNTIME_ROOT"] = str(runtime_root)
    import aicrops.phase4b_production as production

    production.REPOSITORY_ROOT = runtime_root


def _calendar_ready(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"ready": False, "reason": "calendar_decision_missing", "path": str(path)}
    try:
        decision = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"ready": False, "reason": "calendar_decision_invalid", "path": str(path)}
    ready = (
        decision.get("status") == "PASS_HARD_DECISION"
        and decision.get("hard_decision")
        in {"LOCAL", "LOCAL_CONTINUING_DISTRIBUTED_REQUIRED"}
        and isinstance(decision.get("local_eta_hours"), (int, float))
        and decision.get("scientific_semantics_changed") is False
    )
    return {
        "ready": ready,
        "reason": "passed" if ready else "calendar_decision_not_approved",
        "path": str(path.resolve()),
        "decision": decision,
    }


def _calendar_launch_ready(path: Path = CALENDAR_DECISION) -> dict[str, Any]:
    """Compatibility surface for the frozen measured calendar gate."""
    return _calendar_ready(path)


def _calendar_launch_token_valid(token: str | None) -> bool:
    """Validate a launch token against the exact configured decision bytes."""
    return (
        token is not None
        and CALENDAR_DECISION.is_file()
        and token == hashlib.sha256(CALENDAR_DECISION.read_bytes()).hexdigest()
    )


def _preflight(
    runtime_root: Path,
    units: tuple[ProductionUnit, ...],
    maintenance: MaintenanceControl,
) -> dict[str, Any]:
    from aicrops.phase4b_state import state_year_context

    missing_boundaries: list[str] = []
    missing_cdls: list[str] = []
    for unit in units:
        context = state_year_context(unit.state, unit.crop_year)
        boundary = resolve_boundary(context)
        cdl = resolve_cdl(context)
        if not boundary.is_file():
            missing_boundaries.append(str(boundary))
        if not cdl.is_file():
            missing_cdls.append(str(cdl))
    cache_root = runtime_root / "data/raw/phase4b_fast/weekly_cache"
    storage_gate_path = (
        runtime_root / "artifacts/phase4b_fast/PHASE4B_STORAGE_PRODUCTION_GATE.json"
    )
    calendar_path = runtime_root / "artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json"
    storage_gate = (
        json.loads(storage_gate_path.read_text(encoding="utf-8"))
        if storage_gate_path.is_file()
        else None
    )
    free_bytes = shutil.disk_usage(runtime_root).free
    working_bytes = BoundedCache(cache_root).working_bytes()
    calendar = _calendar_ready(calendar_path)
    git = _git_identity()
    ready = (
        not missing_boundaries
        and not missing_cdls
        and free_bytes >= EMERGENCY_FREE_BYTES
        and working_bytes < HARD_WORKING_LIMIT_BYTES
        and isinstance(storage_gate, dict)
        and storage_gate.get("status") == "PASS"
        and calendar["ready"]
        and not maintenance.active()
        and not git["dirty_paths"]
    )
    return {
        "ready": ready,
        "expected_units": len(units),
        "runtime_root": str(runtime_root),
        "code_root": str(CODE_ROOT),
        "git": git,
        "maintenance": maintenance.record(),
        "missing_boundary_references": sorted(set(missing_boundaries)),
        "missing_cdl_files": sorted(set(missing_cdls)),
        "free_bytes": free_bytes,
        "emergency_free_bytes": EMERGENCY_FREE_BYTES,
        "cache_working_bytes": working_bytes,
        "cache_hard_working_bytes": HARD_WORKING_LIMIT_BYTES,
        "storage_gate_path": str(storage_gate_path.resolve()),
        "storage_gate_pass": isinstance(storage_gate, dict)
        and storage_gate.get("status") == "PASS",
        "calendar_launch_gate": calendar,
    }


def _unit_command(
    unit: ProductionUnit,
    *,
    processing_workers: int,
    processing_inflight_blocks: int,
    download_workers: int,
    block_size: int,
    source_read_mode: str,
    control_root: Path,
    lineage: str,
) -> list[str]:
    return [
        sys.executable,
        str(CODE_ROOT / "scripts/run_phase4b_state_year.py"),
        "--state",
        unit.state,
        "--year",
        str(unit.crop_year),
        "--processing-workers",
        str(processing_workers),
        "--processing-inflight-blocks",
        str(processing_inflight_blocks),
        "--download-workers",
        str(download_workers),
        "--block-size",
        str(block_size),
        "--source-read-mode",
        source_read_mode,
        "--stop-control",
        str(control_root / f"{unit.key}.json"),
        "--recovery-lineage",
        lineage,
    ]


def _request_stop(
    units: tuple[ProductionUnit, ...], control_root: Path, lineage: str
) -> None:
    for unit in units:
        request_stop_after_current(
            control_root / f"{unit.key}.json",
            StopRequest(lineage, unit.key, "service-level maintenance active"),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT)
    parser.add_argument("--maintenance-control", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--recovery-lineage", required=True)
    parser.add_argument("--expected-git-sha")
    parser.add_argument("--unit", action="append", default=[])
    parser.add_argument("--max-concurrent-units", type=int, default=3)
    parser.add_argument("--workers-per-unit", type=int, default=6)
    parser.add_argument("--processing-inflight-blocks-per-unit", type=int, default=6)
    parser.add_argument("--download-workers-per-unit", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument(
        "--source-read-mode", choices=("protected", "leased"), default="leased"
    )
    parser.add_argument("--transient-attempts", type=int, default=3)
    parser.add_argument("--circuit-breaker-threshold", type=int, default=3)
    parser.add_argument("--calendar-decision-sha256")
    args = parser.parse_args()

    runtime_root = args.runtime_root.resolve()
    _configure_runtime(runtime_root)
    schedule = production_schedule()
    by_key = {unit.key: unit for unit in schedule}
    if args.unit:
        unknown = sorted(set(args.unit) - set(by_key))
        if unknown:
            raise ValueError(f"Unknown requested units: {unknown}")
        units = tuple(by_key[key] for key in args.unit)
    else:
        units = schedule
    maintenance = MaintenanceControl(args.maintenance_control, args.recovery_lineage)
    readiness = _preflight(runtime_root, units, maintenance)
    if args.check:
        print(json.dumps(readiness, indent=2))
        return 0 if readiness["ready"] else 2
    if not readiness["ready"]:
        raise RuntimeError(f"Full production preflight failed: {readiness}")
    git = readiness["git"]
    if args.expected_git_sha is None or git["head"] != args.expected_git_sha:
        raise RuntimeError("Production launch is not bound to the exact clean Git SHA")
    calendar_path = runtime_root / "artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json"
    expected_calendar = hashlib.sha256(calendar_path.read_bytes()).hexdigest()
    if args.calendar_decision_sha256 != expected_calendar:
        raise RuntimeError("Production launch is not bound to the exact calendar decision")

    control_root = args.control_root.resolve()
    run_dir = runtime_root / "artifacts/phase4b_local_backend/full_production_repaired"
    unit_root = runtime_root / "artifacts/phase4b_local_backend/production"
    result = Phase4BCampaignSupervisor(
        units=units,
        command_builder=lambda unit: _unit_command(
            unit,
            processing_workers=args.workers_per_unit,
            processing_inflight_blocks=args.processing_inflight_blocks_per_unit,
            download_workers=args.download_workers_per_unit,
            block_size=args.block_size,
            source_read_mode=args.source_read_mode,
            control_root=control_root,
            lineage=args.recovery_lineage,
        ),
        run_dir=run_dir,
        unit_root=unit_root,
        max_concurrent_units=args.max_concurrent_units,
        transient_attempts=args.transient_attempts,
        circuit_breaker_threshold=args.circuit_breaker_threshold,
        emergency_free_bytes=EMERGENCY_FREE_BYTES,
        working_directory=runtime_root,
        launch_guard=lambda: not maintenance.active(),
        maintenance_requester=lambda active: _request_stop(
            tuple(active), control_root, args.recovery_lineage
        ),
    ).run()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"PASS", "MAINTENANCE_ACTIVE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
