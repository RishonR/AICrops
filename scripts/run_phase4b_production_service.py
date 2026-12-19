"""Single-owner Phase 4B service launcher with durable maintenance control.

This wrapper is the top-level repository-owned restart authority.  It never starts a
campaign while maintenance is active; a Windows Scheduled Task or SCM wrapper may
restart this process safely because the persisted control is consulted before any
child process is created.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aicrops.phase4b_local import atomic_json  # noqa: E402
from aicrops.phase4b_maintenance import (  # noqa: E402
    MaintenanceActiveError,
    MaintenanceControl,
    acquire_maintenance_lock,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _command(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    valid = (
        isinstance(payload, list)
        and bool(payload)
        and all(isinstance(item, str) and item for item in payload)
    )
    if not valid:
        raise ValueError("Service command JSON must be a non-empty string list")
    return payload


def _persist(path: Path, **payload: object) -> None:
    atomic_json(path, {"schema_version": 1, "updated_utc": _now(), **payload})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--lineage", required=True)
    parser.add_argument("--service-status", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--activate-maintenance", metavar="REASON")
    actions.add_argument("--clear-maintenance", metavar="REASON")
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--run-command-json", type=Path)
    args = parser.parse_args()

    control = MaintenanceControl(args.control, args.lineage)
    if args.activate_maintenance is not None:
        record = control.activate(reason=args.activate_maintenance)
        _persist(args.service_status, status="MAINTENANCE_ACTIVE", maintenance=record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0
    if args.clear_maintenance is not None:
        record = control.clear(reason=args.clear_maintenance)
        _persist(args.service_status, status="MAINTENANCE_CLEARED", maintenance=record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0
    if args.status:
        record = control.record()
        _persist(
            args.service_status,
            status="MAINTENANCE_ACTIVE" if control.active() else "READY",
            maintenance=record,
        )
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0

    lock = args.control.with_suffix(args.control.suffix + ".service.lock")
    acquire_maintenance_lock(lock)
    try:
        try:
            control.assert_launch_allowed("production_service")
        except MaintenanceActiveError as error:
            _persist(
                args.service_status,
                status="MAINTENANCE_ACTIVE",
                maintenance=control.record(),
                blocked_launch_error=str(error),
            )
            return 3
        command = _command(args.run_command_json)
        process = subprocess.Popen(command, cwd=ROOT)  # noqa: S603
        _persist(
            args.service_status,
            status="RUNNING",
            service_pid=__import__("os").getpid(),
            campaign_pid=process.pid,
            maintenance=control.record(),
            command=command,
        )
        returncode = process.wait()
        _persist(
            args.service_status,
            status="EXITED" if returncode == 0 else "FAILED",
            maintenance=control.record(),
            command=command,
            returncode=returncode,
        )
        return returncode
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
