"""Durable top-level maintenance control for Phase 4B launch authorities.

The control file is intentionally outside scientific artifacts.  It fails closed:
while maintenance is active, service, campaign, and state-year launch boundaries
must refuse to start successor work.  Clearing maintenance is an explicit action.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aicrops.phase4b_local import _pid_is_alive, atomic_json


class MaintenanceActiveError(RuntimeError):
    """Raised before a launch authority can schedule work during maintenance."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


@dataclass(frozen=True)
class MaintenanceControl:
    """Atomic persisted maintenance state shared by every launch authority."""

    path: Path
    lineage: str

    def record(self) -> dict[str, Any]:
        return _read(self.path)

    def active(self) -> bool:
        record = self.record()
        return (
            record.get("schema_version") == 1
            and record.get("lineage") == self.lineage
            and record.get("state") == "MAINTENANCE_ACTIVE"
            and record.get("no_new_legacy_work") is True
        )

    def activate(self, *, reason: str, requester_pid: int | None = None) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("Maintenance reason is required")
        requester = os.getpid() if requester_pid is None else requester_pid
        previous = self.record()
        if previous and previous.get("lineage") not in {None, self.lineage}:
            raise RuntimeError("Refusing to overwrite incompatible maintenance lineage")
        payload = previous | {
            "schema_version": 1,
            "lineage": self.lineage,
            "state": "MAINTENANCE_ACTIVE",
            "no_new_legacy_work": True,
            "reason": reason,
            "requested_utc": previous.get("requested_utc") or _utc_now(),
            "requester_pid": requester,
            "updated_utc": _utc_now(),
        }
        atomic_json(self.path, payload)
        return payload

    def clear(self, *, reason: str, requester_pid: int | None = None) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("Maintenance-clear reason is required")
        previous = self.record()
        if previous.get("lineage") not in {None, self.lineage}:
            raise RuntimeError("Refusing to clear incompatible maintenance lineage")
        payload = previous | {
            "schema_version": 1,
            "lineage": self.lineage,
            "state": "MAINTENANCE_CLEARED",
            "no_new_legacy_work": False,
            "clear_reason": reason,
            "clearer_pid": os.getpid() if requester_pid is None else requester_pid,
            "updated_utc": _utc_now(),
        }
        atomic_json(self.path, payload)
        return payload

    def assert_launch_allowed(self, authority: str) -> None:
        if not authority.strip():
            raise ValueError("Launch authority is required")
        if self.active():
            raise MaintenanceActiveError(
                f"Phase 4B maintenance is active; launch prohibited for {authority}: "
                f"{self.path}"
            )


def stale_lock_owner(path: Path) -> int | None:
    """Return a live maintenance owner PID, reclaiming only a demonstrably stale lock."""
    record = _read(path)
    try:
        pid = int(record["pid"])
    except (KeyError, TypeError, ValueError):
        return None
    return pid if _pid_is_alive(pid) else None


def acquire_maintenance_lock(path: Path, *, timeout_seconds: float = 30.0) -> int:
    """Serialize a service launch/maintenance transition without stale lock leakage."""
    started = time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            if stale_lock_owner(path) is None:
                path.unlink(missing_ok=True)
                continue
            if time.monotonic() - started >= timeout_seconds:
                raise RuntimeError(f"Timed out waiting for maintenance lock: {path}") from error
            time.sleep(0.05)
            continue
        try:
            lock_record = {"pid": os.getpid(), "created_utc": _utc_now()}
            os.write(descriptor, json.dumps(lock_record).encode())
        finally:
            os.close(descriptor)
        return os.getpid()
