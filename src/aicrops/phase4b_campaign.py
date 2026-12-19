"""Durable per-unit Phase 4B campaign supervision and circuit breaking."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aicrops.phase4b_local import atomic_json
from aicrops.phase4b_production import (
    FailureDisposition,
    ProductionUnit,
    acquire_unit_lock,
    checkpoint_valid,
    classify_unit_failure,
)


@dataclass
class _ActiveAttempt:
    unit: ProductionUnit
    attempt: int
    process: subprocess.Popen[str]
    log_handle: Any
    log_path: Path
    started_utc: str


class Phase4BCampaignSupervisor:
    """Run a bounded process pool with persistent accounting and fail-fast safety."""

    def __init__(
        self,
        *,
        units: Sequence[ProductionUnit],
        command_builder: Callable[[ProductionUnit], list[str]],
        run_dir: Path,
        unit_root: Path,
        max_concurrent_units: int,
        transient_attempts: int = 3,
        circuit_breaker_threshold: int = 3,
        emergency_free_bytes: int = 50 * 1024**3,
        poll_seconds: float = 1.0,
        working_directory: Path | None = None,
        launch_guard: Callable[[], bool] | None = None,
        maintenance_requester: Callable[[Sequence[ProductionUnit]], None] | None = None,
    ) -> None:
        if not units or len(set(units)) != len(units):
            raise ValueError("Campaign units must be non-empty and unique")
        if not 1 <= max_concurrent_units <= 16:
            raise ValueError("max_concurrent_units must be in 1..16")
        if not 1 <= transient_attempts <= 5:
            raise ValueError("transient_attempts must be in 1..5")
        if not 2 <= circuit_breaker_threshold <= 10:
            raise ValueError("circuit_breaker_threshold must be in 2..10")
        if emergency_free_bytes < 1 or poll_seconds <= 0:
            raise ValueError("disk reserve and poll interval must be positive")
        self.units = tuple(units)
        self.command_builder = command_builder
        self.run_dir = run_dir.resolve()
        self.unit_root = unit_root.resolve()
        self.max_concurrent_units = max_concurrent_units
        self.transient_attempts = transient_attempts
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.emergency_free_bytes = emergency_free_bytes
        self.poll_seconds = poll_seconds
        self.working_directory = (
            working_directory.resolve() if working_directory is not None else self.run_dir
        )
        self.launch_guard = launch_guard or (lambda: True)
        self.maintenance_requester = maintenance_requester
        self.status_path = self.run_dir / "status.json"
        self.lock_path = self.run_dir / "campaign.lock"

    def _checkpoint_valid(self, unit: ProductionUnit) -> bool:
        return checkpoint_valid(self.unit_root / unit.key / "checkpoint.json", unit)

    def _unit_status(self, unit: ProductionUnit) -> dict[str, Any] | None:
        path = self.unit_root / unit.key / "status.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def _persist(self, state: dict[str, Any]) -> dict[str, Any]:
        state["updated_utc"] = datetime.now(UTC).isoformat()
        atomic_json(self.status_path, state)
        return state

    def _launch(self, unit: ProductionUnit, attempt: int) -> _ActiveAttempt:
        command = self.command_builder(unit)
        if not command or not all(isinstance(item, str) and item for item in command):
            raise ValueError(f"Invalid command for {unit.key}")
        log_path = self.run_dir / "logs" / f"{unit.key}.attempt-{attempt}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(  # noqa: S603
                command,
                cwd=self.working_directory,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except Exception:
            log_handle.close()
            raise
        return _ActiveAttempt(
            unit=unit,
            attempt=attempt,
            process=process,
            log_handle=log_handle,
            log_path=log_path,
            started_utc=datetime.now(UTC).isoformat(),
        )

    def _failure_record(
        self,
        active: _ActiveAttempt,
        returncode: int,
        status: dict[str, Any] | None,
        disposition: FailureDisposition,
    ) -> dict[str, Any]:
        details = status.get("failure_details") if status else None
        details = details if isinstance(details, dict) else {}
        return {
            "unit_key": active.unit.key,
            "attempt": active.attempt,
            "returncode": returncode,
            "category": disposition.category,
            "transient": disposition.transient,
            "fingerprint": disposition.fingerprint,
            "child_error_type": details.get("child_error_type") or (status or {}).get("error_type"),
            "child_error": details.get("child_error") or (status or {}).get("error"),
            "child_log_path": details.get("child_log_path") or str(active.log_path.resolve()),
            "child_status_path": str((self.unit_root / active.unit.key / "status.json").resolve()),
            "unit_status": status,
        }

    def run(self) -> dict[str, Any]:
        """Run or resume all units; return only after terminal accounting is persisted."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.unit_root.mkdir(parents=True, exist_ok=True)
        acquire_unit_lock(self.lock_path)
        pending = deque(unit for unit in self.units if not self._checkpoint_valid(unit))
        completed = {unit.key for unit in self.units if self._checkpoint_valid(unit)}
        skipped = set(completed)
        launched_keys: set[str] = set()
        attempts: Counter[str] = Counter()
        fingerprints: Counter[str] = Counter()
        failures: dict[str, dict[str, Any]] = {}
        retry_history: list[dict[str, Any]] = []
        active: dict[str, _ActiveAttempt] = {}
        circuit: dict[str, Any] | None = None
        blocked_disk: dict[str, Any] | None = None
        maintenance_blocker: dict[str, Any] | None = None
        campaign_started = time.monotonic()
        state: dict[str, Any] = {
            "schema_version": 1,
            "status": "RUNNING",
            "supervisor_pid": __import__("os").getpid(),
            "expected_units": len(self.units),
            "max_concurrent_units": self.max_concurrent_units,
            "transient_attempts": self.transient_attempts,
            "circuit_breaker_threshold": self.circuit_breaker_threshold,
            "emergency_free_bytes": self.emergency_free_bytes,
        }

        def snapshot(status: str = "RUNNING") -> dict[str, Any]:
            elapsed_seconds = max(time.monotonic() - campaign_started, 1e-9)
            newly_completed = len(completed - skipped)
            throughput = newly_completed * 3600.0 / elapsed_seconds
            remaining = len(pending) + len(active)
            estimated_remaining_seconds = (
                0.0
                if remaining == 0
                else remaining * 3600.0 / throughput
                if throughput > 0
                else None
            )
            state.update(
                {
                    "status": status,
                    "launched_units": len(launched_keys),
                    "attempts_started": sum(attempts.values()),
                    "completed_units": len(completed),
                    "skipped_units": len(skipped),
                    "failed_units": len(failures),
                    "remaining_units": remaining,
                    "elapsed_seconds": elapsed_seconds,
                    "free_bytes": shutil.disk_usage(self.unit_root).free,
                    "measured_completed_units_per_hour": throughput,
                    "estimated_remaining_seconds": estimated_remaining_seconds,
                    "completed": sorted(completed),
                    "attempt_counts": dict(sorted(attempts.items())),
                    "active_units": {
                        key: {
                            "pid": value.process.pid,
                            "attempt": value.attempt,
                            "started_utc": value.started_utc,
                            "log_path": str(value.log_path.resolve()),
                            "process_alive": value.process.poll() is None,
                        }
                        for key, value in sorted(active.items())
                    },
                    "failures": dict(sorted(failures.items())),
                    "retry_history": retry_history,
                    "circuit_breaker": circuit,
                    "disk_blocker": blocked_disk,
                    "maintenance_blocker": maintenance_blocker,
                }
            )
            return self._persist(state)

        def maintenance_requested() -> bool:
            nonlocal maintenance_blocker
            if maintenance_blocker is not None:
                return True
            if self.launch_guard():
                return False
            if self.maintenance_requester is not None:
                self.maintenance_requester(tuple(item.unit for item in active.values()))
            maintenance_blocker = {
                "state": "MAINTENANCE_ACTIVE",
                "blocked_utc": datetime.now(UTC).isoformat(),
                "pending_units": [unit.key for unit in pending],
            }
            return True

        try:
            snapshot()
            last_heartbeat = time.monotonic()
            while pending or active:
                # Observe maintenance even with every slot occupied, or with
                # no pending units. Current workers still finish naturally.
                maintenance_requested()
                while (
                    pending
                    and len(active) < self.max_concurrent_units
                    and circuit is None
                    and maintenance_blocker is None
                ):
                    free_bytes = shutil.disk_usage(self.unit_root).free
                    if free_bytes < self.emergency_free_bytes:
                        blocked_disk = {
                            "free_bytes": free_bytes,
                            "required_free_bytes": self.emergency_free_bytes,
                        }
                        break
                    unit = pending.popleft()
                    attempts[unit.key] += 1
                    launched_keys.add(unit.key)
                    active[unit.key] = self._launch(unit, attempts[unit.key])
                    snapshot()
                    maintenance_requested()
                if blocked_disk is not None and not active:
                    break
                if circuit is not None and not active:
                    break
                if maintenance_blocker is not None and not active:
                    break
                finished: list[tuple[str, _ActiveAttempt, int]] = []
                for key, item in active.items():
                    polled = item.process.poll()
                    if polled is not None:
                        finished.append((key, item, polled))
                if not finished:
                    if time.monotonic() - last_heartbeat >= 30:
                        snapshot()
                        last_heartbeat = time.monotonic()
                    time.sleep(self.poll_seconds)
                    continue
                for key, item, returncode_value in finished:
                    returncode = int(returncode_value)
                    item.log_handle.close()
                    active.pop(key)
                    if returncode == 0 and self._checkpoint_valid(item.unit):
                        completed.add(key)
                        failures.pop(key, None)
                        snapshot()
                        continue
                    unit_status = self._unit_status(item.unit)
                    if (
                        returncode == 0
                        and maintenance_blocker is not None
                        and unit_status is not None
                        and unit_status.get("status") == "QUIESCED_AFTER_CURRENT"
                    ):
                        pending.appendleft(item.unit)
                        snapshot()
                        continue
                    if returncode == 0:
                        unit_status = {
                            "error_type": "ProductionContractError",
                            "error": (
                                "Child exited zero without a checksum-valid "
                                "completed checkpoint"
                            ),
                        }
                        returncode = 2
                    disposition = classify_unit_failure(unit_status, returncode=returncode)
                    record = self._failure_record(item, returncode, unit_status, disposition)
                    if disposition.transient and item.attempt < self.transient_attempts:
                        retry_history.append(record)
                        pending.appendleft(item.unit)
                        snapshot()
                        continue
                    failures[key] = record
                    fingerprints[disposition.fingerprint] += 1
                    if fingerprints[disposition.fingerprint] >= self.circuit_breaker_threshold:
                        circuit = {
                            "tripped": True,
                            "fingerprint": disposition.fingerprint,
                            "category": disposition.category,
                            "failure_count": fingerprints[disposition.fingerprint],
                            "tripped_utc": datetime.now(UTC).isoformat(),
                        }
                    snapshot()
            if blocked_disk is not None:
                final_status = "BLOCKED_DISK"
            elif maintenance_blocker is not None:
                final_status = "MAINTENANCE_ACTIVE"
            elif circuit is not None:
                final_status = "CIRCUIT_BROKEN"
            elif len(completed) == len(self.units) and not failures:
                final_status = "PASS"
            else:
                final_status = "FAILED"
            return snapshot(final_status)
        except Exception as error:
            state["supervisor_error_type"] = type(error).__name__
            state["supervisor_error"] = str(error)
            snapshot("FAILED_SUPERVISOR")
            raise
        finally:
            for item in active.values():
                item.log_handle.close()
            self.lock_path.unlink(missing_ok=True)
