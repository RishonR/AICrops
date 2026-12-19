"""Durable, fail-closed stop-after-current control for Phase 4B state-year owners.

The control artifact is the authority.  A controller must consult it immediately
before every child launch and immediately after every completed child validation.
Once a request is accepted, a successor launch is prohibited even across restart.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class StopState(StrEnum):
    RUNNING_CURRENT = "RUNNING_CURRENT"
    STOP_REQUESTED = "STOP_REQUESTED"
    WAITING_FOR_CURRENT = "WAITING_FOR_CURRENT"
    CURRENT_VALIDATED = "CURRENT_VALIDATED"
    QUIESCED_AFTER_CURRENT = "QUIESCED_AFTER_CURRENT"
    BLOCKED = "BLOCKED"


class StopAfterCurrentBlocked(RuntimeError):
    """A completed child failed validation after an accepted stop request."""


@dataclass(frozen=True)
class StopRequest:
    recovery_lineage: str
    state_year: str
    reason: str
    requested_action: str = "STOP_AFTER_CURRENT"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish a complete control record with same-directory replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.{os.getpid()}.", suffix=".part", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _payload_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def request_stop_after_current(
    path: Path, request: StopRequest, *, controller_pid: int | None = None
) -> dict[str, Any]:
    """Durably accept an idempotent request before any controller may launch work.

    The exclusive sidecar prevents simultaneous supervisors from replacing a request
    with a stale RUNNING record.  An existing accepted request is retained verbatim;
    a duplicate only adds audit evidence.
    """
    lock = path.with_suffix(path.suffix + ".request.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        for _ in range(100):
            existing = _read(path)
            if existing.get("requested_action") == "STOP_AFTER_CURRENT":
                return existing
            time.sleep(0.01)
        raise RuntimeError(f"Concurrent control request cannot be reconciled: {lock}") from None
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        existing = _read(path)
        if existing.get("requested_action") == "STOP_AFTER_CURRENT":
            duplicates = list(existing.get("duplicate_requests", []))
            duplicates.append({"requested_utc": utc_now(), "requester_pid": controller_pid})
            existing["duplicate_requests"] = duplicates
            existing["updated_utc"] = utc_now()
            atomic_json(path, existing)
            return existing
        if existing and (
            existing.get("recovery_lineage") not in {None, request.recovery_lineage}
            or existing.get("state_year") not in {None, request.state_year}
        ):
            raise RuntimeError(f"Refusing to overwrite incompatible control record: {existing}")
        payload: dict[str, Any] = existing | {
            "schema_version": 1,
            "recovery_lineage": request.recovery_lineage,
            "state_year": request.state_year,
            "requested_utc": utc_now(),
            "requester_pid": controller_pid,
            "controller_pid": None,
            "requested_action": request.requested_action,
            "state": StopState.STOP_REQUESTED,
            "active_corrected_week": existing.get("active_corrected_week"),
            "child_pid": existing.get("child_pid"),
            "completion_output_path": existing.get("completion_output_path"),
            "output_sha256": existing.get("output_sha256"),
            "validation_state": existing.get("validation_state", "NOT_YET_VALIDATED"),
            "acknowledgement_utc": None,
            "reason": request.reason,
            "blocker": existing.get("blocker"),
            "duplicate_requests": list(existing.get("duplicate_requests", [])),
        }
        payload["control_sha256"] = _payload_digest(payload)
        atomic_json(path, payload)
        return payload
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass
        lock.unlink(missing_ok=True)


class StopAfterCurrentController:
    """State machine shared by an in-process owner and an adopted-child monitor."""

    def __init__(
        self,
        path: Path,
        *,
        recovery_lineage: str,
        state_year: str,
        controller_pid: int | None = None,
    ) -> None:
        self.path = path
        self.recovery_lineage = recovery_lineage
        self.state_year = state_year
        self.controller_pid = os.getpid() if controller_pid is None else controller_pid

    def record(self) -> dict[str, Any]:
        return _read(self.path)

    def stop_requested(self) -> bool:
        return self.record().get("requested_action") == "STOP_AFTER_CURRENT"

    def _transition(self, state: StopState, **fields: Any) -> dict[str, Any]:
        current = self.record()
        if not current:
            current = {
                "schema_version": 1,
                "recovery_lineage": self.recovery_lineage,
                "state_year": self.state_year,
                "requested_action": None,
                "requested_utc": None,
                "reason": None,
                "duplicate_requests": [],
            }
        if (
            current.get("recovery_lineage") != self.recovery_lineage
            or current.get("state_year") != self.state_year
        ):
            raise RuntimeError("Control record lineage or state-year mismatch")
        current |= {
            "controller_pid": self.controller_pid,
            "state": state,
            "updated_utc": utc_now(),
            **fields,
        }
        current["control_sha256"] = _payload_digest(
            {key: value for key, value in current.items() if key != "control_sha256"}
        )
        atomic_json(self.path, current)
        return current

    def before_successor_launch(self) -> bool:
        """Return false only after a durable quiescence acknowledgement exists."""
        if self.stop_requested():
            self._transition(
                StopState.QUIESCED_AFTER_CURRENT,
                active_corrected_week=None,
                child_pid=None,
                acknowledgement_utc=utc_now(),
                validation_state="NO_ACTIVE_CHILD",
                blocker=None,
            )
            return False
        self._transition(StopState.RUNNING_CURRENT, blocker=None)
        return True

    def child_started(
        self, *, window: str, child_pid: int | None, output_path: Path, child_command: list[str]
    ) -> None:
        self._transition(
            StopState.WAITING_FOR_CURRENT,
            active_corrected_week=window,
            child_pid=child_pid,
            child_command=child_command,
            completion_output_path=str(output_path.resolve()),
            validation_state="RUNNING",
            acknowledgement_utc=None,
            blocker=None,
        )

    def child_finished(
        self,
        *,
        valid: bool,
        output_path: Path,
        output_sha256: str | None,
        reasons: list[str],
        returncode: int | None,
    ) -> bool:
        """Persist validation before deciding whether another child is permitted."""
        validation_state = "PASS" if valid else "FAIL"
        self._transition(
            StopState.CURRENT_VALIDATED,
            completion_output_path=str(output_path.resolve()),
            output_sha256=output_sha256,
            validation_state=validation_state,
            validation_reasons=reasons,
            child_returncode=returncode,
            completed_utc=utc_now(),
        )
        if not valid:
            self._transition(
                StopState.BLOCKED,
                blocker="current_child_failed_or_checksum_invalid",
                acknowledgement_utc=None,
            )
            if self.stop_requested():
                raise StopAfterCurrentBlocked(
                    "Stop request retained; invalid child output fails closed"
                )
            return False
        if self.stop_requested():
            self._transition(
                StopState.QUIESCED_AFTER_CURRENT,
                child_pid=None,
                acknowledgement_utc=utc_now(),
                blocker=None,
            )
            return False
        return True

    def recover_adopted_child(
        self, *, child_pid: int | None, window: str, output_path: Path, child_command: list[str]
    ) -> dict[str, Any]:
        """Reassert ownership metadata after controller process restart.

        This does not launch a child.  It only preserves the accepted stop request and
        lets an external handoff monitor validate an already-running legacy child.
        """
        if not self.stop_requested():
            raise RuntimeError("Adoption requires a pre-existing STOP_AFTER_CURRENT request")
        return self._transition(
            StopState.WAITING_FOR_CURRENT,
            active_corrected_week=window,
            child_pid=child_pid,
            child_command=child_command,
            completion_output_path=str(output_path.resolve()),
            validation_state="ADOPTED_WAITING",
            blocker=None,
        )
