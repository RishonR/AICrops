"""Governed legacy-to-cooperative handoff helpers.

This module never discovers or signals production processes by default.  It creates
the durable request first, adopts an already-running child without becoming its
parent, and supplies an explicitly gated retirement primitive for a legacy parent
only after an independently recorded controlled proof.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aicrops.phase4b_production import sha256_file
from aicrops.phase4b_stop_after_current import (
    StopAfterCurrentController,
    StopRequest,
    request_stop_after_current,
)


def process_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import psutil  # type: ignore[import-untyped]

            return bool(psutil.Process(pid).is_running())
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except (OSError, SystemError):
        return False
    return True


def validate_phase4b_week(path: Path, authority_key: str) -> list[str]:
    if not path.is_file():
        return ["result_missing"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"result_unreadable:{type(error).__name__}:{error}"]
    reasons: list[str] = []
    if payload.get("status") != "PASS":
        reasons.append(f"status_not_pass:{payload.get('status')!r}")
    if payload.get("mismatch_count") != 0:
        reasons.append(f"mismatch_count_not_zero:{payload.get('mismatch_count')!r}")
    if payload.get("authority_key") != authority_key:
        reasons.append(f"authority_key_mismatch:{payload.get('authority_key')!r}")
    if not isinstance(payload.get("candidate_weekly_row"), dict):
        reasons.append("candidate_weekly_row_missing")
    return reasons


def adopt_current_child_once(
    *,
    control_path: Path,
    lineage: str,
    state_year: str,
    window: str,
    child_pid: int | None,
    output_path: Path,
    child_command: list[str],
    validator: Callable[[Path, str], list[str]] = validate_phase4b_week,
) -> dict[str, Any]:
    """Publish durable adopted-child state or terminal quiescence in one observation.

    No new subprocess is launched here.  Re-running after monitor/controller crash is
    safe: the original request is required and remains the controlling authority.
    """
    request_stop_after_current(
        control_path,
        StopRequest(lineage, state_year, "governed legacy handoff"),
    )
    controller = StopAfterCurrentController(
        control_path, recovery_lineage=lineage, state_year=state_year
    )
    if process_alive(child_pid):
        return controller.recover_adopted_child(
            child_pid=child_pid,
            window=window,
            output_path=output_path,
            child_command=child_command,
        )
    state = state_year.rsplit("_", 1)[0].replace("_", " ").title()
    reasons = validator(output_path, f"{state}|{window}")
    valid = not reasons
    controller.child_finished(
        valid=valid,
        output_path=output_path,
        output_sha256=sha256_file(output_path) if valid else None,
        reasons=reasons,
        returncode=None,
    )
    return controller.record()


def retirement_plan(
    *,
    legacy_parent_pid: int,
    expected_command_digest: str,
    controlled_proof_path: Path,
) -> dict[str, Any]:
    """Create auditable prerequisites; does not signal a live process."""
    return {
        "schema_version": 1,
        "action": "RETIRE_LEGACY_PARENT_AFTER_CHILD_ADOPTION",
        "legacy_parent_pid": legacy_parent_pid,
        "expected_command_sha256": expected_command_digest,
        "controlled_proof_path": str(controlled_proof_path.resolve()),
        "controlled_proof_sha256": sha256_file(controlled_proof_path)
        if controlled_proof_path.is_file()
        else None,
        "preconditions": [
            "STOP_AFTER_CURRENT request accepted",
            "adopted child record written",
            "child independence controlled proof PASS",
            "all legacy restart authorities retired before legacy parent",
            "exact parent PID and command digest re-confirmed immediately before retirement",
        ],
    }


def retire_legacy_parent(
    *,
    pid: int,
    expected_command: str,
    controlled_proof_path: Path,
) -> None:
    """Terminate only an exact legacy parent after proof and preconditions are checked.

    This intentionally has no recursive/tree kill behavior: corrected-week children
    must remain untouched.  The caller is responsible for proving every outer restart
    authority has already been retired.
    """
    if not controlled_proof_path.is_file():
        raise RuntimeError("Refusing legacy retirement without controlled proof artifact")
    proof = json.loads(controlled_proof_path.read_text(encoding="utf-8"))
    if proof.get("status") != "PASS":
        raise RuntimeError("Refusing legacy retirement: controlled proof is not PASS")
    try:
        import psutil

        process = psutil.Process(pid)
        actual = " ".join(process.cmdline())
    except Exception as error:  # pragma: no cover - platform process errors are caller evidence
        raise RuntimeError(f"Cannot verify legacy parent {pid}: {error}") from error
    if hashlib.sha256(actual.encode("utf-8")).hexdigest() != hashlib.sha256(
        expected_command.encode("utf-8")
    ).hexdigest():
        raise RuntimeError("Refusing legacy retirement: exact command identity mismatch")
    if os.name == "nt":
        process.terminate()
    else:
        os.kill(pid, signal.SIGTERM)
