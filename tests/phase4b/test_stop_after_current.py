from __future__ import annotations

# ruff: noqa: E501
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from aicrops.phase4b_legacy_handoff import adopt_current_child_once
from aicrops.phase4b_stop_after_current import (
    StopAfterCurrentBlocked,
    StopAfterCurrentController,
    StopRequest,
    StopState,
    request_stop_after_current,
)

LINEAGE = "test-lineage"
UNIT = "indiana_2018"
WINDOW = "2018_20180521"


def request(path: Path) -> dict[str, object]:
    return request_stop_after_current(path, StopRequest(LINEAGE, UNIT, "test"), controller_pid=101)


def controller(path: Path, pid: int = 202) -> StopAfterCurrentController:
    return StopAfterCurrentController(path, recovery_lineage=LINEAGE, state_year=UNIT, controller_pid=pid)


def pass_output(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "mismatch_count": 0,
                "authority_key": "Indiana|2018_20180521",
                "candidate_weekly_row": {"state": "Indiana"},
            }
        ),
        encoding="utf-8",
    )


def test_request_before_child_launch_quiesces_without_launch(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    request(control)
    assert controller(control).before_successor_launch() is False
    assert controller(control).record()["state"] == StopState.QUIESCED_AFTER_CURRENT


def test_request_while_child_running_preserves_current_child(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    owner = controller(control)
    assert owner.before_successor_launch() is True
    output = tmp_path / "week.json"
    owner.child_started(window=WINDOW, child_pid=123, output_path=output, child_command=["child"])
    request(control)
    assert controller(control).record()["child_pid"] == 123
    assert controller(control).record()["state"] == StopState.STOP_REQUESTED


def test_valid_child_completion_acknowledges_quiescence_and_blocks_successor(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    owner = controller(control)
    owner.before_successor_launch()
    owner.child_started(window=WINDOW, child_pid=123, output_path=output, child_command=["child"])
    request(control)
    pass_output(output)
    assert owner.child_finished(valid=True, output_path=output, output_sha256="abc", reasons=[], returncode=0) is False
    assert owner.record()["state"] == StopState.QUIESCED_AFTER_CURRENT
    assert owner.before_successor_launch() is False


def test_child_failure_fails_closed_after_stop(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    owner = controller(control)
    owner.child_started(window=WINDOW, child_pid=123, output_path=output, child_command=["child"])
    request(control)
    with pytest.raises(StopAfterCurrentBlocked):
        owner.child_finished(valid=False, output_path=output, output_sha256=None, reasons=["result_missing"], returncode=23)
    assert owner.record()["state"] == StopState.BLOCKED


def test_restart_retains_request_and_prevents_launch(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    request(control)
    restarted = controller(control, pid=303)
    assert restarted.before_successor_launch() is False
    assert restarted.record()["requested_action"] == "STOP_AFTER_CURRENT"
    assert restarted.record()["controller_pid"] == 303


def test_request_survives_process_restart(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    request(control)
    code = (
        "from pathlib import Path; from aicrops.phase4b_stop_after_current import StopAfterCurrentController; "
        f"c=StopAfterCurrentController(Path(r'{control}'), recovery_lineage='{LINEAGE}', state_year='{UNIT}'); "
        "raise SystemExit(0 if not c.before_successor_launch() else 1)"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False, env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")})
    assert completed.returncode == 0
    assert controller(control).record()["state"] == StopState.QUIESCED_AFTER_CURRENT


def test_duplicate_stop_requests_are_idempotent(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    first = request(control)
    second = request(control)
    assert second["requested_utc"] == first["requested_utc"]
    assert len(second["duplicate_requests"]) == 1


def test_simultaneous_supervisors_preserve_one_request(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    errors: list[Exception] = []

    def submit() -> None:
        try:
            request(control)
        except Exception as error:  # pragma: no cover - asserted below
            errors.append(error)

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    record = controller(control).record()
    assert record["requested_action"] == "STOP_AFTER_CURRENT"
    assert record["recovery_lineage"] == LINEAGE


def test_no_successor_launch_after_valid_completion(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    owner = controller(control)
    owner.child_started(window=WINDOW, child_pid=123, output_path=output, child_command=["child"])
    request(control)
    pass_output(output)
    owner.child_finished(valid=True, output_path=output, output_sha256="abc", reasons=[], returncode=0)
    assert owner.before_successor_launch() is False


def test_checksum_invalid_output_fails_closed(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    owner = controller(control)
    owner.child_started(window=WINDOW, child_pid=123, output_path=output, child_command=["child"])
    request(control)
    with pytest.raises(StopAfterCurrentBlocked):
        owner.child_finished(valid=False, output_path=output, output_sha256=None, reasons=["sha256_mismatch"], returncode=0)
    assert owner.record()["validation_state"] == "FAIL"


def test_crash_after_child_completion_recovers_to_quiescence(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    request(control)
    pass_output(output)
    record = adopt_current_child_once(
        control_path=control,
        lineage=LINEAGE,
        state_year=UNIT,
        window=WINDOW,
        child_pid=None,
        output_path=output,
        child_command=["child"],
    )
    assert record["state"] == StopState.QUIESCED_AFTER_CURRENT


def test_crash_before_acknowledgement_recovers_from_persisted_request(tmp_path: Path) -> None:
    control, output = tmp_path / "control.json", tmp_path / "week.json"
    request(control)
    owner = controller(control)
    owner.child_started(window=WINDOW, child_pid=None, output_path=output, child_command=["child"])
    pass_output(output)
    recovered = adopt_current_child_once(
        control_path=control,
        lineage=LINEAGE,
        state_year=UNIT,
        window=WINDOW,
        child_pid=None,
        output_path=output,
        child_command=["child"],
    )
    assert recovered["state"] == StopState.QUIESCED_AFTER_CURRENT
