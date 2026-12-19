"""Run or resume one generalized local Phase 4B state-year unit."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aicrops.phase4b_input_authority import (
    is_superseded_iowa_result,
    resolve_boundary,
    resolve_cdl,
    verify_support_reference,
)
from aicrops.phase4b_local import atomic_json
from aicrops.phase4b_production import ProductionUnit, acquire_unit_lock, sha256_file
from aicrops.phase4b_state import state_year_context
from aicrops.phase4b_stop_after_current import StopAfterCurrentController

CODE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path(os.environ.get("AICROPS_PHASE4B_RUNTIME_ROOT", CODE_ROOT)).resolve()
TIMING = RUNTIME_ROOT / "artifacts/phase4a/satellite_timing_windows.csv"
RUN_ROOT = RUNTIME_ROOT / "artifacts/phase4b_local_backend/production"


class CorrectedWindowFailure(RuntimeError):
    """Preserve the corrected-week child process's actionable root cause."""

    def __init__(self, details: dict[str, Any]) -> None:
        self.details = details
        root_cause = details.get("child_error") or ", ".join(
            details["week_validation_reasons"]
        )
        super().__init__(
            f"Corrected window failed: {details['authority_key']}; "
            f"child_returncode={details['child_returncode']}; root_cause={root_cause}; "
            f"log={details['child_log_path']}"
        )


def _windows(year: int) -> list[str]:
    with TIMING.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    starts = {
        row[column]
        for row in rows
        if int(row["crop_year"]) == year
        for column in (
            "primary_window_start_inclusive",
            "two_week_window_start_inclusive",
        )
    }
    return [f"{year}_{start.replace('-', '')}" for start in sorted(starts)]


def _week_validation_reasons(path: Path, authority_key: str) -> list[str]:
    if not path.is_file():
        return ["result_missing"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"result_unreadable:{type(error).__name__}:{error}"]
    reasons = []
    if payload.get("status") != "PASS":
        reasons.append(f"status_not_pass:{payload.get('status')!r}")
    if payload.get("mismatch_count") != 0:
        reasons.append(f"mismatch_count_not_zero:{payload.get('mismatch_count')!r}")
    if payload.get("authority_key") != authority_key:
        reasons.append(f"authority_key_mismatch:{payload.get('authority_key')!r}")
    if not isinstance(payload.get("candidate_weekly_row"), dict):
        reasons.append("candidate_weekly_row_missing")
    if is_superseded_iowa_result(payload):
        reasons.append("superseded_wrong_year_iowa_cdl")
    return reasons


def _valid_week(path: Path, authority_key: str) -> bool:
    return not _week_validation_reasons(path, authority_key)


_EXCEPTION_LINE = re.compile(r"^(?P<type>[\w.]+(?:Error|Exception)):\s*(?P<message>.*)$")


def _execute_corrected_window(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    output: Path,
    authority_key: str,
    control: StopAfterCurrentController | None = None,
    window: str | None = None,
) -> None:
    """Run one child and fail with its return code, validation, status, and root cause."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        child = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        if control is not None:
            if window is None:
                raise ValueError("window is required with a stop-after-current controller")
            control.child_started(
                window=window,
                child_pid=child.pid,
                output_path=output,
                child_command=command,
            )
        returncode = child.wait()
    validation_reasons = _week_validation_reasons(output, authority_key)
    valid = returncode == 0 and not validation_reasons
    if control is not None:
        control.child_finished(
            valid=valid,
            output_path=output,
            output_sha256=sha256_file(output) if valid else None,
            reasons=validation_reasons,
            returncode=returncode,
        )
    if valid:
        return

    child_status_path = output.with_name(f"{output.stem}_status.json")
    child_status: dict[str, Any] | None = None
    if child_status_path.is_file():
        try:
            candidate_status = json.loads(child_status_path.read_text(encoding="utf-8"))
            if isinstance(candidate_status, dict):
                child_status = candidate_status
        except (OSError, json.JSONDecodeError):
            child_status = None
    child_error_type = child_status.get("error_type") if child_status else None
    child_error = child_status.get("error") if child_status else None
    if child_error_type is None or child_error is None:
        for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            match = _EXCEPTION_LINE.match(line.strip())
            if match is not None:
                child_error_type = match.group("type").rsplit(".", 1)[-1]
                child_error = match.group("message")
                break
    raise CorrectedWindowFailure(
        {
            "authority_key": authority_key,
            "child_command": command,
            "child_returncode": returncode,
            "child_log_path": str(log_path.resolve()),
            "child_status_path": str(child_status_path.resolve()),
            "child_status": child_status,
            "child_error_type": child_error_type,
            "child_error": child_error,
            "week_validation_reasons": validation_reasons,
        }
    )


def _write_status(path: Path, status: str, **fields: Any) -> None:
    previous = json.loads(path.read_text()) if path.is_file() else {}
    atomic_json(
        path,
        previous
        | {"status": status, "updated_utc": datetime.now(UTC).isoformat()}
        | fields,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--processing-workers", type=int, default=6)
    parser.add_argument("--processing-inflight-blocks", type=int, default=6)
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument(
        "--source-read-mode", choices=("protected", "leased"), default="leased"
    )
    parser.add_argument(
        "--stop-control",
        type=Path,
        help="Durable STOP_AFTER_CURRENT control artifact for this state-year owner",
    )
    parser.add_argument("--recovery-lineage", default="phase4b-production")
    args = parser.parse_args()
    unit = ProductionUnit(args.state, args.year)
    context = state_year_context(args.state, args.year)
    boundary_reference = resolve_boundary(context)
    cdl_path = resolve_cdl(context)
    cdl_sha256 = verify_support_reference(cdl_path, boundary_reference)

    run_dir = RUN_ROOT / unit.key
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / "unit.lock"
    acquire_unit_lock(lock)
    status_path = run_dir / "status.json"
    control = (
        StopAfterCurrentController(
            args.stop_control,
            recovery_lineage=args.recovery_lineage,
            state_year=unit.key,
        )
        if args.stop_control is not None
        else None
    )
    links_path = RUNTIME_ROOT / f"data/raw/phase4b_local/state/{unit.key}_cmr_links.json"
    try:
        _write_status(status_path, "PREPARING_LINKS", unit_key=unit.key, pid=os.getpid())
        link_command = [
            sys.executable,
            str(CODE_ROOT / "scripts/build_phase4b_cmr_links.py"),
            "--state",
            args.state,
            "--year",
            str(args.year),
            "--output",
            str(links_path),
        ]
        with (run_dir / "cmr_links.log").open("a", encoding="utf-8") as log:
            completed = subprocess.run(
                link_command,
                cwd=RUNTIME_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            raise RuntimeError(f"CMR link discovery failed with exit {completed.returncode}")

        outputs: list[dict[str, Any]] = []
        windows = _windows(args.year)
        for index, window in enumerate(windows, 1):
            if control is not None and not control.before_successor_launch():
                _write_status(
                    status_path,
                    "QUIESCED_AFTER_CURRENT",
                    unit_key=unit.key,
                    completed_windows=len(outputs),
                    expected_windows=len(windows),
                    stop_control_path=str(args.stop_control.resolve()),
                )
                return 0
            output = run_dir / "weeks" / f"{window}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            authority_key = f"{args.state}|{window}"
            if not _valid_week(output, authority_key):
                if output.is_file():
                    # Keep immutable evidence before replacing a rejected result.
                    prior_hash = sha256_file(output)
                    prior = run_dir / "superseded" / f"{output.stem}.{prior_hash}.json"
                    prior.parent.mkdir(parents=True, exist_ok=True)
                    if not prior.exists():
                        shutil.copyfile(output, prior)
                    if sha256_file(prior) != prior_hash:
                        raise RuntimeError(f"Historical evidence checksum mismatch: {prior}")
                _write_status(
                    status_path,
                    "RUNNING",
                    unit_key=unit.key,
                    current_window=window,
                    completed_windows=index - 1,
                    expected_windows=len(windows),
                    error_type=None,
                    error=None,
                    failure_details=None,
                )
                command = [
                    sys.executable,
                    str(CODE_ROOT / "scripts/run_phase4b_corrected_week.py"),
                    "--state",
                    args.state,
                    "--crop-year",
                    str(args.year),
                    "--window",
                    window,
                    "--links",
                    str(links_path),
                    "--output",
                    str(output),
                    "--block-size",
                    str(args.block_size),
                    "--download-workers",
                    str(args.download_workers),
                    "--processing-workers",
                    str(args.processing_workers),
                    "--processing-inflight-blocks",
                    str(args.processing_inflight_blocks),
                    "--source-read-mode",
                    args.source_read_mode,
                ]
                _execute_corrected_window(
                    command,
                    cwd=RUNTIME_ROOT,
                    log_path=run_dir / "state_year.log",
                    output=output,
                    authority_key=authority_key,
                    control=control,
                    window=window,
                )
            outputs.append(
                {
                    "path": str(output.resolve()),
                    "sha256": sha256_file(output),
                    "bytes": output.stat().st_size,
                }
            )
        summary = {
            "schema_version": 2,
            "status": "PASS",
            "unit_key": unit.key,
            "state": args.state,
            "crop_year": args.year,
            "cdl_year": context.cdl_year,
            "cdl_path": str(cdl_path.resolve()),
            "cdl_sha256": cdl_sha256,
            "boundary_reference": str(boundary_reference.resolve()),
            "boundary_reference_sha256": sha256_file(boundary_reference),
            "expected_windows": len(windows),
            "completed_windows": len(outputs),
            "outputs": outputs,
        }
        atomic_json(run_dir / "summary.json", summary)
        atomic_json(run_dir / "checkpoint.json", summary)
        _write_status(
            status_path,
            "PASS",
            unit_key=unit.key,
            completed_windows=len(outputs),
            error_type=None,
            error=None,
            failure_details=None,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as error:
        _write_status(
            status_path,
            "FAILED",
            unit_key=unit.key,
            error_type=type(error).__name__,
            error=str(error),
            failure_details=(
                error.details if isinstance(error, CorrectedWindowFailure) else None
            ),
        )
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
