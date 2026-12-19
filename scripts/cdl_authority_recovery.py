"""Durable fail-closed Phase 4B CDL-authority recovery campaign."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

import aicrops.phase4b_promotion as promotion_module
from aicrops.phase4b_promotion import (
    PromotionInput,
    promote_crash_safe,
    validate_startup_universe,
)

SHA = os.environ.get("AICROPS_RECOVERY_CODE_SHA", "")
OLD_SHA = "f3fd7646a7b8164c42a400673f56f02d541ec157"
CODE = Path(os.environ.get("AICROPS_RECOVERY_CODE_ROOT", Path(__file__).resolve().parents[1]))
RUNTIME = Path(os.environ.get("AICROPS_PHASE4B_RUNTIME_ROOT", CODE))
STATE = Path(os.environ.get("AICROPS_RECOVERY_STATE_ROOT", RUNTIME / "runtime-state"))
SOURCE_ROOT = Path(os.environ.get("AICROPS_PHASE4B_SOURCE_ROOT", CODE / "data/raw/phase4b_local/sources"))
RESOLUTION = CODE / "artifacts/phase4b_scientific_resolution"
MANIFEST = RESOLUTION / "input_authority_quarantine.json"
MANIFEST_SHA256 = "eeabf8e22b5dacc9fe2acbbc85bd5e4d0ff309b63acd4a59156a9ac28cff6b1f"
ROOT = STATE / "cdl_authority_recovery"
STAGING = ROOT / "recompute"
STATUS = ROOT / "status.json"
LOGS = ROOT / "logs"
PYTHON = CODE / ".venv/Scripts/python.exe"
CORRECTED = CODE / "scripts/run_phase4b_corrected_week.py"
BOUNDARY_BUILDER = CODE / "scripts/build_phase4b_boundary_weight_reference.py"
AUTHORITY = RUNTIME / "data/raw/phase4b/weekly_state_window_metrics.json"
METADATA = RUNTIME / "data/raw/phase4b/cmr_us_scene_metadata.json"
GEOMETRY = RUNTIME / "data/raw/phase4b_fast/ee_iowa_feature_raw.json"
MIN_FREE = 50 * 1024**3
HARD_CACHE = 120 * 1024**3
FORBIDDEN = (
    "WinError 32",
    "FileNotFoundError",
    "PermissionError",
    "DiskBudgetError",
    "source-changed-before-reader-acquisition",
)
BOUNDED_KEY = "Iowa|2017_20170417"
SOAK_KEYS = (
    "Iowa|2017_20170501",
    "Iowa|2017_20170508",
    "Iowa|2017_20170515",
    "Iowa|2017_20170522",
)


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    part.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(part, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def publish(state: dict[str, Any], phase: str, **updates: Any) -> None:
    state.update(updates)
    state.update(
        phase=phase,
        updated_utc=now(),
        orchestrator_pid=os.getpid(),
        free_bytes=shutil.disk_usage(RUNTIME).free,
        cache_bytes=cache_bytes(),
    )
    atomic(STATUS, state)


def cache_bytes() -> int:
    root = RUNTIME / "data/raw/phase4b_fast/weekly_cache"
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def git_state() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True, check=True
    ).stdout.strip()
    tracked = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=CODE,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return {"head": head, "tracked_changes": tracked}


def validate_code_provenance(
    *,
    code: Path,
    pin: str,
    executing_script: Path,
    imported_module: Path,
) -> None:
    """Require committed repair sources and exact deployed checkout bytes.

    Git's checkout filters account for configured Windows line endings. Both the
    working source and executing copy must equal that pinned checkout content.
    This works with the future repair commit; no base SHA is special-cased.
    """
    if len(pin) != 40 or any(character not in "0123456789abcdef" for character in pin):
        raise RuntimeError("AICROPS_RECOVERY_CODE_SHA must pin the deployed 40-character Git SHA")
    head = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=code,
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    if head != pin:
        raise RuntimeError("Recovery code pin differs from HEAD")
    required = {
        "scripts/cdl_authority_recovery.py": executing_script,
        "src/aicrops/phase4b_promotion.py": imported_module,
    }
    for relative, executing in required.items():
        try:
            # Fails if the required file is absent from the pinned commit.
            committed = subprocess.run(
                ["git", "cat-file", "--filters", f"{pin}:{relative}"],
                cwd=code,
                capture_output=True,
                check=True,
            ).stdout
            subprocess.run(
                ["git", "ls-files", "--error-unmatch", "--", relative],
                cwd=code,
                capture_output=True,
                check=True,
            )
            blob = subprocess.run(
                ["git", "cat-file", "blob", f"{pin}:{relative}"],
                cwd=code,
                capture_output=True,
                check=True,
            ).stdout
            working = (code / relative).read_bytes()
            # A newly committed LF file may not have been checked out again on
            # an autocrlf Windows checkout. Accept exact blob OR checkout bytes;
            # the executing copy must still match the verified working bytes.
            if working not in (blob, committed) or executing.read_bytes() != working:
                raise RuntimeError(
                    f"Executing/working repair differs from committed source: {relative}"
                )
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"Required committed repair source unavailable: {relative}"
            ) from error


def assert_preflight() -> dict[str, Any]:
    validate_code_provenance(
        code=CODE,
        pin=SHA,
        executing_script=Path(__file__),
        imported_module=Path(str(promotion_module.__file__)),
    )
    if len(SHA) != 40 or any(character not in "0123456789abcdef" for character in SHA):
        raise RuntimeError("AICROPS_RECOVERY_CODE_SHA must pin the deployed 40-character Git SHA")
    git = git_state()
    if git != {"head": SHA, "tracked_changes": []}:
        raise RuntimeError(f"Exact committed code preflight failed: {git}")
    if shutil.disk_usage(RUNTIME).free < MIN_FREE:
        raise RuntimeError("Absolute 50 GiB free-space reserve is not met")
    current_cache = cache_bytes()
    if current_cache >= HARD_CACHE:
        raise RuntimeError(f"Phase 4B cache exceeds hard ceiling: {current_cache}")
    legacy = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        command = " ".join(process.info.get("cmdline") or [])
        if OLD_SHA in command or "AICrops-phase4b-fast/scripts/run_phase4b_" in command.replace(
            "\\", "/"
        ):
            legacy.append({"pid": process.info["pid"], "cmdline": command})
    if legacy:
        raise RuntimeError(f"Old production authority is not quiescent: {legacy}")
    hold = json.loads((STATE / "maintenance.json").read_text(encoding="utf-8"))
    if hold.get("state") != "MAINTENANCE_ACTIVE" or hold.get("no_new_legacy_work") is not True:
        raise RuntimeError("Scientific maintenance hold is not active")
    return {"git": git, "maintenance": hold, "legacy_processes": legacy}


def load_universe() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    raw = MANIFEST.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    if manifest_sha256 != MANIFEST_SHA256:
        raise RuntimeError(
            f"Committed quarantine manifest checksum mismatch: "
            f"expected={MANIFEST_SHA256} observed={manifest_sha256}"
        )
    manifest = json.loads(raw)
    affected = manifest.get("affected")
    if (
        manifest.get("affected_count") != 43
        or not isinstance(affected, list)
        or len(affected) != 43
    ):
        raise RuntimeError(
            "Committed quarantine manifest does not contain its declared 43-record universe"
        )
    if len({row["authority_key"] for row in affected}) != 43:
        raise RuntimeError("Quarantine authority keys are not unique")
    validate_startup_universe(
        original_records=affected,
        journal_path=ROOT / "promotion_journal.json",
        code_sha=SHA,
        quarantine_manifest_sha256=manifest_sha256,
        corrected_paths={
            row["authority_key"]: (
                RESOLUTION / "iowa_2017_20170710_corrected.json"
                if row["authority_key"] == "Iowa|2017_20170710"
                else output_for(row["authority_key"])
            )
            for row in affected
        },
    )
    errors = []
    for row in affected:
        if row.get("actual_support_year") != 2019 or not row.get("actual_cdl_sha256"):
            errors.append(f"authority:{row['authority_key']}")
    if errors:
        raise RuntimeError(f"Quarantine provenance validation failed: {errors}")
    passing = [row for row in affected if row.get("status") == "PASS"]
    failed = [row for row in affected if row.get("status") == "FAIL"]
    if len(passing) != 42 or [row["authority_key"] for row in failed] != ["Iowa|2017_20170710"]:
        raise RuntimeError(
            "Expected 42 historical PASS records plus the separately corrected Iowa failure"
        )
    discrepancy = {
        "manifest_declared_affected_count": 43,
        "historical_pass_recompute_count": 42,
        "separately_corrected_failed_count": 1,
        "separately_corrected_key": failed[0]["authority_key"],
        "resolution": (
            "Recompute exactly the 42 historical PASS outputs; promote the committed "
            "checksum-validated successor for the one original FAIL."
        ),
    }
    return manifest, passing, {"sha256": manifest_sha256, "discrepancy": discrepancy}


def parse_key(key: str) -> tuple[str, int, str]:
    state, window = key.split("|", 1)
    return state, int(window[:4]), window


def support_paths(year: int) -> tuple[Path, Path]:
    cdl = SOURCE_ROOT / f"cdl/state/19/CDL_{year - 1}_19.tif"
    boundary = RUNTIME / f"data/raw/phase4b_fast/iowa_epsg5070_boundary_weights_cdl_{year - 1}.json"
    return cdl, boundary


def validate_boundary(cdl: Path, boundary: Path) -> dict[str, Any]:
    payload = json.loads(boundary.read_text(encoding="utf-8"))
    cdl_hash = sha256(cdl)
    reasons = []
    if payload.get("support_raster_sha256") != cdl_hash:
        reasons.append("support_raster_sha256")
    if (
        payload.get("authority_v8_sha256")
        != "2419da550b66cef6c82b858479a6c5a77030da9896249c46c0fcb2528168da8b"
    ):
        reasons.append("authority_v8_sha256")
    if payload.get("target_crs") != "EPSG:5070" or payload.get("denominator") != 255:
        reasons.append("grid_or_denominator")
    if reasons:
        raise RuntimeError(f"Boundary validation failed {boundary}: {reasons}")
    return {
        "path": str(boundary),
        "sha256": sha256(boundary),
        "support_sha256": cdl_hash,
        "partial_pixel_count": payload.get("partial_pixel_count"),
    }


def ensure_boundary(year: int, state: dict[str, Any]) -> dict[str, Any]:
    cdl, target = support_paths(year)
    if not cdl.is_file():
        raise RuntimeError(f"Required prior-year CDL missing: {cdl}")
    if target.is_file():
        return validate_boundary(cdl, target)
    if year == 2017:
        source = RESOLUTION / "iowa_2016_boundary_weights.json"
        if sha256(source) != "14bda5f5fba8e7ec0917c4c2775f08cb01deffe17b6bdbb713081982a60748a8":
            raise RuntimeError("Committed Iowa 2016 boundary checksum mismatch")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return validate_boundary(cdl, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"boundary_{year - 1}.log"
    command = [
        str(PYTHON),
        str(BOUNDARY_BUILDER),
        "--geometry",
        str(GEOMETRY),
        "--output",
        str(target),
        "--state",
        "Iowa",
        "--support-raster",
        str(cdl),
        "--support-class",
        "1",
        "--target-crs",
        "EPSG:5070",
        "--region-mode",
        "state",
        "--transform",
        "30",
        "0",
        "-52080",
        "0",
        "-30",
        "2288310",
        "--shape",
        "11672",
        "17795",
        "--batch-size",
        "400",
        "--workers",
        "4",
    ]
    publish(
        state,
        "BUILDING_BOUNDARY_REFERENCE",
        boundary_year=year - 1,
        boundary_command=command,
        boundary_log=str(log_path),
    )
    with log_path.open("wb") as log:
        result = subprocess.run(
            command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, env=child_env(), check=False
        )
    if result.returncode:
        raise RuntimeError(
            f"Boundary builder failed year={year - 1} rc={result.returncode} log={log_path}"
        )
    return validate_boundary(cdl, target)


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["AICROPS_PHASE4B_RUNTIME_ROOT"] = str(RUNTIME)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def output_for(key: str) -> Path:
    state, year, window = parse_key(key)
    unit = f"{state.lower().replace(' ', '_')}_{year}"
    return STAGING / unit / "weeks" / f"{window}.json"


def validate_result(path: Path, expected_key: str, expected_support_year: int) -> dict[str, Any]:
    status_path = path.with_name(f"{path.stem}_status.json")
    if not path.is_file() or not status_path.is_file():
        raise RuntimeError(f"Result/status missing for {expected_key}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    status = json.loads(status_path.read_text(encoding="utf-8"))
    digest = sha256(path)
    reasons = []
    if payload.get("authority_key") != expected_key:
        reasons.append("authority_key")
    if payload.get("status") != "PASS":
        reasons.append(f"status={payload.get('status')}")
    if payload.get("mismatch_count") != 0:
        reasons.append(f"mismatch_count={payload.get('mismatch_count')}")
    row = payload.get("candidate_weekly_row") or {}
    if row.get("crop_support_year") != expected_support_year:
        reasons.append("crop_support_year")
    if status.get("result_sha256") != digest:
        reasons.append("result_sha256")
    if payload.get("cdl_sha256") != sha256(support_paths(expected_support_year + 1)[0]):
        reasons.append("cdl_sha256")
    if payload.get("boundary_reference_sha256") != sha256(
        support_paths(expected_support_year + 1)[1]
    ):
        reasons.append("boundary_reference_sha256")
    if reasons:
        raise RuntimeError(f"Corrected output validation failed {expected_key}: {reasons}")
    return {
        "authority_key": expected_key,
        "path": str(path),
        "sha256": digest,
        "status_path": str(status_path),
        "status_sha256": sha256(status_path),
        "runtime_seconds": payload.get("runtime_seconds"),
        "status": "PASS",
        "mismatch_count": 0,
        "crop_support_year": expected_support_year,
        "cdl_path": payload.get("cdl_path"),
        "cdl_sha256": payload.get("cdl_sha256"),
        "boundary_reference_path": payload.get("boundary_reference_path"),
        "boundary_reference_sha256": payload.get("boundary_reference_sha256"),
    }


def run_one(record: dict[str, Any]) -> dict[str, Any]:
    key = record["authority_key"]
    state_name, year, window = parse_key(key)
    output = output_for(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        return validate_result(output, key, year - 1)
    cdl, boundary = support_paths(year)
    links = RUNTIME / f"data/raw/phase4b_local/state/iowa_{year}_cmr_links.json"
    command = [
        str(PYTHON),
        str(CORRECTED),
        "--state",
        state_name,
        "--crop-year",
        str(year),
        "--window",
        window,
        "--authority",
        str(AUTHORITY),
        "--metadata",
        str(METADATA),
        "--links",
        str(links),
        "--cdl",
        str(cdl),
        "--boundary-reference",
        str(boundary),
        "--geometry",
        str(GEOMETRY),
        "--output",
        str(output),
        "--block-size",
        "256",
        "--download-workers",
        "6",
        "--processing-workers",
        "4",
    ]
    log_path = LOGS / f"{key.replace('|', '_')}.log"
    with log_path.open("wb") as log:
        result = subprocess.run(
            command, cwd=RUNTIME, env=child_env(), stdout=log, stderr=subprocess.STDOUT, check=False
        )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    forbidden = [token for token in FORBIDDEN if token in text]
    if result.returncode or forbidden:
        raise RuntimeError(
            f"Corrected worker failed key={key} rc={result.returncode} "
            f"forbidden={forbidden} log={log_path}"
        )
    validated = validate_result(output, key, year - 1)
    validated["log"] = str(log_path)
    validated["old_sha256"] = record["sha256"]
    validated["old_cdl_sha256"] = record["actual_cdl_sha256"]
    validated["changed"] = validated["sha256"] != record["sha256"]
    return validated


def run_batch(
    records: list[dict[str, Any]], concurrency: int, state: dict[str, Any], phase: str
) -> list[dict[str, Any]]:
    completed: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_map = {executor.submit(run_one, record): record for record in records}
        for future in concurrent.futures.as_completed(future_map):
            completed.append(future.result())
            publish(
                state,
                phase,
                completed_count=len(completed),
                total_count=len(records),
                completed_keys=sorted(row["authority_key"] for row in completed),
            )
    return sorted(completed, key=lambda row: row["authority_key"])


def promote(records: list[dict[str, Any]], state: dict[str, Any]) -> dict[str, Any]:
    all_records = list(records)
    corrected_iowa = RESOLUTION / "iowa_2017_20170710_corrected.json"
    corrected_status = RESOLUTION / "iowa_2017_20170710_corrected_status.json"
    committed = validate_result(corrected_iowa, "Iowa|2017_20170710", 2016)
    committed["status_path"] = str(corrected_status)
    committed["status_sha256"] = sha256(corrected_status)
    committed["prevalidated_committed_successor"] = True
    all_records.append(committed)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    originals = {row["authority_key"]: row for row in manifest["affected"]}
    inputs = []
    for corrected in sorted(all_records, key=lambda row: row["authority_key"]):
        key = corrected["authority_key"]
        old = originals[key]
        cdl, boundary = support_paths(corrected["crop_support_year"] + 1)
        source = Path(corrected["path"])
        source_status = Path(
            corrected.get("status_path") or source.with_name(f"{source.stem}_status.json")
        )
        old_path = Path(old["path"])
        inputs.append(
            PromotionInput(
                authority_key=key,
                original_result_path=old_path,
                original_result_sha256=old["sha256"],
                original_status_path=old_path.with_name(f"{old_path.stem}_status.json"),
                corrected_result_path=source,
                corrected_result_sha256=corrected["sha256"],
                corrected_status_path=source_status,
                corrected_status_sha256=corrected.get("status_sha256") or sha256(source_status),
                crop_support_year=corrected["crop_support_year"],
                corrected_cdl_path=cdl,
                corrected_cdl_sha256=corrected["cdl_sha256"],
                corrected_boundary_reference_path=boundary,
                corrected_boundary_reference_sha256=corrected["boundary_reference_sha256"],
                original_cdl_sha256=old["actual_cdl_sha256"],
            )
        )

    def progress(index: int, total: int) -> None:
        publish(state, "PROMOTING", promoted_count=index, promotion_total=total)

    return promote_crash_safe(
        inputs=inputs,
        root=ROOT,
        journal_path=ROOT / "promotion_journal.json",
        final_manifest_path=ROOT / "promotion_supersession_manifest.json",
        code_sha=SHA,
        quarantine_manifest_path=MANIFEST,
        quarantine_manifest_sha256=MANIFEST_SHA256,
        progress_hook=progress,
    )


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "schema_version": 1,
        "started_utc": now(),
        "code_sha": SHA,
        "old_code_sha": OLD_SHA,
    }
    publish(state, "STARTING")
    try:
        preflight = assert_preflight()
        manifest, records, manifest_info = load_universe()
        publish(
            state,
            "PREFLIGHT_PASS",
            preflight=preflight,
            quarantine_manifest=str(MANIFEST),
            quarantine_manifest_sha256=manifest_info["sha256"],
            quarantine=manifest_info["discrepancy"],
        )
        boundary_2016 = ensure_boundary(2017, state)
        by_key = {record["authority_key"]: record for record in records}
        bounded = run_batch([by_key[BOUNDED_KEY]], 1, state, "BOUNDED_REAL_RUNNING")
        publish(state, "BOUNDED_REAL_PASS", bounded=bounded, boundary_2016=boundary_2016)
        soak_started = time.monotonic()
        soak = run_batch([by_key[key] for key in SOAK_KEYS], 3, state, "FOUR_WINDOW_SOAK_RUNNING")
        soak_elapsed = time.monotonic() - soak_started
        publish(
            state,
            "FOUR_WINDOW_SOAK_PASS",
            soak=soak,
            soak_elapsed_seconds=soak_elapsed,
            soak_valid_windows_per_hour=4 * 3600 / soak_elapsed,
        )
        boundary_2017 = ensure_boundary(2018, state)
        boundary_2020 = ensure_boundary(2021, state)
        publish(
            state, "ALL_BOUNDARIES_PASS", boundaries=[boundary_2016, boundary_2017, boundary_2020]
        )
        remaining = [
            record for record in records if record["authority_key"] not in {BOUNDED_KEY, *SOAK_KEYS}
        ]
        remainder_results = run_batch(remaining, 3, state, "QUARANTINE_RECOMPUTE_RUNNING")
        results = sorted(bounded + soak + remainder_results, key=lambda row: row["authority_key"])
        changed = sum(bool(row.get("changed")) for row in results)
        summary = {
            "total": len(results),
            "pass": len(results),
            "fail": 0,
            "changed": changed,
            "unchanged": len(results) - changed,
        }
        inventory = {
            "schema_version": 1,
            "status": "PASS",
            "code_sha": SHA,
            "summary": summary,
            "records": results,
            "created_utc": now(),
        }
        inventory_path = ROOT / "recomputed_inventory.json"
        atomic(inventory_path, inventory)
        publish(
            state,
            "RECOMPUTATION_PASS",
            recomputation=summary,
            recomputed_inventory=str(inventory_path),
            recomputed_inventory_sha256=sha256(inventory_path),
        )
        promotion = promote(results, state)
        publish(
            state,
            "PROMOTION_PASS_MAINTENANCE_RETAINED",
            promotion=promotion,
            blocker=(
                "Production service rebinding, authoritative recount, sustained launch, and valid "
                "3/5/6 concurrency benchmark remain pending orchestration after immutable "
                "promotion."
            ),
        )
        return 0
    except BaseException as error:
        publish(
            state,
            "FAILED",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
