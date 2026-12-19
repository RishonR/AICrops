"""Run the resumable Phase 4B production extraction in four-week chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.remediate_phase4b_performance import (  # noqa: E402
    _compact_scene_features,
    _compact_window_feature,
)
from scripts.run_phase4b_satellite_features import (  # noqa: E402
    OUT,
    ROOT,
    US_STATES,
    assign_scenes_to_windows,
    build_outputs,
    build_unique_windows,
    collect_cmr_metadata,
    initialize_ee,
    load_timing_windows,
    phase4a_precheck,
    state_geometries,
    write_json,
)
from scripts.run_phase4b_state_year_extraction import (  # noqa: E402
    ASSET_PARENT,
    CACHE_PATH,
    LEGACY_TASK_RE,
    REMEDIATION,
    TRANSIENT_MARKERS,
    _available_state_year_scenes,
    _consume_state_year_export,
    _ingest_legacy_assets,
    _list_assets,
    _load_cache,
    _run_command,
    _validate_cached_window,
)

PRODUCTION_VERSION = "v12fourweek"
CHUNK_SIZE = 4
TOTAL_UNITS = 630
PROGRESS_PATH = OUT / "four_week_extraction_progress.json"
V11_TASK_RE = re.compile(r"^phase4b_[a-z]{2}_\d{4}_v11stateyear$")
V11_ASSET_RE = re.compile(
    rf"^{re.escape(ASSET_PARENT)}/(?P<abbr>[a-z]{{2}})_(?P<year>\d{{4}})_v11stateyear$"
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _chunks(window_keys: list[str]) -> list[list[str]]:
    return [
        window_keys[index : index + CHUNK_SIZE]
        for index in range(0, len(window_keys), CHUNK_SIZE)
    ]


def _asset_id(abbreviation: str, crop_year: int, chunk_index: int) -> str:
    return (
        f"{ASSET_PARENT}/{abbreviation.lower()}_{crop_year}_"
        f"c{chunk_index:02d}_{PRODUCTION_VERSION}"
    )


def _description(abbreviation: str, crop_year: int, chunk_index: int) -> str:
    return (
        f"phase4b_{abbreviation.lower()}_{crop_year}_"
        f"c{chunk_index:02d}_{PRODUCTION_VERSION}"
    )


def _chunk_complete(
    state: str,
    window_keys: list[str],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
) -> bool:
    keys = [f"{state}|{window_key}" for window_key in window_keys]
    if not all(key in rows for key in keys):
        return False
    for key in keys:
        _validate_cached_window(key, rows, scenes)
    return True


def _build_chunk_collection(
    ee: Any,
    state: str,
    crop_year: int,
    geometry: dict[str, Any],
    window_keys: list[str],
    available: dict[str, list[dict[str, Any]]],
    assignments: dict[str, list[dict[str, Any]]],
) -> Any:
    state_geometry = ee.Geometry(geometry)
    output = ee.FeatureCollection([])
    for window_key in window_keys:
        key = f"{state}|{window_key}"
        scenes = available[window_key]
        weekly = _compact_window_feature(
            ee,
            state,
            crop_year,
            window_key,
            scenes,
            state_geometry,
            len(assignments[key]),
        )
        output = output.merge(ee.FeatureCollection([weekly]))
        output = output.merge(
            _compact_scene_features(
                ee, state, crop_year, window_key, scenes, state_geometry
            )
        )
    return output


def _ingest_v11_assets(
    ee: Any,
    assets: list[dict[str, Any]],
    windows: Any,
    cache_payload: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
) -> list[str]:
    state_by_abbreviation = {abbr.lower(): state for state, abbr, _ in US_STATES}
    ids = sorted(
        str(asset["id"])
        for asset in assets
        if V11_ASSET_RE.fullmatch(str(asset.get("id", "")))
    )
    for asset_id in ids:
        match = V11_ASSET_RE.fullmatch(asset_id)
        assert match is not None
        state = state_by_abbreviation[match.group("abbr")]
        crop_year = int(match.group("year"))
        year_windows = [
            str(value)
            for value in windows.loc[windows.crop_year.eq(crop_year), "window_key"]
        ]
        exported = ee.FeatureCollection(asset_id).getInfo()["features"]
        _consume_state_year_export(exported, state, year_windows, rows, scenes)
        write_json(CACHE_PATH, cache_payload)
    return ids


def _progress(
    units: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
    *,
    legacy_asset_ids: list[str],
    v11_asset_ids: list[str],
    submitted_tasks: int,
    status: str,
    error: str = "",
) -> dict[str, Any]:
    states = Counter(str(unit["status"]) for unit in units.values())
    completed = states["COMPLETED"] + states["REUSED_AUTHORITATIVE"] + states["REUSED_V12"]
    payload = {
        "schema_version": 1,
        "phase": "4B",
        "status": status,
        "production_version": PRODUCTION_VERSION,
        "batch_size_weeks": CHUNK_SIZE,
        "asset_parent": ASSET_PARENT,
        "total_four_week_units": TOTAL_UNITS,
        "reused_authoritative_units": states["REUSED_AUTHORITATIVE"],
        "reused_existing_v12_units": states["REUSED_V12"],
        "submitted_tasks": submitted_tasks,
        "pending_ready_units": states["READY"],
        "running_units": states["RUNNING"],
        "completed_units": completed,
        "failed_units": states["FAILED"],
        "current_valid_weekly_row_count": len(rows),
        "current_source_scene_ledger_row_count": len(scenes),
        "legacy_v8_asset_count": len(legacy_asset_ids),
        "preserved_v11_asset_count": len(v11_asset_ids),
        "legacy_v8_asset_identity_sha256": hashlib.sha256(
            "\n".join(legacy_asset_ids).encode()
        ).hexdigest(),
        "preserved_v11_asset_identity_sha256": hashlib.sha256(
            "\n".join(v11_asset_ids).encode()
        ).hexdigest(),
        "last_update_timestamp": _utc_now(),
        "error": error,
        "units": units,
    }
    write_json(PROGRESS_PATH, payload)
    return payload


def _assert_transition_authority(ee: Any) -> None:
    benchmark = json.loads(
        (REMEDIATION / "scientific_equivalence_summary.json").read_text(
            encoding="utf-8"
        )
    )
    reassessment = json.loads(
        (OUT / "production_batching_reassessment.json").read_text(encoding="utf-8")
    )
    if benchmark.get("status") != "PASS":
        raise RuntimeError("Scientific equivalence artifact is not PASS")
    if reassessment.get("decision") != "USE_4_WEEK_BATCHING_FOR_PRODUCTION_WALL_CLOCK":
        raise RuntimeError("Four-week production reassessment is not authoritative")
    active_v11 = [
        task
        for task in ee.data.getTaskList()
        if V11_TASK_RE.fullmatch(str(task.get("description", "")))
        and str(task.get("state")) in {"READY", "RUNNING"}
    ]
    if active_v11:
        raise RuntimeError(f"Active v11stateyear tasks remain: {active_v11}")
    active_legacy = [
        task
        for task in ee.data.getTaskList()
        if LEGACY_TASK_RE.fullmatch(str(task.get("description", "")))
        and str(task.get("state")) in {"READY", "RUNNING"}
    ]
    if active_legacy:
        raise RuntimeError(f"Active legacy v8 tasks remain: {active_legacy}")


def _finalize(
    metadata: list[dict[str, Any]],
    timing: Any,
    cache_payload: dict[str, Any],
    prior_replay: dict[str, dict[str, Any]],
    phase4a_validation: str,
    units: dict[str, dict[str, Any]],
    legacy_asset_ids: list[str],
    v11_asset_ids: list[str],
    submitted_tasks: int,
) -> None:
    rows = cast(dict[str, dict[str, Any]], cache_payload["rows"])
    scenes = cast(dict[str, dict[str, Any]], cache_payload["scene_rows"])
    build_outputs(
        metadata,
        [rows[key] for key in sorted(rows)],
        [scenes[key] for key in sorted(scenes)],
        timing,
        prior_replay,
        phase4a_validation,
    )
    python = str(ROOT / ".venv/Scripts/python.exe")
    checks = [
        _run_command(
            [python, "scripts/validate_phase4b_satellite_features.py"],
            "phase4b_validator",
        ),
        _run_command([python, "-m", "pytest", "-q", "tests/phase4b"], "targeted_tests"),
        _run_command([python, "-m", "pytest", "-q"], "full_test_suite"),
        _run_command(
            [str(ROOT / ".venv/Scripts/ruff.exe"), "check", "src/aicrops", "tests", "scripts"],
            "ruff",
        ),
        _run_command(
            [
                python,
                "-m",
                "compileall",
                "-q",
                "src/aicrops",
                "scripts",
                "tests/phase4b",
            ],
            "compile",
        ),
        _run_command(["git", "diff", "--check"], "git_diff_check"),
    ]
    write_json(OUT / "phase4b_final_verification.json", checks)
    failures = [check for check in checks if check["returncode"] != 0]
    if failures:
        for path in (OUT / "phase4b_manifest.json", OUT / "phase4b_manifest.sha256"):
            path.unlink(missing_ok=True)
        _progress(
            units,
            rows,
            scenes,
            legacy_asset_ids=legacy_asset_ids,
            v11_asset_ids=v11_asset_ids,
            submitted_tasks=submitted_tasks,
            status="FINAL_VALIDATION_FAILED",
            error=json.dumps(failures, sort_keys=True),
        )
        raise RuntimeError(f"Final Phase 4B verification failed: {failures}")
    _progress(
        units,
        rows,
        scenes,
        legacy_asset_ids=legacy_asset_ids,
        v11_asset_ids=v11_asset_ids,
        submitted_tasks=submitted_tasks,
        status="PHASE4B_SEALED",
    )
    print("PHASE4B_VALIDATION=PASS", flush=True)
    print("PHASE4B_SEALED=YES", flush=True)


def run(*, poll_seconds: int, max_transient_retries: int) -> None:
    if poll_seconds < 60:
        raise ValueError("poll_seconds must be at least 60")
    prior_replay, phase4a_validation = phase4a_precheck()
    ee = initialize_ee()
    _assert_transition_authority(ee)
    timing = load_timing_windows()
    windows = build_unique_windows(timing)
    geometries = state_geometries(ee)
    metadata = collect_cmr_metadata(geometries, windows, workers=4)
    assignments = assign_scenes_to_windows(metadata, windows)
    cache_payload, rows, scenes = _load_cache()
    assets = _list_assets(ee)
    legacy_asset_ids = _ingest_legacy_assets(ee, assets, cache_payload, rows, scenes)
    v11_asset_ids = _ingest_v11_assets(
        ee, assets, windows, cache_payload, rows, scenes
    )
    assets = _list_assets(ee)
    asset_ids = {str(asset["id"]) for asset in assets}
    active_tasks = {
        str(task.get("description")): task
        for task in ee.data.getTaskList()
        if str(task.get("state")) in {"READY", "RUNNING"}
    }
    units: dict[str, dict[str, Any]] = {}
    tasks: dict[str, Any] = {}
    submitted_tasks = 0

    for state, abbreviation, _ in US_STATES:
        for crop_year in range(2017, 2026):
            year_windows = [
                str(value)
                for value in windows.loc[windows.crop_year.eq(crop_year), "window_key"]
            ]
            year_chunks = _chunks(year_windows)
            if len(year_chunks) != 7:
                raise RuntimeError(f"Expected seven chunks for {state}/{crop_year}")
            incomplete_chunks = [
                chunk
                for chunk in year_chunks
                if not _chunk_complete(state, chunk, rows, scenes)
            ]
            available = (
                _available_state_year_scenes(
                    ee, assignments, state, year_windows
                )
                if incomplete_chunks
                else {}
            )
            for chunk_index, chunk in enumerate(year_chunks, start=1):
                unit_key = f"{state}|{crop_year}|c{chunk_index:02d}"
                asset_id = _asset_id(abbreviation, crop_year, chunk_index)
                description = _description(abbreviation, crop_year, chunk_index)
                units[unit_key] = {
                    "state": state,
                    "crop_year": crop_year,
                    "chunk_index": chunk_index,
                    "window_keys": chunk,
                    "asset_id": asset_id,
                    "description": description,
                    "status": "PLANNED",
                    "retry_count": 0,
                    "task_id": "",
                    "error": "",
                }
                if asset_id in asset_ids:
                    exported = ee.FeatureCollection(asset_id).getInfo()["features"]
                    _consume_state_year_export(exported, state, chunk, rows, scenes)
                    units[unit_key]["status"] = "REUSED_V12"
                    write_json(CACHE_PATH, cache_payload)
                    continue
                if _chunk_complete(state, chunk, rows, scenes):
                    units[unit_key]["status"] = "REUSED_AUTHORITATIVE"
                    continue
                prior = active_tasks.get(description)
                if prior is not None:
                    task = ee.batch.Task(str(prior["id"]))
                    tasks[unit_key] = task
                    units[unit_key]["status"] = str(prior["state"])
                    units[unit_key]["task_id"] = str(prior["id"])
                    continue
                collection = _build_chunk_collection(
                    ee,
                    state,
                    crop_year,
                    geometries[state]["geometry"],
                    chunk,
                    available,
                    assignments,
                )
                task = ee.batch.Export.table.toAsset(
                    collection=collection,
                    description=description,
                    assetId=asset_id,
                )
                task.start()
                tasks[unit_key] = task
                submitted_tasks += 1
                units[unit_key]["status"] = "READY"
                units[unit_key]["task_id"] = str(task.id)
                _progress(
                    units,
                    rows,
                    scenes,
                    legacy_asset_ids=legacy_asset_ids,
                    v11_asset_ids=v11_asset_ids,
                    submitted_tasks=submitted_tasks,
                    status="SUBMITTING",
                )

    _progress(
        units,
        rows,
        scenes,
        legacy_asset_ids=legacy_asset_ids,
        v11_asset_ids=v11_asset_ids,
        submitted_tasks=submitted_tasks,
        status="RUNNING",
    )
    while tasks:
        for unit_key, task in list(tasks.items()):
            task_status = task.status()
            state_name = str(task_status.get("state", "UNKNOWN"))
            units[unit_key]["status"] = state_name
            units[unit_key]["task_id"] = str(task_status.get("id", task.id))
            if state_name == "COMPLETED":
                unit = units[unit_key]
                exported = ee.FeatureCollection(str(unit["asset_id"])).getInfo()["features"]
                _consume_state_year_export(
                    exported,
                    str(unit["state"]),
                    cast(list[str], unit["window_keys"]),
                    rows,
                    scenes,
                )
                write_json(CACHE_PATH, cache_payload)
                tasks.pop(unit_key)
            elif state_name in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
                message = str(task_status.get("error_message", state_name))
                unit = units[unit_key]
                retry_count = int(unit["retry_count"])
                transient = any(marker in message.lower() for marker in TRANSIENT_MARKERS)
                if transient and retry_count < max_transient_retries:
                    state = str(unit["state"])
                    crop_year = int(unit["crop_year"])
                    chunk = cast(list[str], unit["window_keys"])
                    available = _available_state_year_scenes(
                        ee, assignments, state, chunk
                    )
                    collection = _build_chunk_collection(
                        ee,
                        state,
                        crop_year,
                        geometries[state]["geometry"],
                        chunk,
                        available,
                        assignments,
                    )
                    retry_task = ee.batch.Export.table.toAsset(
                        collection=collection,
                        description=str(unit["description"]),
                        assetId=str(unit["asset_id"]),
                    )
                    retry_task.start()
                    tasks[unit_key] = retry_task
                    submitted_tasks += 1
                    unit["retry_count"] = retry_count + 1
                    unit["status"] = "READY"
                    unit["task_id"] = str(retry_task.id)
                    unit["error"] = message
                else:
                    unit["status"] = "FAILED"
                    unit["error"] = message
                    _progress(
                        units,
                        rows,
                        scenes,
                        legacy_asset_ids=legacy_asset_ids,
                        v11_asset_ids=v11_asset_ids,
                        submitted_tasks=submitted_tasks,
                        status="DETERMINISTIC_FAILURE",
                        error=f"{unit_key}: {message}",
                    )
                    raise RuntimeError(f"Four-week task failed: {unit_key}: {message}")
        _progress(
            units,
            rows,
            scenes,
            legacy_asset_ids=legacy_asset_ids,
            v11_asset_ids=v11_asset_ids,
            submitted_tasks=submitted_tasks,
            status="RUNNING" if tasks else "FINALIZING",
        )
        if tasks:
            time.sleep(poll_seconds)

    expected_keys = {
        f"{state}|{window_key}"
        for state, _, _ in US_STATES
        for window_key in windows["window_key"].astype(str)
    }
    if set(rows) != expected_keys:
        raise RuntimeError(
            f"Final weekly universe mismatch: missing={len(expected_keys - set(rows))} "
            f"extra={len(set(rows) - expected_keys)}"
        )
    for key in sorted(expected_keys):
        _validate_cached_window(key, rows, scenes)
    _finalize(
        metadata,
        timing,
        cache_payload,
        prior_replay,
        phase4a_validation,
        units,
        legacy_asset_ids,
        v11_asset_ids,
        submitted_tasks,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--max-transient-retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(
        poll_seconds=args.poll_seconds,
        max_transient_retries=args.max_transient_retries,
    )


if __name__ == "__main__":
    main()
