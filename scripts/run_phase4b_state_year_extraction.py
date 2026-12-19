"""Run the resumable production Phase 4B state-year Earth Engine extraction.

This runner is target-blind and U.S.-only. It submits one deterministic Earth Engine
asset per state and crop year, preserves valid v8 rows, and finalizes Phase 4B only
after every required state-year unit has been ingested and verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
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
    COLLECTIONS,
    OUT,
    RAW,
    ROOT,
    US_STATES,
    _consume_window_export,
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

PRODUCTION_VERSION = "v11stateyear"
ASSET_PARENT = "projects/aicrops/assets/phase4b"
PROGRESS_PATH = OUT / "state_year_extraction_progress.json"
CACHE_PATH = RAW / "weekly_state_window_metrics.json"
REMEDIATION = ROOT / "artifacts/phase4b_performance_remediation"
LEGACY_TASK_RE = re.compile(r"^phase4b_[a-z]{2}_\d{4}_\d{8}_v8$")
LEGACY_ASSET_RE = re.compile(
    rf"^{re.escape(ASSET_PARENT)}/(?P<abbr>[a-z]{{2}})_(?P<window>\d{{4}}_\d{{8}})_v8$"
)
TRANSIENT_MARKERS = (
    "quota",
    "internal",
    "backend",
    "temporar",
    "deadline",
    "timed out",
    "timeout",
    "unavailable",
    "rate",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _production_asset_id(abbreviation: str, crop_year: int) -> str:
    return f"{ASSET_PARENT}/{abbreviation.lower()}_{crop_year}_{PRODUCTION_VERSION}"


def _production_description(abbreviation: str, crop_year: int) -> str:
    return f"phase4b_{abbreviation.lower()}_{crop_year}_{PRODUCTION_VERSION}"


def _list_assets(ee: Any) -> list[dict[str, Any]]:
    response = ee.data.listAssets({"parent": ASSET_PARENT, "pageSize": 1000})
    if response.get("nextPageToken"):
        raise RuntimeError("Phase 4B asset inventory unexpectedly requires pagination")
    return list(response.get("assets", []))


def _load_cache() -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    if payload.get("extraction_schema_version") != 8:
        raise RuntimeError("Unsupported Phase 4B cache schema")
    rows = cast(dict[str, dict[str, Any]], payload.setdefault("rows", {}))
    scenes = cast(dict[str, dict[str, Any]], payload.setdefault("scene_rows", {}))
    return payload, rows, scenes


def _validate_cached_window(
    key: str,
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
) -> None:
    row = rows.get(key)
    if row is None:
        raise RuntimeError(f"Missing cached weekly row: {key}")
    if bool(row.get("processing_failed")) or "missingness_category" not in row:
        raise RuntimeError(f"Invalid cached weekly row: {key}")
    observed = sum(scene_key.startswith(f"{key}|") for scene_key in scenes)
    expected = int(row.get("source_observation_count", 0))
    if observed != expected:
        raise RuntimeError(f"Cached scene count mismatch for {key}: {observed} != {expected}")


def _ingest_legacy_assets(
    ee: Any,
    assets: list[dict[str, Any]],
    cache_payload: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
) -> list[str]:
    state_by_abbreviation = {abbr.lower(): state for state, abbr, _ in US_STATES}
    legacy_ids = sorted(
        str(asset["id"])
        for asset in assets
        if LEGACY_ASSET_RE.fullmatch(str(asset.get("id", "")))
    )
    if len(legacy_ids) != 78:
        raise RuntimeError(f"Expected 78 succeeded v8 assets; found {len(legacy_ids)}")
    for asset_id in legacy_ids:
        match = LEGACY_ASSET_RE.fullmatch(asset_id)
        if match is None:
            raise AssertionError(asset_id)
        state = state_by_abbreviation[match.group("abbr")]
        key = f"{state}|{match.group('window')}"
        if key in rows:
            _validate_cached_window(key, rows, scenes)
            continue
        exported = ee.FeatureCollection(asset_id).getInfo()["features"]
        _consume_window_export(exported, rows, scenes, key)
        write_json(CACHE_PATH, cache_payload)
    for asset_id in legacy_ids:
        match = LEGACY_ASSET_RE.fullmatch(asset_id)
        assert match is not None
        _validate_cached_window(
            f"{state_by_abbreviation[match.group('abbr')]}|{match.group('window')}",
            rows,
            scenes,
        )
    return legacy_ids


def _consume_state_year_export(
    features: list[dict[str, Any]],
    state: str,
    window_keys: list[str],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
) -> None:
    by_window: dict[str, list[dict[str, Any]]] = {key: [] for key in window_keys}
    for feature in features:
        properties = feature.get("properties", {})
        window_key = str(properties.get("window_key", ""))
        if window_key not in by_window:
            raise RuntimeError(f"Unexpected production window key: {state}|{window_key}")
        by_window[window_key].append(feature)
    for window_key in window_keys:
        _consume_window_export(
            by_window[window_key], rows, scenes, f"{state}|{window_key}"
        )


def _available_state_year_scenes(
    ee: Any,
    assignments: dict[str, list[dict[str, Any]]],
    state: str,
    window_keys: list[str],
) -> dict[str, list[dict[str, Any]]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for window_key in window_keys:
        for scene in assignments[f"{state}|{window_key}"]:
            unique[(str(scene["sensor_stream"]), str(scene["ee_system_index"]))] = scene
    present_by_stream: dict[str, set[str]] = {}
    for stream, collection_id in COLLECTIONS.items():
        indexes = sorted(index for candidate_stream, index in unique if candidate_stream == stream)
        if not indexes:
            present_by_stream[stream] = set()
            continue
        present_by_stream[stream] = set(
            ee.ImageCollection(collection_id)
            .filter(ee.Filter.inList("system:index", indexes))
            .aggregate_array("system:index")
            .getInfo()
        )
    output: dict[str, list[dict[str, Any]]] = {}
    for window_key in window_keys:
        candidates = assignments[f"{state}|{window_key}"]
        available = [
            scene
            for scene in candidates
            if str(scene["ee_system_index"])
            in present_by_stream[str(scene["sensor_stream"])]
        ]
        output[window_key] = sorted(
            available,
            key=lambda row: (
                str(row["sensing_time"]),
                str(row["sensor_stream"]),
                str(row["ee_system_index"]),
            ),
        )
    return output


def _build_state_year_collection(
    ee: Any,
    state: str,
    crop_year: int,
    geometry: dict[str, Any],
    window_keys: list[str],
    assignments: dict[str, list[dict[str, Any]]],
) -> Any:
    state_geometry = ee.Geometry(geometry)
    available = _available_state_year_scenes(ee, assignments, state, window_keys)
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


def _unit_complete_in_cache(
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


def _progress(
    units: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    scenes: dict[str, dict[str, Any]],
    *,
    legacy_asset_ids: list[str],
    submitted_units: int,
    status: str,
    error: str = "",
) -> dict[str, Any]:
    states = Counter(str(unit["status"]) for unit in units.values())
    payload = {
        "schema_version": 1,
        "phase": "4B",
        "status": status,
        "production_version": PRODUCTION_VERSION,
        "asset_parent": ASSET_PARENT,
        "total_state_year_units": 90,
        "reused_complete_units": states["REUSED_V8"] + states["REUSED_PRODUCTION"],
        "submitted_units": submitted_units,
        "pending_ready_units": states["READY"],
        "running_units": states["RUNNING"],
        "completed_units": states["COMPLETED"]
        + states["REUSED_V8"]
        + states["REUSED_PRODUCTION"],
        "failed_units": states["FAILED"],
        "current_valid_weekly_row_count": len(rows),
        "current_source_scene_ledger_row_count": len(scenes),
        "legacy_v8_asset_count": len(legacy_asset_ids),
        "legacy_v8_asset_identity_sha256": hashlib.sha256(
            "\n".join(legacy_asset_ids).encode()
        ).hexdigest(),
        "full_extraction_launched": True,
        "last_update_timestamp": _utc_now(),
        "error": error,
        "units": units,
    }
    write_json(PROGRESS_PATH, payload)
    return payload


def _prelaunch(ee: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    recommendation = json.loads(
        (REMEDIATION / "recommendation.json").read_text(encoding="utf-8")
    )
    equivalence = json.loads(
        (REMEDIATION / "scientific_equivalence_summary.json").read_text(
            encoding="utf-8"
        )
    )
    if recommendation.get("decision") != "USE_STATE_YEAR_BATCHING":
        raise RuntimeError("Performance-remediation recommendation is not state-year")
    if equivalence.get("status") != "PASS":
        raise RuntimeError("Scientific equivalence artifact is not PASS")
    task_list = ee.data.getTaskList()
    active_legacy = [
        task
        for task in task_list
        if LEGACY_TASK_RE.fullmatch(str(task.get("description", "")))
        and str(task.get("state")) in {"READY", "RUNNING"}
    ]
    if active_legacy:
        raise RuntimeError(f"Active legacy v8 tasks remain: {active_legacy}")
    full_production = [
        task
        for task in task_list
        if PRODUCTION_VERSION in str(task.get("description", ""))
    ]
    assets = _list_assets(ee)
    return {"existing_production_tasks": len(full_production)}, assets


def _run_command(command: list[str], label: str) -> dict[str, Any]:
    result = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    return {
        "label": label,
        "command": command,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-4000:],
        "stderr_tail": result.stderr[-4000:],
    }


def _finalize(
    metadata: list[dict[str, Any]],
    timing: Any,
    cache_payload: dict[str, Any],
    prior_replay: dict[str, dict[str, Any]],
    phase4a_validation: str,
    units: dict[str, dict[str, Any]],
    legacy_asset_ids: list[str],
    submitted_units: int,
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
    checks = [
        _run_command(
            [
                str(ROOT / ".venv/Scripts/python.exe"),
                "scripts/validate_phase4b_satellite_features.py",
            ],
            "phase4b_validator",
        ),
        _run_command(
            [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest", "-q", "tests/phase4b"],
            "targeted_tests",
        ),
        _run_command(
            [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest", "-q"],
            "full_test_suite",
        ),
        _run_command(
            [str(ROOT / ".venv/Scripts/ruff.exe"), "check", "src/aicrops", "tests", "scripts"],
            "ruff",
        ),
        _run_command(
            [str(ROOT / ".venv/Scripts/mypy.exe"), "src/aicrops"],
            "mypy",
        ),
        _run_command(
            [
                str(ROOT / ".venv/Scripts/python.exe"),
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
        decision_path = OUT / "phase4b_readiness_decision.json"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            decision["phase5_authorization"] = "blocked_final_verification_failed"
            decision["phase4b_sealed"] = False
            write_json(decision_path, decision)
        _progress(
            units,
            rows,
            scenes,
            legacy_asset_ids=legacy_asset_ids,
            submitted_units=submitted_units,
            status="FINAL_VALIDATION_FAILED",
            error=json.dumps(failures, sort_keys=True),
        )
        raise RuntimeError(f"Final Phase 4B verification failed: {failures}")
    _progress(
        units,
        rows,
        scenes,
        legacy_asset_ids=legacy_asset_ids,
        submitted_units=submitted_units,
        status="PHASE4B_SEALED",
    )
    print("PHASE4B_VALIDATION=PASS", flush=True)
    print("PHASE4B_SEALED=YES", flush=True)


def run(*, poll_seconds: int, max_transient_retries: int) -> None:
    if poll_seconds < 60:
        raise ValueError("poll_seconds must be at least 60")
    prior_replay, phase4a_validation = phase4a_precheck()
    ee = initialize_ee()
    _, assets = _prelaunch(ee)
    timing = load_timing_windows()
    windows = build_unique_windows(timing)
    geometries = state_geometries(ee)
    metadata = collect_cmr_metadata(geometries, windows, workers=4)
    assignments = assign_scenes_to_windows(metadata, windows)
    cache_payload, rows, scenes = _load_cache()
    legacy_asset_ids = _ingest_legacy_assets(
        ee, assets, cache_payload, rows, scenes
    )
    assets = _list_assets(ee)
    asset_ids = {str(asset["id"]) for asset in assets}
    units: dict[str, dict[str, Any]] = {}
    tasks: dict[str, Any] = {}
    submitted_units = 0
    active_tasks = {
        str(task.get("description")): task
        for task in ee.data.getTaskList()
        if str(task.get("state")) in {"READY", "RUNNING"}
    }

    for state, abbreviation, _ in US_STATES:
        for crop_year in range(2017, 2026):
            unit_key = f"{state}|{crop_year}"
            window_keys = [
                str(value)
                for value in windows.loc[windows.crop_year.eq(crop_year), "window_key"]
            ]
            asset_id = _production_asset_id(abbreviation, crop_year)
            description = _production_description(abbreviation, crop_year)
            units[unit_key] = {
                "state": state,
                "crop_year": crop_year,
                "asset_id": asset_id,
                "description": description,
                "expected_weekly_rows": len(window_keys),
                "status": "PLANNED",
                "retry_count": 0,
                "task_id": "",
                "error": "",
            }
            if asset_id in asset_ids:
                exported = ee.FeatureCollection(asset_id).getInfo()["features"]
                _consume_state_year_export(
                    exported, state, window_keys, rows, scenes
                )
                units[unit_key]["status"] = "REUSED_PRODUCTION"
                write_json(CACHE_PATH, cache_payload)
                continue
            if _unit_complete_in_cache(state, window_keys, rows, scenes):
                units[unit_key]["status"] = "REUSED_V8"
                continue
            prior = active_tasks.get(description)
            if prior is not None:
                task = ee.batch.Task(str(prior["id"]))
                tasks[unit_key] = task
                units[unit_key]["status"] = str(prior["state"])
                units[unit_key]["task_id"] = str(prior["id"])
                continue
            collection = _build_state_year_collection(
                ee,
                state,
                crop_year,
                geometries[state]["geometry"],
                window_keys,
                assignments,
            )
            task = ee.batch.Export.table.toAsset(
                collection=collection,
                description=description,
                assetId=asset_id,
            )
            task.start()
            tasks[unit_key] = task
            submitted_units += 1
            units[unit_key]["status"] = "READY"
            units[unit_key]["task_id"] = str(task.id)
            _progress(
                units,
                rows,
                scenes,
                legacy_asset_ids=legacy_asset_ids,
                submitted_units=submitted_units,
                status="SUBMITTING",
            )

    _progress(
        units,
        rows,
        scenes,
        legacy_asset_ids=legacy_asset_ids,
        submitted_units=submitted_units,
        status="RUNNING",
    )
    while tasks:
        for unit_key, task in list(tasks.items()):
            status = task.status()
            task_state = str(status.get("state", "UNKNOWN"))
            units[unit_key]["status"] = task_state
            units[unit_key]["task_id"] = str(status.get("id", task.id))
            if task_state == "COMPLETED":
                unit = units[unit_key]
                state = str(unit["state"])
                crop_year = int(unit["crop_year"])
                window_keys = [
                    str(value)
                    for value in windows.loc[
                        windows.crop_year.eq(crop_year), "window_key"
                    ]
                ]
                exported = ee.FeatureCollection(str(unit["asset_id"])).getInfo()[
                    "features"
                ]
                _consume_state_year_export(
                    exported, state, window_keys, rows, scenes
                )
                write_json(CACHE_PATH, cache_payload)
                tasks.pop(unit_key)
            elif task_state in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
                message = str(status.get("error_message", task_state))
                units[unit_key]["error"] = message
                retry_count = int(units[unit_key]["retry_count"])
                transient = any(marker in message.lower() for marker in TRANSIENT_MARKERS)
                if transient and retry_count < max_transient_retries:
                    unit = units[unit_key]
                    state = str(unit["state"])
                    crop_year = int(unit["crop_year"])
                    window_keys = [
                        str(value)
                        for value in windows.loc[
                            windows.crop_year.eq(crop_year), "window_key"
                        ]
                    ]
                    collection = _build_state_year_collection(
                        ee,
                        state,
                        crop_year,
                        geometries[state]["geometry"],
                        window_keys,
                        assignments,
                    )
                    retry_task = ee.batch.Export.table.toAsset(
                        collection=collection,
                        description=str(unit["description"]),
                        assetId=str(unit["asset_id"]),
                    )
                    retry_task.start()
                    tasks[unit_key] = retry_task
                    submitted_units += 1
                    units[unit_key]["retry_count"] = retry_count + 1
                    units[unit_key]["status"] = "READY"
                    units[unit_key]["task_id"] = str(retry_task.id)
                else:
                    units[unit_key]["status"] = "FAILED"
                    _progress(
                        units,
                        rows,
                        scenes,
                        legacy_asset_ids=legacy_asset_ids,
                        submitted_units=submitted_units,
                        status="DETERMINISTIC_FAILURE",
                        error=f"{unit_key}: {message}",
                    )
                    raise RuntimeError(f"State-year task failed: {unit_key}: {message}")
        _progress(
            units,
            rows,
            scenes,
            legacy_asset_ids=legacy_asset_ids,
            submitted_units=submitted_units,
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
            f"Final weekly key universe mismatch: missing={len(expected_keys - set(rows))} "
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
        submitted_units,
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
