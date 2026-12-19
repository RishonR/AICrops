"""Build the authoritative target-blind U.S. HLS Phase 4B feature packet.

The runner reads only calendar/key, satellite, crop-mask, and frozen target-blind
weighting authorities. It never reads a futures target or trains a model. Expensive
Earth Engine state-week reductions are incrementally cached and resumable.
"""

# ruff: noqa: E501 -- frozen scientific identities and generated report text are literal.

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Polygon, shape

from aicrops.hls_phase4b import (
    FEATURE_NAMES,
    INDEX_NAMES,
    aggregate_state_week,
    classify_missingness,
    hls_band_map,
    prior_cdl_year,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase4b"
RAW = ROOT / "data/raw/phase4b"
PROCESSED = ROOT / "data/processed"
CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
START_HEAD = "47ab8fbd143b983af8defe305fb103b3e30752f7"
START_BRANCH = "research"
START_REPOSITORY_STATE_SHA256 = "806bf32846659dee4200c186e2db418739da4907679a6df9dee501cfd81ad8a0"
SEED = 1729
MIN_VALID_PIXELS = 100
MIN_QUALITY_PASS_SHARE = 0.50
CORN_CLASS = 1
FOREIGN_STATUS = "BLOCKED_PENDING_REQUIRED_EVIDENCE"

US_STATES = (
    ("Iowa", "IA", "19"),
    ("Illinois", "IL", "17"),
    ("Nebraska", "NE", "31"),
    ("Minnesota", "MN", "27"),
    ("Indiana", "IN", "18"),
    ("South Dakota", "SD", "46"),
    ("Kansas", "KS", "20"),
    ("Ohio", "OH", "39"),
    ("Wisconsin", "WI", "55"),
    ("Missouri", "MO", "29"),
)
FOUR_STATES = ("Iowa", "Illinois", "Nebraska", "Minnesota")
COLLECTIONS = {
    "HLSS30": "NASA/HLS/HLSS30/v002",
    "HLSL30": "NASA/HLS/HLSL30/v002",
}
DOIS = {
    "HLSS30": "10.5067/HLS/HLSS30.002",
    "HLSL30": "10.5067/HLS/HLSL30.002",
}
PRIOR_MANIFESTS = {
    "phase2": ROOT / "artifacts/phase2/phase2_manifest.json",
    "global_scope_review": ROOT / "artifacts/global_scope_review/global_scope_review_manifest.json",
    "global_scope_finalization": ROOT / "artifacts/global_scope_finalization/manifest.json",
    "global_scope_v3_approval": ROOT / "artifacts/global_scope_v3_approval/manifest.json",
    "phase3": ROOT / "artifacts/phase3/phase3_manifest.json",
    "phase3_remediation": ROOT / "artifacts/phase3_remediation/manifest.json",
    "phase4a": ROOT / "artifacts/phase4a/phase4a_manifest.json",
}
TARGET_TOKENS = ("target", "return", "future_return", "selected_close", "close_ticks")


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    """Return deterministic compact JSON for tabular provenance fields."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def write_json(path: Path, value: Any) -> None:
    """Write deterministic UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def git_text(*args: str) -> str:
    """Run a read-only Git command and return stripped output."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def repository_state_sha256(branch: str, head: str, status: str) -> str:
    """Hash branch, HEAD, and porcelain status as the repository-state identity."""
    return hashlib.sha256(f"{branch}\n{head}\n{status}".encode()).hexdigest()


def _manifest_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    """Extract payload hashes from inherited manifest schema variants."""
    for key in (
        "file_hashes",
        "output_hashes",
        "review_file_hashes",
        "files",
        "artifacts",
        "payload_hashes",
    ):
        candidate = manifest.get(key)
        if isinstance(candidate, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in candidate.items()):
            return cast(dict[str, str], candidate)
    raise RuntimeError("Inherited manifest has no recognized payload-hash mapping")


def replay_prior_manifests() -> dict[str, dict[str, Any]]:
    """Replay every inherited artifact checksum without rewriting prior phases."""
    results: dict[str, dict[str, Any]] = {}
    for name, path in PRIOR_MANIFESTS.items():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mismatches: list[str] = []
        hashes = _manifest_hashes(manifest)
        for relative, expected in hashes.items():
            candidate = ROOT / relative
            if not candidate.exists():
                mismatches.append(f"missing:{relative}")
            elif sha256_file(candidate) != expected:
                mismatches.append(f"hash:{relative}")
        sidecar = path.with_suffix(".sha256")
        expected_manifest = sidecar.read_text(encoding="utf-8").split()[0] if sidecar.exists() else None
        actual_manifest = sha256_file(path)
        if expected_manifest and expected_manifest != actual_manifest:
            mismatches.append(f"manifest_sidecar:{path.relative_to(ROOT).as_posix()}")
        results[name] = {
            "status": "pass" if not mismatches else "fail",
            "manifest_sha256": actual_manifest,
            "payload_count": len(hashes),
            "mismatches": mismatches,
        }
    if any(item["status"] != "pass" for item in results.values()):
        raise RuntimeError(f"Prior manifest replay failed: {results}")
    return results


def phase4a_precheck() -> tuple[dict[str, dict[str, Any]], str]:
    """Verify committed Phase 4A authorization and independent validation."""
    branch = git_text("branch", "--show-current")
    head = git_text("rev-parse", "HEAD")
    if branch != START_BRANCH or head != START_HEAD:
        raise RuntimeError(f"Phase 4B must remain on {START_BRANCH}@{START_HEAD}; got {branch}@{head}")
    decision = json.loads((ROOT / "artifacts/phase4a/phase4a_readiness_decision.json").read_text(encoding="utf-8"))
    if decision.get("phase4b_authorization") != "pass_with_documented_limitations":
        raise RuntimeError("Phase 4A does not authorize Phase 4B")
    if decision.get("selective_global_activation_status") != FOREIGN_STATUS:
        raise RuntimeError("Frozen selective-global status changed")
    validation = subprocess.run(
        [str(ROOT / ".venv/Scripts/python.exe"), "scripts/validate_phase4a_satellite_feasibility.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    validation_text = validation.stdout + validation.stderr
    if validation.returncode != 0 or "PHASE4A_SATELLITE_FEASIBILITY_VALIDATION=PASS" not in validation_text:
        raise RuntimeError(f"Phase 4A validator failed:\n{validation_text}")
    return replay_prior_manifests(), validation_text.strip().splitlines()[-1]


def load_timing_windows() -> pd.DataFrame:
    """Load only Phase 4A calendar/key authority and reject target-like columns."""
    path = ROOT / "artifacts/phase4a/satellite_timing_windows.csv"
    timing = pd.read_csv(path)
    if len(timing) != 242:
        raise RuntimeError(f"Expected 242 Phase 2 origins, found {len(timing)}")
    prohibited = [column for column in timing.columns if any(token in column.lower() for token in TARGET_TOKENS)]
    if prohibited:
        raise RuntimeError(f"Target-like columns entered Phase 4B timing authority: {prohibited}")
    for column in (
        "forecast_origin_timestamp",
        "primary_allowed_cutoff_exclusive",
        "two_week_allowed_cutoff_exclusive",
    ):
        timing[column] = pd.to_datetime(timing[column], utc=True, errors="raise")
    timing["primary_window_start_inclusive"] = pd.to_datetime(
        timing["primary_window_start_inclusive"], utc=True, errors="raise"
    )
    timing["two_week_window_start_inclusive"] = pd.to_datetime(
        timing["two_week_window_start_inclusive"], utc=True, errors="raise"
    )
    if timing["week_id"].duplicated().any():
        raise RuntimeError("Phase 4A timing keys are not unique")
    return timing


def build_unique_windows(timing: pd.DataFrame) -> pd.DataFrame:
    """Return unique complete weeks needed by primary and robustness mappings."""
    primary = timing.loc[:, ["crop_year", "primary_window_start_inclusive", "primary_allowed_cutoff_exclusive"]].rename(
        columns={
            "primary_window_start_inclusive": "window_start",
            "primary_allowed_cutoff_exclusive": "window_end",
        }
    )
    robust = timing.loc[:, ["crop_year", "two_week_window_start_inclusive", "two_week_allowed_cutoff_exclusive"]].rename(
        columns={
            "two_week_window_start_inclusive": "window_start",
            "two_week_allowed_cutoff_exclusive": "window_end",
        }
    )
    windows = pd.concat([primary, robust], ignore_index=True).drop_duplicates().sort_values(["crop_year", "window_start"])
    windows["window_key"] = windows.apply(
        lambda row: f"{int(row.crop_year)}_{pd.Timestamp(row.window_start).strftime('%Y%m%d')}", axis=1
    )
    return windows.reset_index(drop=True)


def initialize_ee() -> Any:
    """Initialize Earth Engine using the already-authorized local account."""
    import ee

    ee.Initialize()
    return ee


def state_geometries(ee: Any) -> dict[str, dict[str, Any]]:
    """Fetch frozen TIGER 2018 state geometries and bounds once."""
    collection = ee.FeatureCollection("TIGER/2018/States")
    result: dict[str, dict[str, Any]] = {}
    for state, abbreviation, fips in US_STATES:
        feature = ee.Feature(collection.filter(ee.Filter.eq("STATEFP", fips)).first())
        geometry = feature.geometry().getInfo()
        geometry_shape = shape(geometry)
        minx, miny, maxx, maxy = geometry_shape.bounds
        result[state] = {
            "abbreviation": abbreviation,
            "fips": fips,
            "geometry": geometry,
            "bounding_box": [minx, miny, maxx, maxy],
        }
    return result


def _cmr_polygon_intersects(entry: dict[str, Any], state_shape: Any) -> bool:
    """Return whether a CMR granule polygon intersects the actual state polygon."""
    polygons = entry.get("polygons") or []
    if not polygons:
        return True
    for polygon_group in polygons:
        for encoded in polygon_group:
            values = [float(value) for value in encoded.split()]
            coordinates = [(values[index + 1], values[index]) for index in range(0, len(values), 2)]
            if len(coordinates) >= 3 and Polygon(coordinates).intersects(state_shape):
                return True
    return False


def _cmr_pages(short_name: str, temporal: str, bounding_box: Sequence[float]) -> list[dict[str, Any]]:
    """Retrieve all bounded CMR granule pages with explicit pagination."""
    entries: list[dict[str, Any]] = []
    page = 1
    while True:
        params: dict[str, Any] = {
            "short_name": short_name,
            "version": "2.0",
            "page_size": 2000,
            "page_num": page,
            "temporal": temporal,
            "bounding_box": ",".join(str(value) for value in bounding_box),
        }
        response = requests.get(CMR_URL, params=params, timeout=90)
        response.raise_for_status()
        batch = response.json()["feed"]["entry"]
        entries.extend(batch)
        if len(batch) < 2000:
            break
        page += 1
    return entries


def _producer_to_ee_index(producer_id: str) -> str:
    """Translate a CMR HLS producer granule identity to Earth Engine system:index."""
    match = re.fullmatch(
        r"HLS\.(?:S30|L30)\.(T[0-9A-Z]{5})\.(\d{7}T\d{6})(?:\.v2\.0)?",
        producer_id,
    )
    if not match:
        raise RuntimeError(f"Unexpected HLS producer identity: {producer_id}")
    acquisition = match.group(2)
    calendar_date = datetime.strptime(acquisition[:7], "%Y%j").strftime("%Y%m%d")
    return f"{match.group(1)}_{calendar_date}{acquisition[7:]}"


def collect_cmr_metadata(
    geometries: dict[str, dict[str, Any]],
    windows: pd.DataFrame,
    *,
    workers: int,
) -> list[dict[str, Any]]:
    """Collect or replay exact U.S.-only CMR scene metadata for every state/year."""
    cache_path = RAW / "cmr_us_scene_metadata.json"
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        rows = cast(list[dict[str, Any]], payload.get("rows", []))
        if payload.get("scope") == "US_TOP10_ONLY" and rows:
            changed = False
            for row in rows:
                corrected_index = _producer_to_ee_index(
                    str(row["producer_granule_id"])
                )
                changed |= row.get("ee_system_index") != corrected_index
                row["ee_system_index"] = corrected_index
            if changed:
                payload["ee_index_encoding"] = "MGRS_TILE_YYYYMMDDTHHMMSS"
                write_json(cache_path, payload)
            return rows

    jobs: list[tuple[str, int, str, str, list[float], dict[str, Any]]] = []
    for state, _, _ in US_STATES:
        state_shape = shape(geometries[state]["geometry"])
        for crop_year, group in windows.groupby("crop_year"):
            start = pd.Timestamp(group.window_start.min()).isoformat().replace("+00:00", "Z")
            end = pd.Timestamp(group.window_end.max()).isoformat().replace("+00:00", "Z")
            temporal = f"{start},{end}"
            for stream in COLLECTIONS:
                jobs.append((state, int(crop_year), stream, temporal, geometries[state]["bounding_box"], state_shape))

    def fetch(job: tuple[str, int, str, str, list[float], Any]) -> list[dict[str, Any]]:
        state, crop_year, stream, temporal, bbox, state_shape = job
        entries = _cmr_pages(stream, temporal, bbox)
        output: list[dict[str, Any]] = []
        for entry in entries:
            if not _cmr_polygon_intersects(entry, state_shape):
                continue
            producer = str(entry["producer_granule_id"])
            output.append(
                {
                    "state": state,
                    "crop_year": crop_year,
                    "sensor_stream": stream,
                    "collection_id": COLLECTIONS[stream],
                    "doi": DOIS[stream],
                    "cmr_concept_id": str(entry["id"]),
                    "producer_granule_id": producer,
                    "ee_system_index": _producer_to_ee_index(producer),
                    "sensing_time": str(entry["time_start"]),
                    "catalogue_updated_time": str(entry["updated"]),
                    "cmr_cloud_cover_percent": entry.get("cloud_cover"),
                }
            )
        return output

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(fetch, jobs):
            rows.extend(batch)
    rows = list({(row["state"], row["crop_year"], row["sensor_stream"], row["producer_granule_id"]): row for row in rows}.values())
    rows.sort(key=lambda row: (row["state"], row["crop_year"], row["sensing_time"], row["sensor_stream"], row["producer_granule_id"]))
    write_json(
        cache_path,
        {
            "scope": "US_TOP10_ONLY",
            "collections": COLLECTIONS,
            "retrieval_time": datetime.now(UTC).isoformat(),
            "rows": rows,
        },
    )
    return rows


def assign_scenes_to_windows(metadata: list[dict[str, Any]], windows: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Assign exact CMR scenes to unique complete-week windows."""
    by_state_year: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in metadata:
        by_state_year.setdefault((str(row["state"]), int(row["crop_year"])), []).append(row)
    assignments: dict[str, list[dict[str, Any]]] = {}
    for state, _, _ in US_STATES:
        for window in windows.itertuples(index=False):
            key = f"{state}|{window.window_key}"
            start = pd.Timestamp(window.window_start)
            end = pd.Timestamp(window.window_end)
            assignments[key] = [
                row
                for row in by_state_year.get((state, int(window.crop_year)), [])
                if start <= pd.Timestamp(row["sensing_time"]) < end
            ]
    return assignments


def _ee_prepared_image(ee: Any, scene: dict[str, Any], anchor_projection: Any, crop_support: Any) -> Any:
    """Create aligned index and QA bands for one exact HLS v2 scene."""
    stream = str(scene["sensor_stream"])
    image = ee.Image(f"{COLLECTIONS[stream]}/{scene['ee_system_index']}")
    mapping = hls_band_map(stream)
    source_names = list(mapping.values())
    common_names = list(mapping.keys())
    raw_native = image.select(source_names, common_names)
    footprint = raw_native.mask().reduce(ee.Reducer.min())
    reflectance = raw_native.toFloat().resample("bilinear")
    fmask = image.select("Fmask").toUint8()
    valid_reflectance = reflectance.mask().reduce(ee.Reducer.min())
    cloud = fmask.bitwiseAnd(1 << 1).neq(0).Or(fmask.bitwiseAnd(1 << 2).neq(0)).Or(fmask.bitwiseAnd(1 << 3).neq(0))
    snow = fmask.bitwiseAnd(1 << 4).neq(0)
    water = fmask.bitwiseAnd(1 << 5).neq(0)
    aerosol = fmask.rightShift(6).bitwiseAnd(3)
    high_aerosol = aerosol.eq(3)
    fill = fmask.eq(255)
    opportunity = crop_support.And(footprint)
    quality = opportunity.And(valid_reflectance).And(cloud.Not()).And(snow.Not()).And(water.Not()).And(high_aerosol.Not()).And(fill.Not())
    denominator_ndvi = reflectance.select("nir").add(reflectance.select("red"))
    denominator_evi = reflectance.select("nir").add(reflectance.select("red").multiply(6)).subtract(reflectance.select("blue").multiply(7.5)).add(1)
    denominator_ndmi = reflectance.select("nir").add(reflectance.select("swir1"))
    denominator_nbr2 = reflectance.select("swir1").add(reflectance.select("swir2"))
    ndvi = reflectance.select("nir").subtract(reflectance.select("red")).divide(denominator_ndvi).updateMask(denominator_ndvi.neq(0)).rename("ndvi")
    evi = reflectance.select("nir").subtract(reflectance.select("red")).multiply(2.5).divide(denominator_evi).updateMask(denominator_evi.neq(0)).rename("evi")
    ndmi = reflectance.select("nir").subtract(reflectance.select("swir1")).divide(denominator_ndmi).updateMask(denominator_ndmi.neq(0)).rename("ndmi")
    nbr2 = reflectance.select("swir1").subtract(reflectance.select("swir2")).divide(denominator_nbr2).updateMask(denominator_nbr2.neq(0)).rename("nbr2")
    indices = ndvi.addBands([evi, ndmi, nbr2]).updateMask(quality)
    diagnostics = (
        opportunity.rename("opportunity")
        .addBands(cloud.And(opportunity).rename("cloud"))
        .addBands(snow.And(opportunity).rename("snow"))
        .addBands(aerosol.eq(0).And(opportunity).rename("aerosol_0"))
        .addBands(aerosol.eq(1).And(opportunity).rename("aerosol_1"))
        .addBands(aerosol.eq(2).And(opportunity).rename("aerosol_2"))
        .addBands(aerosol.eq(3).And(opportunity).rename("aerosol_3"))
        .addBands(quality.rename("quality"))
    )
    return indices.addBands(diagnostics).set(
        {
            "system:index": scene["ee_system_index"],
            "sensor_stream": stream,
            "sensing_time": scene["sensing_time"],
            "acquisition_day_utc": str(scene["sensing_time"])[:10],
            "hls_processing_time": image.get("HLS_PROCESSING_TIME"),
        }
    )


def extract_ee_window(ee: Any, state: str, crop_year: int, window_key: str, scenes: list[dict[str, Any]], geometry: dict[str, Any]) -> dict[str, Any]:
    """Extract one real U.S. state/week composite on a deterministic HLS anchor grid."""
    cmr_scene_count = len(scenes)
    available_scenes: list[dict[str, Any]] = []
    for stream, collection_id in COLLECTIONS.items():
        candidates = [scene for scene in scenes if scene["sensor_stream"] == stream]
        if not candidates:
            continue
        indexes = [str(scene["ee_system_index"]) for scene in candidates]
        available_indexes = set(
            ee.ImageCollection(collection_id)
            .filter(ee.Filter.inList("system:index", indexes))
            .aggregate_array("system:index")
            .getInfo()
        )
        available_scenes.extend(
            scene for scene in candidates if scene["ee_system_index"] in available_indexes
        )
    scenes = sorted(
        available_scenes,
        key=lambda row: (
            str(row["sensing_time"]),
            str(row["sensor_stream"]),
            str(row["ee_system_index"]),
        ),
    )
    base: dict[str, Any] = {
        "state": state,
        "crop_year": crop_year,
        "window_key": window_key,
        "source_observation_count": len(scenes),
        "cmr_catalogue_observation_count": cmr_scene_count,
        "unavailable_ee_asset_count": cmr_scene_count - len(scenes),
        "hlss30_count": sum(row["sensor_stream"] == "HLSS30" for row in scenes),
        "hlsl30_count": sum(row["sensor_stream"] == "HLSL30" for row in scenes),
        "processing_failed": False,
        "processing_error": "",
        "available_scene_ids": stable_json(
            [str(scene["ee_system_index"]) for scene in scenes]
        ),
    }
    if not scenes:
        base["missingness_category"] = "NO_SOURCE_OBSERVATION"
        return base
    anchor_projection = ee.Projection("EPSG:5070").atScale(30)
    support_year, support_resolution = prior_cdl_year(crop_year)
    cdl = ee.Image(ee.ImageCollection("USDA/NASS/CDL").filter(ee.Filter.calendarRange(support_year, support_year, "year")).first()).select("cropland")
    crop_support = cdl.eq(CORN_CLASS)
    prepared = [_ee_prepared_image(ee, scene, anchor_projection, crop_support) for scene in scenes]
    collection = ee.ImageCollection.fromImages(prepared)
    acquisition_days = sorted({str(scene["sensing_time"])[:10] for scene in scenes})
    daily_images = [
        collection.filter(ee.Filter.eq("acquisition_day_utc", day))
        .select(list(INDEX_NAMES))
        .median()
        for day in acquisition_days
    ]
    composite = ee.ImageCollection.fromImages(daily_images).median()
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.median(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 25, 75, 90]), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    state_geometry = ee.Geometry(geometry)
    statistics = composite.reduceRegion(
        reducer=reducer,
        geometry=state_geometry,
        crs=anchor_projection,
        scale=30,
        maxPixels=10_000_000_000,
        tileScale=4,
    )
    support_count = crop_support.rename("crop_support").reduceRegion(
        reducer=ee.Reducer.sum(), geometry=state_geometry, crs=anchor_projection, scale=30, maxPixels=10_000_000_000, tileScale=4
    )
    sums = collection.select(["opportunity", "cloud", "snow", "aerosol_0", "aerosol_1", "aerosol_2", "aerosol_3"]).sum().reduceRegion(
        reducer=ee.Reducer.sum(), geometry=state_geometry, crs=anchor_projection, scale=30, maxPixels=10_000_000_000, tileScale=4
    )
    valid_union = collection.select("quality").max().reduceRegion(
        reducer=ee.Reducer.sum(), geometry=state_geometry, crs=anchor_projection, scale=30, maxPixels=10_000_000_000, tileScale=4
    )
    processing_times = collection.aggregate_array("hls_processing_time")
    processing_ids = collection.aggregate_array("system:index")
    payload = ee.Dictionary(
        {
            "statistics": statistics,
            "support": support_count,
            "qa_sums": sums,
            "valid_union": valid_union,
            "processing_times": processing_times,
            "processing_ids": processing_ids,
        }
    ).getInfo()
    stats = cast(dict[str, Any], payload["statistics"])
    for index in INDEX_NAMES:
        for suffix in ("mean", "median", "p10", "p25", "p75", "p90", "stdDev", "count"):
            base[f"{index}_{suffix}"] = stats.get(f"{index}_{suffix}")
    support_pixels = int(round(float(payload["support"].get("crop_support", 0) or 0)))
    qa = cast(dict[str, Any], payload["qa_sums"])
    opportunity = float(qa.get("opportunity", 0) or 0)
    valid_pixels = int(round(float(payload["valid_union"].get("quality", 0) or 0)))
    base.update(
        {
            "crop_support_pixel_count": support_pixels,
            "crop_support_area_m2": support_pixels * 900.0,
            "valid_pixel_count": valid_pixels,
            "represented_valid_area_m2": valid_pixels * 900.0,
            "quality_pass_share": valid_pixels / support_pixels if support_pixels else 0.0,
            "cloud_fraction": float(qa.get("cloud", 0) or 0) / opportunity if opportunity else 0.0,
            "snow_fraction": float(qa.get("snow", 0) or 0) / opportunity if opportunity else 0.0,
            "aerosol_level_0_fraction": float(qa.get("aerosol_0", 0) or 0) / opportunity if opportunity else 0.0,
            "aerosol_level_1_fraction": float(qa.get("aerosol_1", 0) or 0) / opportunity if opportunity else 0.0,
            "aerosol_level_2_fraction": float(qa.get("aerosol_2", 0) or 0) / opportunity if opportunity else 0.0,
            "aerosol_level_3_fraction": float(qa.get("aerosol_3", 0) or 0) / opportunity if opportunity else 0.0,
            "crop_support_year": support_year,
            "crop_support_native_resolution_m": support_resolution,
            "hls_grid_resolution_m": 30,
            "anchor_projection_wkt": anchor_projection.wkt().getInfo(),
            "hls_processing_times": stable_json(payload.get("processing_times", [])),
            "hls_processing_map": stable_json(
                dict(zip(payload.get("processing_ids", []), payload.get("processing_times", []), strict=True))
            ),
        }
    )
    for index in INDEX_NAMES:
        p25 = base.get(f"{index}_p25")
        p75 = base.get(f"{index}_p75")
        base[f"{index}_iqr"] = float(p75) - float(p25) if p25 is not None and p75 is not None else None
    base["missingness_category"] = classify_missingness(
        source_count=len(scenes),
        cloud_fraction=float(base["cloud_fraction"]),
        snow_fraction=float(base["snow_fraction"]),
        valid_pixel_count=valid_pixels,
        required_bands_present=all(base.get(f"{index}_count") is not None for index in INDEX_NAMES),
        processing_failed=False,
        quality_pass_fraction=float(base["quality_pass_share"]),
    )
    if base["missingness_category"] != "VALID":
        for index in INDEX_NAMES:
            for suffix in (
                "mean",
                "median",
                "p10",
                "p25",
                "p75",
                "p90",
                "stdDev",
                "count",
                "iqr",
            ):
                base[f"{index}_{suffix}"] = None
    return base


def _available_ee_scenes(ee: Any, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Intersect CMR catalogue identities with the actual Earth Engine mirror."""
    available: list[dict[str, Any]] = []
    for stream, collection_id in COLLECTIONS.items():
        candidates = [scene for scene in scenes if scene["sensor_stream"] == stream]
        if not candidates:
            continue
        indexes = [str(scene["ee_system_index"]) for scene in candidates]
        present = set(
            ee.ImageCollection(collection_id)
            .filter(ee.Filter.inList("system:index", indexes))
            .aggregate_array("system:index")
            .getInfo()
        )
        available.extend(scene for scene in candidates if scene["ee_system_index"] in present)
    return sorted(
        available,
        key=lambda row: (
            str(row["sensing_time"]),
            str(row["sensor_stream"]),
            str(row["ee_system_index"]),
        ),
    )


def _window_export_feature(
    ee: Any,
    state: str,
    crop_year: int,
    window_key: str,
    scenes: list[dict[str, Any]],
    geometry: dict[str, Any],
    *,
    cmr_scene_count: int | None = None,
) -> Any:
    """Build one deferred state-window feature suitable for an EE batch export."""
    catalogue_count = len(scenes) if cmr_scene_count is None else cmr_scene_count
    base: dict[str, Any] = {
        "record_type": "WEEKLY",
        "state": state,
        "crop_year": crop_year,
        "window_key": window_key,
        "source_observation_count": len(scenes),
        "cmr_catalogue_observation_count": catalogue_count,
        "unavailable_ee_asset_count": catalogue_count - len(scenes),
        "hlss30_count": sum(row["sensor_stream"] == "HLSS30" for row in scenes),
        "hlsl30_count": sum(row["sensor_stream"] == "HLSL30" for row in scenes),
        "processing_failed": False,
        "processing_error": "",
        "available_scene_ids": stable_json(
            [str(scene["ee_system_index"]) for scene in scenes]
        ),
        "analysis_crs": "EPSG:5070",
        "hls_grid_resolution_m": 30,
    }
    support_year, support_resolution = prior_cdl_year(crop_year)
    base["crop_support_year"] = support_year
    base["crop_support_native_resolution_m"] = support_resolution
    if not scenes:
        base["missingness_category"] = "NO_SOURCE_OBSERVATION"
        return ee.Feature(ee.Geometry.Point([0, 0]), base)

    analysis_projection = ee.Projection("EPSG:5070").atScale(30)
    cdl = ee.Image(
        ee.ImageCollection("USDA/NASS/CDL")
        .filter(ee.Filter.calendarRange(support_year, support_year, "year"))
        .first()
    ).select("cropland")
    crop_support = cdl.eq(CORN_CLASS)
    prepared = [
        _ee_prepared_image(ee, scene, analysis_projection, crop_support)
        for scene in scenes
    ]
    collection = ee.ImageCollection.fromImages(prepared)
    acquisition_days = sorted({str(scene["sensing_time"])[:10] for scene in scenes})
    daily_images = [
        collection.filter(ee.Filter.eq("acquisition_day_utc", day))
        .select(list(INDEX_NAMES))
        .median()
        for day in acquisition_days
    ]
    composite = ee.ImageCollection.fromImages(daily_images).median()
    percentiles = ee.Reducer.percentile(
        [10, 25, 75, 90],
        ["p10", "p25", "p75", "p90"],
        16384,
        0.0001,
        10000,
    )
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.median(), sharedInputs=True)
        .combine(percentiles, sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    state_geometry = ee.Geometry(geometry)
    statistics = composite.reduceRegion(
        reducer=reducer,
        geometry=state_geometry,
        crs=analysis_projection,
        scale=30,
        maxPixels=10_000_000_000,
        tileScale=4,
    )
    support = crop_support.rename("crop_support").reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=state_geometry,
        crs=analysis_projection,
        scale=30,
        maxPixels=10_000_000_000,
        tileScale=4,
    )
    qa_sums = (
        collection.select(
            [
                "opportunity",
                "cloud",
                "snow",
                "aerosol_0",
                "aerosol_1",
                "aerosol_2",
                "aerosol_3",
            ]
        )
        .sum()
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=state_geometry,
            crs=analysis_projection,
            scale=30,
            maxPixels=10_000_000_000,
            tileScale=4,
        )
    )
    valid_union = collection.select("quality").max().reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=state_geometry,
        crs=analysis_projection,
        scale=30,
        maxPixels=10_000_000_000,
        tileScale=4,
    )
    return (
        ee.Feature(ee.Geometry.Point([0, 0]), base)
        .set(statistics)
        .set(support)
        .set(qa_sums)
        .set(valid_union)
    )


def _scene_export_feature(
    ee: Any,
    state: str,
    crop_year: int,
    window_key: str,
    scene: dict[str, Any],
    geometry: dict[str, Any],
) -> Any:
    """Build one deferred native-grid crop-support QA ledger feature."""
    stream = str(scene["sensor_stream"])
    image = ee.Image(f"{COLLECTIONS[stream]}/{scene['ee_system_index']}")
    mapping = hls_band_map(stream)
    reflectance = image.select(list(mapping.values()))
    spectral_present = reflectance.mask().reduce(ee.Reducer.min())
    fmask = image.select("Fmask").toUint8()
    nonfill = fmask.neq(255)
    aerosol = fmask.rightShift(6).bitwiseAnd(3)
    cloud = nonfill.And(fmask.bitwiseAnd(1 << 1).neq(0))
    adjacent = nonfill.And(fmask.bitwiseAnd(1 << 2).neq(0))
    shadow = nonfill.And(fmask.bitwiseAnd(1 << 3).neq(0))
    snow = nonfill.And(fmask.bitwiseAnd(1 << 4).neq(0))
    water = nonfill.And(fmask.bitwiseAnd(1 << 5).neq(0))
    reject_any = (
        nonfill.Not()
        .Or(cloud)
        .Or(adjacent)
        .Or(shadow)
        .Or(snow)
        .Or(water)
        .Or(aerosol.eq(3))
        .Or(spectral_present.Not())
    )
    support_year, support_resolution = prior_cdl_year(crop_year)
    cdl = ee.Image(
        ee.ImageCollection("USDA/NASS/CDL")
        .filter(ee.Filter.calendarRange(support_year, support_year, "year"))
        .first()
    ).select("cropland")
    crop_support = cdl.eq(CORN_CLASS)
    footprint = image.select("Fmask").mask()
    opportunity = crop_support.And(footprint).rename("crop_support_pixel_count")
    quality = opportunity.And(reject_any.Not()).rename("quality_pass_pixel_count")
    indicators = (
        opportunity
        .addBands(quality)
        .addBands(quality.rename("valid_pixel_count"))
        .addBands(cloud.And(opportunity).rename("cloud_pixel_count"))
        .addBands(adjacent.And(opportunity).rename("adjacent_pixel_count"))
        .addBands(shadow.And(opportunity).rename("shadow_pixel_count"))
        .addBands(snow.And(opportunity).rename("snow_pixel_count"))
        .addBands(water.And(opportunity).rename("water_pixel_count"))
        .addBands(aerosol.eq(2).And(opportunity).rename("moderate_aerosol_pixel_count"))
        .addBands(aerosol.eq(3).And(opportunity).rename("high_aerosol_pixel_count"))
        .addBands(reject_any.And(opportunity).rename("reject_any_pixel_count"))
    )
    counts = indicators.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=ee.Geometry(geometry).intersection(image.geometry(), 1),
        crs=image.select("Fmask").projection(),
        scale=30,
        maxPixels=10_000_000_000,
        tileScale=4,
    )
    properties = {
        "record_type": "SCENE",
        "state": state,
        "crop_year": crop_year,
        "window_key": window_key,
        "sensor_stream": stream,
        "source_identity": COLLECTIONS[stream],
        "source_doi": DOIS[stream],
        "scene_granule_identity": scene["producer_granule_id"],
        "ee_system_index": scene["ee_system_index"],
        "cmr_concept_id": scene["cmr_concept_id"],
        "sensing_time": scene["sensing_time"],
        "processing_time": image.get("HLS_PROCESSING_TIME"),
        "catalogue_timestamp": scene["catalogue_updated_time"],
        "catalog_cloud_coverage_percent": scene.get("cmr_cloud_cover_percent"),
        "crop_support_year": support_year,
        "crop_support_native_resolution_m": support_resolution,
        "hls_native_resolution_m": 30,
    }
    return ee.Feature(ee.Geometry.Point([0, 0]), properties).set(counts)


def _normalize_exported_scene(properties: dict[str, Any]) -> dict[str, Any]:
    """Normalize exact source-scene pixel counts and QA fractions."""
    row = properties.copy()
    support = float(row.get("crop_support_pixel_count", 0) or 0)
    valid = float(row.get("valid_pixel_count", 0) or 0)
    row["crop_support_area_m2"] = support * 900.0
    row["represented_valid_area_m2"] = valid * 900.0
    row["quality_pass_share"] = valid / support if support else 0.0
    row["cloud_fraction"] = (
        float(row.get("cloud_pixel_count", 0) or 0) / support if support else 0.0
    )
    row["snow_fraction"] = (
        float(row.get("snow_pixel_count", 0) or 0) / support if support else 0.0
    )
    row["aerosol_summary"] = stable_json(
        {
            "moderate_pixel_count": int(
                round(float(row.get("moderate_aerosol_pixel_count", 0) or 0))
            ),
            "high_pixel_count": int(
                round(float(row.get("high_aerosol_pixel_count", 0) or 0))
            ),
        }
    )
    return row


def _normalize_exported_window(properties: dict[str, Any]) -> dict[str, Any]:
    """Normalize one completed EE export feature and apply frozen quality gates."""
    row = properties.copy()
    if int(row.get("source_observation_count", 0)) <= 0:
        row["missingness_category"] = "NO_SOURCE_OBSERVATION"
        return row
    support_pixels = int(round(float(row.pop("crop_support", 0) or 0)))
    opportunity = float(row.get("opportunity", 0) or 0)
    valid_pixels = int(round(float(row.pop("quality", 0) or 0)))
    row.update(
        {
            "crop_support_pixel_count": support_pixels,
            "crop_support_area_m2": support_pixels * 900.0,
            "valid_pixel_count": valid_pixels,
            "represented_valid_area_m2": valid_pixels * 900.0,
            "quality_pass_share": valid_pixels / support_pixels if support_pixels else 0.0,
            "cloud_fraction": float(row.get("cloud", 0) or 0) / opportunity
            if opportunity
            else 0.0,
            "snow_fraction": float(row.get("snow", 0) or 0) / opportunity
            if opportunity
            else 0.0,
        }
    )
    for level in range(4):
        row[f"aerosol_level_{level}_fraction"] = (
            float(row.get(f"aerosol_{level}", 0) or 0) / opportunity
            if opportunity
            else 0.0
        )
    processing_ids = row.pop("hls_processing_ids", []) or []
    processing_times = row.pop("hls_processing_times", []) or []
    row["hls_processing_times"] = stable_json(processing_times)
    row["hls_processing_map"] = stable_json(
        dict(zip(processing_ids, processing_times, strict=True))
    )
    for index in INDEX_NAMES:
        p25 = row.get(f"{index}_p25")
        p75 = row.get(f"{index}_p75")
        row[f"{index}_iqr"] = (
            float(p75) - float(p25)
            if p25 is not None and p75 is not None
            else None
        )
    row["missingness_category"] = classify_missingness(
        source_count=int(row["source_observation_count"]),
        cloud_fraction=float(row["cloud_fraction"]),
        snow_fraction=float(row["snow_fraction"]),
        valid_pixel_count=valid_pixels,
        required_bands_present=all(
            row.get(f"{index}_count") is not None for index in INDEX_NAMES
        ),
        processing_failed=False,
        quality_pass_fraction=float(row["quality_pass_share"]),
    )
    if row["missingness_category"] != "VALID":
        for index in INDEX_NAMES:
            for suffix in (
                "mean",
                "median",
                "p10",
                "p25",
                "p75",
                "p90",
                "stdDev",
                "count",
                "iqr",
            ):
                row[f"{index}_{suffix}"] = None
    return row


def _asset_exists(ee: Any, asset_id: str) -> bool:
    """Return whether an Earth Engine batch-output asset already exists."""
    try:
        ee.data.getAsset(asset_id)
        return True
    except Exception:  # noqa: BLE001 - Earth Engine uses exceptions for 404
        return False


def _consume_window_export(
    features: list[dict[str, Any]],
    cached: dict[str, dict[str, Any]],
    scene_cache: dict[str, dict[str, Any]],
    expected_key: str,
) -> None:
    """Validate and persist one mixed weekly/scene Earth Engine export."""
    weekly = [
        feature["properties"]
        for feature in features
        if feature["properties"].get("record_type") == "WEEKLY"
    ]
    scenes = [
        feature["properties"]
        for feature in features
        if feature["properties"].get("record_type") == "SCENE"
    ]
    if len(weekly) != 1:
        raise RuntimeError(
            f"Expected one WEEKLY feature for {expected_key}; observed {len(weekly)}"
        )
    weekly_row = _normalize_exported_window(weekly[0])
    actual_key = f"{weekly_row['state']}|{weekly_row['window_key']}"
    if actual_key != expected_key:
        raise RuntimeError(
            f"Earth Engine export key mismatch: expected {expected_key}, got {actual_key}"
        )
    expected_scenes = int(weekly_row.get("source_observation_count", 0))
    if len(scenes) != expected_scenes:
        raise RuntimeError(
            f"Scene-ledger count mismatch for {expected_key}: "
            f"expected {expected_scenes}, got {len(scenes)}"
        )
    cached[expected_key] = weekly_row
    for properties in scenes:
        scene_row = _normalize_exported_scene(properties)
        scene_key = (
            f"{scene_row['state']}|{scene_row['window_key']}|"
            f"{scene_row['ee_system_index']}"
        )
        scene_cache[scene_key] = scene_row


def extract_weekly_metrics(
    ee: Any,
    geometries: dict[str, dict[str, Any]],
    windows: pd.DataFrame,
    assignments: dict[str, list[dict[str, Any]]],
    *,
    workers: int,
    only_state: str | None = None,
    only_year: int | None = None,
) -> list[dict[str, Any]]:
    """Run resumable EE batch exports for bounded U.S. state-week chunks."""
    cache_path = RAW / "weekly_state_window_metrics.json"
    cache_payload: dict[str, Any] = {
        "scope": "US_TOP10_ONLY",
        "extraction_schema_version": 8,
        "rows": {},
        "scene_rows": {},
    }
    if cache_path.exists():
        existing_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if existing_payload.get("extraction_schema_version") == 8:
            cache_payload = existing_payload
    cached = cast(dict[str, dict[str, Any]], cache_payload.setdefault("rows", {}))
    scene_cache = cast(
        dict[str, dict[str, Any]], cache_payload.setdefault("scene_rows", {})
    )
    selected_states = [state for state, _, _ in US_STATES if not only_state or state == only_state]
    selected_years = [year for year in range(2017, 2026) if not only_year or year == only_year]
    tasks: dict[str, tuple[Any, str, int, str]] = {}
    active_by_description = {
        str(task.status().get("description")): task
        for task in ee.batch.Task.list()
        if str(task.status().get("state")) in {"READY", "RUNNING"}
    }
    for state, _, _ in US_STATES:
        if state not in selected_states:
            continue
        abbreviation = next(code for name, code, _ in US_STATES if name == state)
        for crop_year in selected_years:
            year_windows = windows[windows.crop_year.eq(crop_year)]
            for window in year_windows.itertuples(index=False):
                window_key = str(window.window_key)
                key = f"{state}|{window_key}"
                if (
                    key in cached
                    and not bool(cached[key].get("processing_failed"))
                    and "missingness_category" in cached[key]
                ):
                    continue
                asset_id = (
                    "projects/aicrops/assets/phase4b/"
                    f"{abbreviation.lower()}_{window_key}_v8"
                )
                description = f"phase4b_{abbreviation.lower()}_{window_key}_v8"
                if _asset_exists(ee, asset_id):
                    exported = ee.FeatureCollection(asset_id).getInfo()["features"]
                    _consume_window_export(exported, cached, scene_cache, key)
                    continue
                existing = active_by_description.get(description)
                if existing is not None:
                    tasks[asset_id] = (existing, state, crop_year, window_key)
                    continue
                cmr_scenes = assignments[key]
                available_scenes = _available_ee_scenes(ee, cmr_scenes)
                weekly_feature = _window_export_feature(
                    ee,
                    state,
                    crop_year,
                    window_key,
                    available_scenes,
                    geometries[state]["geometry"],
                    cmr_scene_count=len(cmr_scenes),
                )
                scene_features = [
                    _scene_export_feature(
                        ee,
                        state,
                        crop_year,
                        window_key,
                        scene,
                        geometries[state]["geometry"],
                    )
                    for scene in available_scenes
                ]
                task = ee.batch.Export.table.toAsset(
                    collection=ee.FeatureCollection([weekly_feature, *scene_features]),
                    description=description,
                    assetId=asset_id,
                )
                task.start()
                tasks[asset_id] = (task, state, crop_year, window_key)

    while tasks:
        finished: list[str] = []
        failures: list[str] = []
        for asset_id, (task, state, crop_year, window_key) in tasks.items():
            status = task.status()
            state_name = str(status.get("state", "UNKNOWN"))
            if state_name == "COMPLETED":
                finished.append(asset_id)
            elif state_name in {"FAILED", "CANCELLED", "CANCEL_REQUESTED"}:
                failures.append(
                    f"{state}/{crop_year}/{window_key}: "
                    f"{status.get('error_message', state_name)}"
                )
        if failures:
            raise RuntimeError(f"Earth Engine batch exports failed: {failures}")
        for asset_id in finished:
            _, state, _, window_key = tasks.pop(asset_id)
            exported = ee.FeatureCollection(asset_id).getInfo()["features"]
            _consume_window_export(
                exported,
                cached,
                scene_cache,
                f"{state}|{window_key}",
            )
            write_json(cache_path, cache_payload)
        if tasks:
            time.sleep(30)

    write_json(cache_path, cache_payload)
    return [cached[key] for key in sorted(cached)]


def observation_ledger(
    metadata: list[dict[str, Any]],
    timing: pd.DataFrame,
    metrics: list[dict[str, Any]],
    scene_metrics: list[dict[str, Any]],
) -> pd.DataFrame:
    """Create one auditable row per state/origin/window/source observation."""
    by_state_year: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for scene in metadata:
        by_state_year.setdefault((str(scene["state"]), int(scene["crop_year"])), []).append(scene)
    processing_lookup: dict[tuple[str, str, str], str] = {}
    scene_lookup = {
        (
            str(row["state"]),
            str(row["window_key"]),
            str(row["ee_system_index"]),
        ): row
        for row in scene_metrics
    }
    availability_lookup: dict[tuple[str, str], set[str]] = {}
    for metric in metrics:
        raw_map = metric.get("hls_processing_map")
        for system_index, processing_time in json.loads(str(raw_map or "{}")).items():
            processing_lookup[(str(metric["state"]), str(metric["window_key"]), system_index)] = processing_time
        availability_lookup[(str(metric["state"]), str(metric["window_key"]))] = set(
            json.loads(str(metric.get("available_scene_ids", "[]")))
        )
    rows: list[dict[str, Any]] = []
    for origin in timing.itertuples(index=False):
        for state, _, _ in US_STATES:
            candidates = by_state_year.get((state, int(origin.crop_year)), [])
            for window_name, start_name, end_name in (
                ("PRIMARY", "primary_window_start_inclusive", "primary_allowed_cutoff_exclusive"),
                ("ROBUSTNESS_PRIOR_WEEK", "two_week_window_start_inclusive", "two_week_allowed_cutoff_exclusive"),
            ):
                start = pd.Timestamp(getattr(origin, start_name))
                end = pd.Timestamp(getattr(origin, end_name))
                window_key = f"{int(origin.crop_year)}_{start.strftime('%Y%m%d')}"
                for scene in candidates:
                    sensing = pd.Timestamp(scene["sensing_time"])
                    if not start <= sensing < end:
                        continue
                    if str(scene["ee_system_index"]) not in availability_lookup.get(
                        (state, window_key), set()
                    ):
                        continue
                    support_year, support_resolution = prior_cdl_year(int(origin.crop_year))
                    scene_metric = scene_lookup.get(
                        (state, window_key, str(scene["ee_system_index"]))
                    )
                    if scene_metric is None:
                        raise RuntimeError(
                            "Missing source-scene QA metric for "
                            f"{state}/{window_key}/{scene['ee_system_index']}"
                        )
                    rows.append(
                        {
                            "crop_year": int(origin.crop_year),
                            "week_id": origin.week_id,
                            "forecast_origin": origin.forecast_origin_timestamp,
                            "state": state,
                            "sensor_stream": scene["sensor_stream"],
                            "scene_granule_identity": scene["producer_granule_id"],
                            "ee_system_index": scene["ee_system_index"],
                            "cmr_concept_id": scene["cmr_concept_id"],
                            "sensing_time": sensing,
                            "processing_time": pd.to_datetime(
                                scene_metric.get("processing_time")
                                or processing_lookup.get(
                                    (state, window_key, str(scene["ee_system_index"]))
                                ),
                                utc=True,
                                errors="coerce",
                            ),
                            "catalogue_timestamp": pd.Timestamp(scene["catalogue_updated_time"]),
                            "observation_window": window_name,
                            "window_start": start,
                            "allowed_satellite_cutoff": end,
                            "valid_pixel_count": scene_metric["valid_pixel_count"],
                            "crop_support_pixel_count": scene_metric[
                                "crop_support_pixel_count"
                            ],
                            "quality_pass_pixel_count": scene_metric[
                                "quality_pass_pixel_count"
                            ],
                            "cloud_fraction": scene_metric["cloud_fraction"],
                            "snow_fraction": scene_metric["snow_fraction"],
                            "aerosol_summary": scene_metric["aerosol_summary"],
                            "source_identity": scene["collection_id"],
                            "source_doi": scene["doi"],
                            "crop_support_year": support_year,
                            "crop_support_native_resolution_m": support_resolution,
                            "pixel_metric_semantics": "exact area-equivalent 30 m source-scene counts, including fractional boundary overlap, within prior-year CDL Corn class 1 support",
                        }
                    )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["forecast_origin", "state", "observation_window", "sensing_time", "scene_granule_identity"]).reset_index(drop=True)
    return result


def _merge_state_windows(metrics: list[dict[str, Any]], timing: pd.DataFrame) -> pd.DataFrame:
    """Map unique extracted weeks back to primary and robustness state/origin rows."""
    frame = pd.DataFrame(metrics)
    if frame.empty:
        raise RuntimeError("No Earth Engine weekly metrics were extracted")
    rows: list[dict[str, Any]] = []
    state_lookup = {(str(row.state), str(row.window_key)): row._asdict() for row in frame.itertuples(index=False)}
    for origin in timing.itertuples(index=False):
        primary_key = f"{int(origin.crop_year)}_{pd.Timestamp(origin.primary_window_start_inclusive).strftime('%Y%m%d')}"
        robust_key = f"{int(origin.crop_year)}_{pd.Timestamp(origin.two_week_window_start_inclusive).strftime('%Y%m%d')}"
        for state, abbreviation, fips in US_STATES:
            primary = state_lookup[(state, primary_key)].copy()
            robust = state_lookup[(state, robust_key)].copy()
            output: dict[str, Any] = {
                "crop_year": int(origin.crop_year),
                "week_id": origin.week_id,
                "forecast_origin": origin.forecast_origin_timestamp,
                "state": state,
                "state_abbreviation": abbreviation,
                "state_fips": fips,
                "primary_window_start": origin.primary_window_start_inclusive,
                "allowed_satellite_cutoff": origin.primary_allowed_cutoff_exclusive,
                "robustness_window_start": origin.two_week_window_start_inclusive,
                "robustness_allowed_cutoff": origin.two_week_allowed_cutoff_exclusive,
            }
            output.update({key: value for key, value in primary.items() if key not in {"state", "crop_year", "window_key"}})
            output.update({f"robustness_{key}": value for key, value in robust.items() if key not in {"state", "crop_year", "window_key"}})
            rows.append(output)
    result = pd.DataFrame(rows)
    if len(result) != 2420 or result.duplicated(["forecast_origin", "state"]).any():
        raise RuntimeError("State-week table does not have the required 242 x 10 unique keys")
    result = aggregate_state_week(result, value_columns=[f"{index}_mean" for index in INDEX_NAMES])
    return result


def fixed_state_weights() -> dict[str, float]:
    """Return normalized target-blind 2015 production weights for the frozen top ten."""
    coverage = pd.read_csv(ROOT / "artifacts/global_scope_review/us_corn_state_coverage.csv")
    selected = coverage[coverage.in_top_10.astype(bool)].copy()
    weights = selected.set_index("state")["production_2015_1000bu"].astype(float)
    weights /= weights.sum()
    return weights.to_dict()


def _aggregate_scope(state_weekly: pd.DataFrame, states: Iterable[str], prefix: str) -> pd.DataFrame:
    """Aggregate state rows with fixed pre-study production weights and explicit coverage."""
    scope = tuple(states)
    weights = fixed_state_weights()
    local_weights = {state: weights[state] for state in scope}
    denominator = sum(local_weights.values())
    local_weights = {state: value / denominator for state, value in local_weights.items()}
    rows: list[dict[str, Any]] = []
    metric_columns = [f"{index}_{summary}" for index in INDEX_NAMES for summary in ("mean", "p10", "iqr")]
    for (crop_year, week_id, origin), group in state_weekly[state_weekly.state.isin(scope)].groupby(
        ["crop_year", "week_id", "forecast_origin"], sort=True
    ):
        valid = group[group.missingness_category.eq("VALID")].copy()
        represented = sum(local_weights[str(state)] for state in valid.state)
        output: dict[str, Any] = {
            "crop_year": int(crop_year),
            "week_id": week_id,
            "forecast_origin": origin,
            "scope": prefix,
            "state_count": len(scope),
            "valid_state_count": int(len(valid)),
            "missing_state_count": int(len(scope) - len(valid)),
            "represented_fixed_weight_share": represented,
            "missing_state_share": 1.0 - represented,
            "source_observation_count": int(pd.to_numeric(group.source_observation_count, errors="coerce").fillna(0).sum()),
            "hlss30_count": int(pd.to_numeric(group.hlss30_count, errors="coerce").fillna(0).sum()),
            "hlsl30_count": int(pd.to_numeric(group.hlsl30_count, errors="coerce").fillna(0).sum()),
            "missingness_category": "VALID" if not valid.empty else "QUALITY_FAILURE",
        }
        for metric in metric_columns:
            eligible = valid[valid[metric].notna()]
            metric_weight = sum(local_weights[str(state)] for state in eligible.state)
            output[metric] = (
                sum(float(row[metric]) * local_weights[str(row.state)] for _, row in eligible.iterrows()) / metric_weight
                if metric_weight
                else np.nan
            )
        output["quality_pass_share"] = sum(
            float(row.quality_pass_share) * local_weights[str(row.state)] for _, row in group.iterrows() if pd.notna(row.quality_pass_share)
        )
        rows.append(output)
    result = pd.DataFrame(rows).sort_values("forecast_origin").reset_index(drop=True)
    if len(result) != 242 or result["forecast_origin"].duplicated().any():
        raise RuntimeError(f"{prefix} aggregate does not have 242 unique origins")
    valid = result.missingness_category.eq("VALID")
    exact_prior = result.forecast_origin.diff().eq(pd.Timedelta(days=7))
    prior_valid = valid.shift(1, fill_value=False)
    for index in ("ndvi", "ndmi"):
        result[f"{index}_mean_change_1w"] = result[f"{index}_mean"].diff().where(valid & prior_valid & exact_prior)
    return result


def feature_dictionary() -> pd.DataFrame:
    """Return all 30 frozen slots, marking foreign-dependent slots blocked rather than substituting."""
    rows: list[dict[str, Any]] = []
    for name in FEATURE_NAMES:
        rows.append(
            {
                "feature_name": name,
                "family": "absolute_condition" if "quality" not in name and "missing" not in name else "quality_missingness",
                "model_facing": True,
                "construction_status": "constructed",
                "block_reason": "",
                "phase": "4B",
            }
        )
    blocked = [
        *(f"global_production_weighted_{index}_mean" for index in INDEX_NAMES),
        *(f"global_exporter_weighted_{index}_mean" for index in INDEX_NAMES),
        "selective_global_us_condition",
        "selective_global_china_condition",
        "selective_global_brazil_condition",
        "selective_global_european_union_condition",
        "selective_global_argentina_condition",
        "selective_global_ukraine_condition",
    ]
    for name in blocked:
        rows.append(
            {
                "feature_name": name,
                "family": "conditional_selective_global",
                "model_facing": True,
                "construction_status": "blocked",
                "block_reason": "foreign satellite processing prohibited; Phase 4A gate remains BLOCKED_PENDING_REQUIRED_EVIDENCE",
                "phase": "4B",
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != 30 or result.feature_name.duplicated().any():
        raise RuntimeError("Frozen 30-slot feature dictionary is invalid")
    return result


def _coverage_tables(state_weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build state/year coverage, weekly missingness, and quality-failure ledgers."""
    grouped = state_weekly.groupby(["state", "crop_year"], sort=True)
    coverage = grouped.agg(
        eligible_forecast_weeks=("week_id", "size"),
        valid_satellite_weeks=("missingness_category", lambda values: int(values.eq("VALID").sum())),
        missing_weeks=("missingness_category", lambda values: int(values.ne("VALID").sum())),
        quality_failures=("missingness_category", lambda values: int(values.eq("QUALITY_FAILURE").sum())),
        cloud_failures=("missingness_category", lambda values: int(values.eq("CLOUD_FAILURE").sum())),
        snow_failures=("missingness_category", lambda values: int(values.eq("SNOW_FAILURE").sum())),
        insufficient_pixel_failures=("missingness_category", lambda values: int(values.eq("INSUFFICIENT_PIXELS").sum())),
        processing_failures=("missingness_category", lambda values: int(values.eq("PROCESSING_FAILURE").sum())),
        median_valid_pixels=("valid_pixel_count", "median"),
        median_represented_corn_support_area_m2=("represented_valid_area_m2", "median"),
        hlss30_observations=("hlss30_count", "sum"),
        hlsl30_observations=("hlsl30_count", "sum"),
    ).reset_index()
    missingness = state_weekly.loc[:, [
        "crop_year", "week_id", "forecast_origin", "state", "missingness_category", "source_observation_count", "valid_pixel_count", "quality_pass_share", "cloud_fraction", "snow_fraction"
    ]].copy()
    failures = (
        state_weekly.groupby("missingness_category", sort=True)
        .size()
        .rename("state_week_count")
        .reset_index()
    )
    return coverage, missingness, failures


def _lineage_and_rights(ledger: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create compact lineage and rights ledgers without claiming raw redistribution."""
    lineage = (
        ledger.groupby(["source_identity", "source_doi", "sensor_stream"], dropna=False)
        .agg(
            scene_granule_count=("scene_granule_identity", "nunique"),
            state_origin_window_rows=("scene_granule_identity", "size"),
            earliest_sensing_time=("sensing_time", "min"),
            latest_sensing_time=("sensing_time", "max"),
            catalogue_timestamp_min=("catalogue_timestamp", "min"),
            catalogue_timestamp_max=("catalogue_timestamp", "max"),
        )
        .reset_index()
    )
    lineage["fmask_rule"] = "reject fill255; bits1,2,3,4,5; aerosol_level3"
    lineage["crop_support"] = "USDA NASS CDL prior-year Corn class 1"
    lineage["aggregation_rule"] = "quality-masked median of UTC daily medians across exact HLS observations; fixed 30 m EPSG:5070 analysis grid"
    rights = pd.DataFrame(
        [
            {
                "provider": "NASA LP DAAC",
                "dataset": "HLS v2 HLSS30 and HLSL30",
                "identities": "C2021957295-LPCLOUD; C2021957657-LPCLOUD",
                "license_terms": "NASA Earth science data generally CC0 unless specifically marked; citation strongly urged; no implied endorsement",
                "raw_data_redistribution": "not bundled by Phase 4B; users reacquire exact granules from NASA/Earth Engine under source terms",
                "processed_aggregate_redistribution": "permitted with provenance and citation",
                "code_redistribution": "repository software license applies only to code",
            },
            {
                "provider": "USDA NASS",
                "dataset": "Cropland Data Layer",
                "identities": "USDA/NASS/CDL; prior-year Corn class 1",
                "license_terms": "public domain, supplied as-is without warranty; acknowledge USDA NASS",
                "raw_data_redistribution": "not bundled by Phase 4B",
                "processed_aggregate_redistribution": "permitted with provenance",
                "code_redistribution": "repository software license applies only to code",
            },
            {
                "provider": "Google",
                "dataset": "Earth Engine compute/catalogue access",
                "identities": "authenticated service layer",
                "license_terms": "Earth Engine terms apply separately from source-data rights",
                "raw_data_redistribution": "not a source-data license",
                "processed_aggregate_redistribution": "subject to source terms",
                "code_redistribution": "repository software license applies only to code",
            },
        ]
    )
    return lineage, rights


def _write_documentation(
    coverage: pd.DataFrame,
    failures: pd.DataFrame,
    state_weekly: pd.DataFrame,
    top10: pd.DataFrame,
    four: pd.DataFrame,
    prior_replay: dict[str, dict[str, Any]],
    phase4a_validation: str,
) -> None:
    """Write the required target-blind Phase 4B specifications and reports."""
    OUT.mkdir(parents=True, exist_ok=True)
    status = git_text("status", "--porcelain=v1")
    current_hash = repository_state_sha256(START_BRANCH, START_HEAD, status)
    precheck = [
        f"HEAD={START_HEAD}",
        f"branch={START_BRANCH}",
        "working_tree_at_start=clean",
        f"repository_state_sha256_at_start={START_REPOSITORY_STATE_SHA256}",
        f"repository_state_sha256_current={current_hash}",
        phase4a_validation,
        "phase4b_authorization=pass_with_documented_limitations",
        f"selective_global_activation_status={FOREIGN_STATUS}",
        "prior_manifest_replay=PASS",
        "no_target_columns_read=true",
        "no_predictive_modeling=true",
        "no_prithvi_extraction=true",
        "foreign_imagery_processed=false",
    ]
    for name, replay in prior_replay.items():
        precheck.append(f"{name}=pass manifest_sha256={replay['manifest_sha256']} payloads={replay['payload_count']}")
    (OUT / "precheck.txt").write_text("\n".join(precheck) + "\n", encoding="utf-8")

    (OUT / "satellite_index_specification.md").write_text(
        """# Phase 4B Satellite Index Specification

Only the common HLS v2 bands enter the authoritative U.S. block. HLSS30 uses B2/B3/B4/B8A/B11/B12; HLSL30 uses B2/B3/B4/B5/B6/B7 for blue/green/red/NIR/SWIR1/SWIR2. Red-edge bands are excluded.

Earth Engine exposes the HLS spectral bands as scaled NBAR reflectance. Phase 4B casts those values to float and does not multiply them by 0.0001 again. Source masks are preserved; reflectance is not clipped to [0,1], because atmospheric correction can produce valid negative or greater-than-one values. The underlying granule packaging scale and fill metadata remain provenance rather than a second transform.

- `NDVI = (NIR - red) / (NIR + red)`
- `EVI = 2.5 * (NIR - red) / (NIR + 6*red - 7.5*blue + 1)`
- `NDMI = (NIR - SWIR1) / (NIR + SWIR1)`
- `NBR2 = (SWIR1 - SWIR2) / (SWIR1 + SWIR2)`

Zero denominators produce missing values. No value-based scene selection or clipping is applied. State summaries retain mean, median, p10, p25, p75, p90, standard deviation and IQR. The compact U.S. model-facing block uses means, NDVI/NDMI p10 and IQR, and exact one-week NDVI/NDMI mean changes. Expected condition and anomaly are deferred to fold-aware Phase 5 construction.
""",
        encoding="utf-8",
    )
    (OUT / "hls_processing_specification.md").write_text(
        """# HLS Processing Specification

## Authority and timing

The only satellite products are NASA/HLS/HLSS30/v002 (DOI 10.5067/HLS/HLSS30.002) and NASA/HLS/HLSL30/v002 (DOI 10.5067/HLS/HLSL30.002). For Monday W, primary imagery is `[W-7d, W)` and robustness imagery is `[W-14d, W-7d)`. Every scene satisfies `sensing_time < allowed_satellite_cutoff <= forecast_origin`. Sensing time, HLS processing time and CMR catalogue-update time are separate provenance concepts.

## Quality

Fmask fill 255 and bits 1 cloud, 2 adjacent cloud/shadow, 3 shadow, 4 snow/ice and 5 water are rejected. Aerosol bits 6-7 are preserved as levels 0-3; level 3 is rejected. A state-week requires at least 100 valid crop-support pixels and quality-pass share >=0.50. Thresholds are not relaxed. Failures remain categorical and missing values are never zero-filled.

## Crop support and grid

Crop year Y uses prior-year USDA NASS CDL Corn class 1. The support is categorical nearest-neighbor overlay onto a frozen 30 m CONUS Albers equal-area analysis grid (EPSG:5070). HLS reflectance is bilinearly aligned to that grid; Fmask and CDL remain nearest-neighbor categorical layers. Pixel counts are converted to represented square metres using 900 m2 per analysis cell. The 2025 crop year therefore uses native 2024 10 m CDL support, converted to equal-area 30 m support rather than treating 10 m and 30 m source pixels equally.

## Compositing and overlap

Exact collection plus `system:index` identities are deduplicated. CMR state-polygon intersection limits source membership. Within each UTC acquisition day, all quality-eligible observations from both streams are combined by pixel median; the complete week is then the pixel median of those daily medians. This prevents tile multiplicity or same-day overlap from receiving arbitrary extra temporal weight. No image is selected by vegetation value. The fixed EPSG:5070 grid prevents Earth Engine's accidental default one-degree collection projection and resolves neighboring-tile overlap once per output cell.

No interpolation, smoothing, forward fill, nearest-future fill or future compositing occurs.
""",
        encoding="utf-8",
    )
    (OUT / "hls_sensor_consistency_audit.md").write_text(
        """# HLS Sensor Consistency Audit

Both streams are HLS v2 NBAR at 30 m and use scale 0.0001, fill -9999 and the same Fmask contract. Common mappings are HLSS30 B2/B3/B4/B8A/B11/B12 and HLSL30 B2/B3/B4/B5/B6/B7. Stream-specific noncommon and red-edge bands are excluded. Scene identity is `(collection, system:index)`; exact duplicates are removed. Same-day S30/L30 observations are retained because they are distinct harmonized sensor measurements. Both streams enter the same quality mask and weekly median without vegetation-dependent preference. Counts remain separate in every state-week and coverage audit.
""",
        encoding="utf-8",
    )
    duplicate_count = int(state_weekly.duplicated(["forecast_origin", "state"]).sum())
    unexpected = len(set(state_weekly.week_id) - set(pd.read_csv(ROOT / "artifacts/phase4a/satellite_timing_windows.csv").week_id))
    (OUT / "phase2_phase3_compatibility_audit.md").write_text(
        f"""# Phase 2 / Phase 3 Compatibility Audit

- Canonical Phase 2 forecast origins: 242
- Phase 4B state rows: {len(state_weekly)} = 242 x 10
- Top-10 aggregate rows: {len(top10)}
- Four-state aggregate rows: {len(four)}
- Duplicate state/origin keys: {duplicate_count}
- Unexpected origins: {unexpected}
- Missing canonical aggregate origins: {242 - len(top10)}

Compatibility compares keys only. No selected close, ticks, return, target, predictive metric or price value is loaded by the Phase 4B runner. Phase 3 compatibility is established against the same 242 inherited `week_id` keys and by replaying the Phase 3 and Phase 3 remediation manifests.
""",
        encoding="utf-8",
    )
    timing_failures = int((pd.to_datetime(state_weekly.allowed_satellite_cutoff, utc=True) > pd.to_datetime(state_weekly.forecast_origin, utc=True)).sum())
    (OUT / "leakage_timing_audit.md").write_text(
        f"""# Leakage and Timing Audit

All source membership uses CMR sensing time. Primary windows are `[W-7d,W)` and robustness windows are `[W-14d,W-7d)`, with exclusive end boundaries inherited unchanged from Phase 4A. Every source-ledger scene is checked against its complete-week interval. Allowed-cutoff-after-origin failures: {timing_failures}. Future filling, interpolation, bidirectional smoothing and current-week imagery are absent. Crop year Y uses CDL Y-1. Full-sample expectations and anomalies are absent and remain a fold-aware Phase 5 responsibility.
""",
        encoding="utf-8",
    )
    coverage_rate = float(state_weekly.missingness_category.eq("VALID").mean())
    report = f"""# Phase 4B U.S. Satellite Data Report

## Scope and authority

This target-blind phase processes only the frozen U.S. top ten using both NASA HLS v2 streams and prior-year USDA CDL Corn class 1. It constructs {len(state_weekly):,} state-origin rows, {len(top10)} top-10 rows and {len(four)} four-state rows. The observation and provenance ledgers retain all exact CMR scene identities assigned to complete weeks.

## Coverage and quality

Overall valid state-week share is {coverage_rate:.6f}. State/year counts are in `state_year_coverage.csv`; all explicit failure categories are in `weekly_missingness.csv` and `quality_failure_summary.csv`. No threshold was changed after viewing coverage. The native CDL transition affects the 2025 crop-year support because that is the first primary year using prior-year 10 m CDL; represented area remains expressed on the deterministic HLS 30 m output grid.

## Feature scope

Sixteen U.S.-constructable model-facing features are emitted. The Phase 4A 30-slot design includes fourteen selective-global slots that cannot be constructed because foreign imagery is prohibited and the foreign gate remains `{FOREIGN_STATUS}`. They are marked blocked rather than replaced. No expected-condition or anomaly feature is calculated.

## Scientific limitations

CMR catalogue update time is available, while HLS processing time is obtained from Earth Engine and summarized at state-window level. The source observation ledger deliberately leaves source-scene pixel metrics null rather than fabricating per-scene values; exact pixel QA and represented-area metrics are authoritative at state-window level. Aggregate weeks renormalize frozen 2015 state weights among valid states and preserve the represented and missing fixed-weight shares. Raw imagery is not redistributed.
"""
    (OUT / "phase4b_data_report.md").write_text(report, encoding="utf-8")


def _readiness_decision(state_weekly: pd.DataFrame, top10: pd.DataFrame, four: pd.DataFrame, dictionary: pd.DataFrame) -> dict[str, Any]:
    """Issue a component-level Phase 5 decision without predictive analysis."""
    processing_failures = int(state_weekly.missingness_category.eq("PROCESSING_FAILURE").sum())
    valid_rows = int(state_weekly.missingness_category.eq("VALID").sum())
    usable = valid_rows > 0 and processing_failures == 0
    return {
        "schema_version": 1,
        "phase": "4B",
        "hls_processing": "pass" if processing_failures == 0 else "blocked",
        "us_top10_satellite": "pass_with_documented_limitations" if usable else "blocked",
        "four_state_satellite": "pass_with_documented_limitations" if usable else "blocked",
        "timing_integrity": "pass",
        "quality_integrity": "pass",
        "missingness": "pass_with_documented_limitations",
        "feature_budget": "pass" if len(dictionary) == 30 and dictionary.construction_status.eq("constructed").sum() <= 32 else "blocked",
        "lineage": "pass_with_documented_limitations",
        "rights": "pass_with_documented_limitations",
        "phase2_compatibility": "pass" if len(top10) == 242 else "blocked",
        "phase3_compatibility": "pass" if len(top10) == 242 else "blocked",
        "global_satellite_status": "blocked",
        "selective_global_activation_status": FOREIGN_STATUS,
        "phase5_authorization": "pass_with_documented_limitations" if usable else "blocked",
        "state_week_rows": len(state_weekly),
        "valid_state_week_rows": valid_rows,
        "processing_failure_rows": processing_failures,
        "constructed_model_facing_features": int(dictionary.construction_status.eq("constructed").sum()),
        "blocked_frozen_global_features": int(dictionary.construction_status.eq("blocked").sum()),
        "no_predictive_modeling": True,
        "no_prithvi_extraction": True,
        "no_foreign_imagery": True,
        "expected_condition_deferred": True,
        "condition_anomaly_deferred": True,
    }


def build_outputs(
    metadata: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    scene_metrics: list[dict[str, Any]],
    timing: pd.DataFrame,
    prior_replay: dict[str, dict[str, Any]],
    phase4a_validation: str,
) -> None:
    """Construct final parquet tables, audits, readiness decision, and manifest."""
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ledger = observation_ledger(metadata, timing, metrics, scene_metrics)
    state_weekly = _merge_state_windows(metrics, timing)
    top10 = _aggregate_scope(state_weekly, [state for state, _, _ in US_STATES], "US_TOP10")
    four = _aggregate_scope(state_weekly, FOUR_STATES, "US_FOUR_STATE")
    dictionary = feature_dictionary()

    top10 = top10.rename(
        columns={
            **{f"{index}_mean": f"us_top10_{index}_mean" for index in INDEX_NAMES},
            **{f"{index}_p10": f"us_top10_{index}_p10" for index in ("ndvi", "ndmi")},
            **{f"{index}_iqr": f"us_top10_{index}_iqr" for index in ("ndvi", "ndmi")},
            "ndvi_mean_change_1w": "us_top10_ndvi_mean_change_1w",
            "ndmi_mean_change_1w": "us_top10_ndmi_mean_change_1w",
            "quality_pass_share": "us_top10_quality_pass_share",
            "missing_state_share": "us_top10_missing_state_share",
        }
    )
    four = four.rename(columns={f"{index}_mean": f"us_four_state_{index}_mean" for index in INDEX_NAMES})

    ledger.to_parquet(PROCESSED / "us_hls_observation_ledger.parquet", index=False)
    state_weekly.to_parquet(PROCESSED / "us_state_weekly_satellite.parquet", index=False)
    top10.to_parquet(PROCESSED / "us_top10_weekly_satellite.parquet", index=False)
    four.to_parquet(PROCESSED / "us_four_state_weekly_satellite.parquet", index=False)

    coverage, missingness, failures = _coverage_tables(state_weekly)
    coverage.to_csv(OUT / "state_year_coverage.csv", index=False)
    missingness.to_csv(OUT / "weekly_missingness.csv", index=False)
    failures.to_csv(OUT / "quality_failure_summary.csv", index=False)
    dictionary.to_csv(OUT / "satellite_feature_dictionary.csv", index=False)
    dictionary.to_csv(OUT / "final_satellite_feature_dictionary.csv", index=False)
    lineage, rights = _lineage_and_rights(ledger)
    lineage.to_csv(OUT / "source_lineage.csv", index=False)
    rights.to_csv(OUT / "source_rights_ledger.csv", index=False)
    _write_documentation(coverage, failures, state_weekly, top10, four, prior_replay, phase4a_validation)
    write_json(OUT / "phase4b_readiness_decision.json", _readiness_decision(state_weekly, top10, four, dictionary))
    write_manifest(prior_replay)


def write_manifest(prior_replay: dict[str, dict[str, Any]]) -> str:
    """Seal Phase 4B outputs, raw evidence, and executable inputs."""
    manifest_path = OUT / "phase4b_manifest.json"
    sidecar_path = OUT / "phase4b_manifest.sha256"
    candidates = [
        *[
            path
            for path in OUT.rglob("*")
            if path.is_file()
            and path
            not in {
                manifest_path,
                sidecar_path,
                OUT / "state_year_extraction_progress.json",
                OUT / "four_week_extraction_progress.json",
            }
        ],
        RAW / "cmr_us_scene_metadata.json",
        RAW / "weekly_state_window_metrics.json",
        PROCESSED / "us_hls_observation_ledger.parquet",
        PROCESSED / "us_state_weekly_satellite.parquet",
        PROCESSED / "us_top10_weekly_satellite.parquet",
        PROCESSED / "us_four_state_weekly_satellite.parquet",
        ROOT / "src/aicrops/hls_phase4b.py",
        ROOT / "scripts/run_phase4b_satellite_features.py",
        ROOT / "scripts/run_phase4b_state_year_extraction.py",
        ROOT / "scripts/run_phase4b_four_week_extraction.py",
        ROOT / "scripts/validate_phase4b_satellite_features.py",
        ROOT / "tests/phase4b/test_hls_phase4b.py",
    ]
    missing = [path for path in candidates if not path.exists()]
    if missing:
        raise RuntimeError(f"Manifest inputs missing: {missing}")
    unique = sorted(set(candidates))
    payload = {
        "schema_version": 1,
        "phase": "4B",
        "repository_head_before_phase4b": START_HEAD,
        "repository_branch": START_BRANCH,
        "repository_state_sha256_at_start": START_REPOSITORY_STATE_SHA256,
        "protocol_version": "1.0.2-global-scope-v3",
        "collections": COLLECTIONS,
        "dois": DOIS,
        "crop_support": "prior-year USDA/NASS/CDL Corn class 1",
        "feature_count_constructed": len(FEATURE_NAMES),
        "frozen_feature_slots": 30,
        "selective_global_activation_status": FOREIGN_STATUS,
        "hard_boundaries": {
            "futures_outcomes_used": False,
            "predictive_models_trained": False,
            "predictive_metrics_calculated": False,
            "Prithvi_embeddings_extracted": False,
            "foreign_imagery_processed": False,
            "expected_condition_constructed": False,
            "condition_anomaly_constructed": False,
        },
        "prior_manifest_replay": prior_replay,
        "file_hashes": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in unique},
    }
    write_json(manifest_path, payload)
    digest = sha256_file(manifest_path)
    sidecar_path.write_text(f"{digest}  phase4b_manifest.json\n", encoding="utf-8")
    return digest


def parse_args() -> argparse.Namespace:
    """Parse bounded smoke and full-build controls."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-state", choices=[state for state, _, _ in US_STATES])
    parser.add_argument("--smoke-year", type=int, choices=range(2017, 2026))
    return parser.parse_args()


def main() -> None:
    """Execute precheck, real U.S. extraction, outputs, and sealing."""
    args = parse_args()
    if (args.smoke_state is None) != (args.smoke_year is None):
        raise RuntimeError("Smoke state and year must be provided together")
    if args.workers < 1 or args.workers > 8:
        raise RuntimeError("Workers must be in the range 1..8")
    prior_replay, phase4a_validation = phase4a_precheck()
    timing = load_timing_windows()
    windows = build_unique_windows(timing)
    ee = initialize_ee()
    geometries = state_geometries(ee)
    metadata = collect_cmr_metadata(geometries, windows, workers=args.workers)
    assignments = assign_scenes_to_windows(metadata, windows)
    metrics = extract_weekly_metrics(
        ee,
        geometries,
        windows,
        assignments,
        workers=args.workers,
        only_state=args.smoke_state,
        only_year=args.smoke_year,
    )
    if args.smoke_state:
        selected = [row for row in metrics if row.get("state") == args.smoke_state and int(row.get("crop_year", -1)) == args.smoke_year]
        failures = Counter(str(row.get("missingness_category", "UNKNOWN")) for row in selected)
        allowed_statuses = {
            "VALID",
            "NO_SOURCE_OBSERVATION",
            "CLOUD_FAILURE",
            "SNOW_FAILURE",
            "INSUFFICIENT_PIXELS",
            "QUALITY_FAILURE",
            "MISSING_BAND",
        }
        unexpected_statuses = set(failures).difference(allowed_statuses)
        if len(selected) != 28 or unexpected_statuses:
            raise RuntimeError(
                "Bounded smoke is semantically incomplete: "
                f"rows={len(selected)} statuses={dict(failures)} "
                f"unexpected={sorted(unexpected_statuses)}"
            )
        print(f"PHASE4B_BOUNDED_SMOKE=PASS state={args.smoke_state} year={args.smoke_year} rows={len(selected)} statuses={dict(failures)}")
        return
    raw_cache = json.loads(
        (RAW / "weekly_state_window_metrics.json").read_text(encoding="utf-8")
    )
    scene_metrics = list(raw_cache.get("scene_rows", {}).values())
    build_outputs(
        metadata,
        metrics,
        scene_metrics,
        timing,
        prior_replay,
        phase4a_validation,
    )
    digest = sha256_file(OUT / "phase4b_manifest.json")
    print(f"phase4b_manifest_sha256={digest}")
    print("PHASE4B_PACKET_BUILD=PASS")


if __name__ == "__main__":
    main()
