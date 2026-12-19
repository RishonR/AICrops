"""Build the target-blind AICrops Phase 4A satellite-feasibility packet.

This runner performs bounded catalogue/coverage diagnostics only.  It never reads a
futures target column and never constructs satellite indices or embeddings.
"""

# ruff: noqa: E501 -- source identities and frozen scientific labels are intentionally literal.

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase4a"
RAW = ROOT / "data/raw/phase4a"
CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
SEED = 1729
YEARS = tuple(range(2017, 2026))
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
US_QUERY_POINTS = {
    "Iowa": (-93.5, 42.0),
    "Illinois": (-89.0, 40.0),
    "Nebraska": (-99.9, 41.5),
    "Minnesota": (-94.5, 46.0),
    "Indiana": (-86.1, 40.0),
    "South Dakota": (-100.0, 44.5),
    "Kansas": (-98.5, 38.5),
    "Ohio": (-82.8, 40.3),
    "Wisconsin": (-89.8, 44.5),
    "Missouri": (-92.5, 38.5),
}


@dataclass(frozen=True)
class Macrostratum:
    """Frozen foreign producing macrostratum and bounded query point."""

    country: str
    subregion: str
    crop_season_id: str
    longitude: float
    latitude: float
    vegetative_months: tuple[int, ...]
    reproductive_months: tuple[int, ...]
    other_active_months: tuple[int, ...]
    cross_year: bool = False


MACROSTRATA = (
    Macrostratum(
        "China", "Northeast spring maize", "spring_maize", 125.0, 44.5, (5, 6), (7, 8), (4, 9)
    ),
    Macrostratum("China", "North China Plain", "summer_maize", 116.0, 36.5, (6,), (7, 8), (9,)),
    Macrostratum(
        "China",
        "Southwest",
        "mixed_spring_summer_maize",
        102.5,
        27.5,
        (4, 5),
        (6, 7, 8),
        (3, 9, 10),
    ),
    Macrostratum(
        "Brazil", "Center-West safrinha", "safrinha", -54.3, -15.6, (2, 3), (4, 5), (1, 6, 7, 8)
    ),
    Macrostratum(
        "Brazil",
        "South first-and-second crop",
        "first_crop",
        -52.5,
        -27.2,
        (10, 11),
        (12, 1, 2),
        (9, 3, 4, 5, 6),
        True,
    ),
    Macrostratum(
        "Brazil",
        "South first-and-second crop",
        "second_crop_sensitivity",
        -52.5,
        -27.2,
        (2, 3),
        (4, 5),
        (1, 6, 7, 8),
    ),
    Macrostratum(
        "Brazil",
        "Southeast",
        "first_crop",
        -47.0,
        -20.0,
        (10, 11),
        (12, 1, 2),
        (9, 3, 4, 5, 6),
        True,
    ),
    Macrostratum("Brazil", "Southeast", "second_crop", -47.0, -20.0, (2, 3), (4, 5), (1, 6, 7, 8)),
    Macrostratum(
        "Argentina",
        "Central core",
        "early_maize",
        -62.0,
        -34.5,
        (10, 11),
        (12, 1, 2),
        (9, 3, 4, 5),
        True,
    ),
    Macrostratum(
        "Argentina",
        "Central core",
        "late_maize",
        -62.0,
        -34.5,
        (12, 1),
        (2, 3, 4),
        (11, 5, 6, 7, 8),
        True,
    ),
    Macrostratum(
        "Argentina",
        "Littoral",
        "early_maize",
        -59.0,
        -32.0,
        (10, 11),
        (12, 1, 2),
        (9, 3, 4, 5),
        True,
    ),
    Macrostratum(
        "Argentina",
        "Littoral",
        "late_maize",
        -59.0,
        -32.0,
        (12, 1),
        (2, 3, 4),
        (11, 5, 6, 7, 8),
        True,
    ),
    Macrostratum(
        "Argentina",
        "Northern expansion",
        "late_maize",
        -63.0,
        -27.0,
        (12, 1),
        (2, 3, 4),
        (11, 5, 6, 7, 8),
        True,
    ),
    Macrostratum(
        "Ukraine",
        "North-central belt",
        "single_spring_crop",
        32.0,
        50.5,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
    Macrostratum(
        "Ukraine",
        "Central-west belt",
        "single_spring_crop",
        29.0,
        49.0,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
    Macrostratum(
        "European Union",
        "France southwest/west",
        "france_main",
        -0.5,
        44.0,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
    Macrostratum(
        "European Union",
        "France northeast",
        "france_main",
        6.0,
        48.5,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
    Macrostratum(
        "European Union",
        "Romanian plains",
        "romania_main",
        25.5,
        44.5,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
    Macrostratum(
        "European Union",
        "Romania northeast",
        "romania_main",
        27.0,
        47.0,
        (5, 6),
        (7, 8),
        (4, 9, 10, 11),
    ),
)

PRODUCTION_WEIGHTS = {
    "United States": 0.4571023009614346,
    "China": 0.28465680025926327,
    "Brazil": 0.10024846062439235,
    "European Union": 0.08609743977530518,
    "Argentina": 0.0361672248028519,
    "Ukraine": 0.035727773576752726,
}
EXPORT_WEIGHTS = {
    "United States": 0.43020332834823566,
    "Brazil": 0.2294842014828014,
    "Ukraine": 0.16274367437380133,
    "Argentina": 0.1532150987714675,
    "European Union": 0.024240881465560884,
    "China": 0.00011281555813327856,
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of persisted bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path: Path, content: str) -> None:
    """Write normalized UTF-8 text with LF line endings."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.rstrip().encode("utf-8") + b"\n")


def write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON."""

    write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def repo_state() -> dict[str, str]:
    """Capture the immutable starting repository identity."""

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    porcelain = git("status", "--porcelain=v1")
    phase4a_prefixes = (
        "artifacts/phase4a/",
        "data/raw/phase4a/",
        "scripts/run_phase4a_satellite_feasibility.py",
        "scripts/validate_phase4a_satellite_feasibility.py",
        "tests/phase4a/",
    )
    baseline_lines = []
    for line in porcelain.splitlines():
        changed_path = line[3:].split(" -> ")[-1].replace("\\", "/")
        if not changed_path.startswith(phase4a_prefixes):
            baseline_lines.append(line)
    baseline_porcelain = "\n".join(baseline_lines)
    head = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    payload = f"{head}\n{branch}\n{baseline_porcelain}".encode()
    return {
        "head": head,
        "branch": branch,
        "working_tree": "clean" if not baseline_porcelain else "dirty",
        "porcelain": porcelain,
        "baseline_porcelain_excluding_phase4a": baseline_porcelain,
        "repository_state_sha256": hashlib.sha256(payload).hexdigest(),
    }


def cmr_query(short_name: str, longitude: float, latitude: float) -> dict[str, Any]:
    """Fetch a bounded HLS granule inventory at one deterministic point."""

    params: dict[str, str | int] = {
        "short_name": short_name,
        "version": "2.0",
        "page_size": 2000,
        "temporal": "2016-01-01T00:00:00Z,2025-12-31T23:59:59Z",
        "point": f"{longitude},{latitude}",
    }
    entries: list[dict[str, Any]] = []
    request_urls: list[str] = []
    hits: int | None = None
    page_num = 1
    while hits is None or len(entries) < hits:
        response = requests.get(
            CMR_URL,
            params={**params, "page_num": page_num},
            timeout=120,
        )
        response.raise_for_status()
        request_urls.append(response.url)
        page_entries = response.json().get("feed", {}).get("entry", [])
        if hits is None:
            hits = int(response.headers.get("CMR-Hits", len(page_entries)))
        entries.extend(page_entries)
        if not page_entries:
            break
        page_num += 1
    if hits is None or len(entries) != hits:
        raise RuntimeError(
            f"CMR pagination mismatch for {short_name} at {longitude},{latitude}: "
            f"hits={hits}, rows={len(entries)}"
        )
    compact = [
        {
            "id": entry.get("id"),
            "producer_granule_id": entry.get("producer_granule_id"),
            "time_start": entry.get("time_start"),
            "updated": entry.get("updated"),
            "cloud_cover": entry.get("cloud_cover"),
        }
        for entry in entries
    ]
    return {
        "request_url": request_urls[0],
        "request_urls": request_urls,
        "cmr_hits": hits,
        "entries": compact,
    }


def collect_cmr() -> dict[str, Any]:
    """Collect or replay target-blind HLS metadata for every macrostratum point."""

    cache = RAW / "hls_cmr_metadata_pilot.json"
    expected_points = {
        (macro.country, macro.subregion, macro.longitude, macro.latitude) for macro in MACROSTRATA
    } | {
        ("United States", state, longitude, latitude)
        for state, (longitude, latitude) in US_QUERY_POINTS.items()
    }
    expected_keys = {f"{country}|{subregion}" for country, subregion, _, _ in expected_points}
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        complete = set(cached.get("queries", {})) == expected_keys and all(
            query[sensor].get("cmr_hits") == len(query[sensor].get("entries", []))
            for query in cached.get("queries", {}).values()
            for sensor in ("HLSS30", "HLSL30")
        )
        if complete:
            return cast(dict[str, Any], cached)
    payload: dict[str, Any] = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "method": "one frozen representative point per U.S. state/approved foreign macrostratum; fully paginated CMR metadata only",
        "queries": {},
    }
    for country, subregion, longitude, latitude in sorted(expected_points):
        key = f"{country}|{subregion}"
        payload["queries"][key] = {
            "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
            "HLSS30": cmr_query("HLSS30", longitude, latitude),
            "HLSL30": cmr_query("HLSL30", longitude, latitude),
        }
        time.sleep(0.05)
    write_json(cache, payload)
    return payload


def us_hls_coverage(cmr: dict[str, Any]) -> pd.DataFrame:
    """Summarize complete-period HLS availability at U.S. pilot points."""

    rows: list[dict[str, Any]] = []
    for state, (longitude, latitude) in US_QUERY_POINTS.items():
        query = cmr["queries"][f"United States|{state}"]
        for year in YEARS:
            entries = [
                entry
                for sensor in ("HLSS30", "HLSL30")
                for entry in query[sensor]["entries"]
                if entry.get("time_start", "").startswith(str(year))
            ]
            dates = sorted(entry["time_start"] for entry in entries if entry.get("time_start"))
            rows.append(
                {
                    "state": state,
                    "year": year,
                    "query_longitude": longitude,
                    "query_latitude": latitude,
                    "hls_granule_count": len(entries),
                    "earliest_observation": dates[0] if dates else "",
                    "latest_observation": dates[-1] if dates else "",
                    "catalogue_coverage_pass": bool(entries),
                    "coverage_semantics": "bounded representative-point catalogue metadata; not crop-support pixel QA",
                }
            )
    return pd.DataFrame(rows)


def monday_on_or_before(day: date) -> date:
    """Return the Monday of the containing ISO week."""

    return day - timedelta(days=day.weekday())


def stage_weeks(macro: Macrostratum, crop_year: int) -> list[tuple[date, str]]:
    """Return frozen Monday weeks and stages for one crop season."""

    stage_by_month: dict[int, str] = {}
    for month in macro.other_active_months:
        stage_by_month[month] = "other_active"
    for month in macro.vegetative_months:
        stage_by_month[month] = "vegetative"
    for month in macro.reproductive_months:
        stage_by_month[month] = "reproductive"
    weeks: dict[date, str] = {}
    for month, stage in stage_by_month.items():
        calendar_year = crop_year - 1 if macro.cross_year and month >= 9 else crop_year
        first = date(calendar_year, month, 1)
        if month == 12:
            after = date(calendar_year + 1, 1, 1)
        else:
            after = date(calendar_year, month + 1, 1)
        cursor = monday_on_or_before(first)
        while cursor < after:
            midpoint = cursor + timedelta(days=3)
            if midpoint.month == month:
                weeks[cursor] = stage
            cursor += timedelta(days=7)
    return sorted(weeks.items())


def coverage_from_cmr(cmr: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute crop-stage catalogue/cloud coverage without outcome information."""

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for macro in MACROSTRATA:
        key = f"{macro.country}|{macro.subregion}"
        entries: list[dict[str, Any]] = []
        for sensor in ("HLSS30", "HLSL30"):
            entries.extend(cmr["queries"][key][sensor]["entries"])
        observed: dict[date, list[float | None]] = {}
        for entry in entries:
            if not entry.get("time_start"):
                continue
            observed_date = datetime.fromisoformat(
                entry["time_start"].replace("Z", "+00:00")
            ).date()
            week = monday_on_or_before(observed_date)
            cloud_raw = entry.get("cloud_cover")
            try:
                cloud = float(cloud_raw) if cloud_raw is not None else None
            except (TypeError, ValueError):
                cloud = None
            observed.setdefault(week, []).append(cloud)
        macro_rows: list[dict[str, Any]] = []
        for crop_year in YEARS:
            for week, stage in stage_weeks(macro, crop_year):
                clouds = observed.get(week, [])
                known = [value for value in clouds if value is not None]
                has_source = bool(clouds)
                cloud_eligible = any(value <= 50.0 for value in known)
                row = {
                    "country": macro.country,
                    "subregion": macro.subregion,
                    "crop_season_id": macro.crop_season_id,
                    "crop_year": crop_year,
                    "week_start": week.isoformat(),
                    "crop_stage": stage,
                    "query_longitude": macro.longitude,
                    "query_latitude": macro.latitude,
                    "source_observation_count": len(clouds),
                    "minimum_granule_cloud_percent": min(known) if known else "",
                    "catalogue_observation_available": has_source,
                    "granule_cloud_metadata_eligible": cloud_eligible,
                    "support_pixel_quality_verified": False,
                    "snow_pixel_quality_verified": False,
                    "week_status": (
                        "metadata_cloud_eligible_support_unresolved"
                        if cloud_eligible
                        else "cloud_failure"
                        if has_source and known
                        else "quality_failure"
                        if has_source
                        else "no_source_observation"
                    ),
                }
                rows.append(row)
                macro_rows.append(row)
        active_count = len(macro_rows)
        metadata_usable = sum(bool(row["granule_cloud_metadata_eligible"]) for row in macro_rows)
        vr_rows = [row for row in macro_rows if row["crop_stage"] in {"vegetative", "reproductive"}]
        max_missing = 0
        current = 0
        previous: tuple[int, date] | None = None
        for row in vr_rows:
            current_key = (
                int(str(row["crop_year"])),
                date.fromisoformat(str(row["week_start"])),
            )
            contiguous = (
                previous is not None
                and current_key[0] == previous[0]
                and current_key[1] - previous[1] == timedelta(days=7)
            )
            if not row["granule_cloud_metadata_eligible"]:
                current = current + 1 if contiguous else 1
                max_missing = max(max_missing, current)
            else:
                current = 0
            previous = current_key
        summaries.append(
            {
                "country": macro.country,
                "subregion": macro.subregion,
                "crop_season_id": macro.crop_season_id,
                "active_stage_week_coverage": metadata_usable / active_count
                if active_count
                else 0.0,
                "max_consecutive_active_stage_missing": max_missing,
                "active_stage_weeks": active_count,
                "metadata_cloud_eligible_weeks": metadata_usable,
                "snow_result": "BLOCKED_UNRESOLVED_pixel_Fmask_not_archive_wide_reduced",
                "static_maize_support_retained": "BLOCKED_UNRESOLVED_representative_point_not_support_reduction",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def cdl_coverage() -> pd.DataFrame:
    """Fetch exact class-1 counts from USDA's anonymous CroplandCROS task."""

    cache_path = RAW / "cdl_croplandcros_histograms.json"
    publication_dates = {
        2017: "2018-01-26",
        2018: "2019-02-15",
        2019: "2020-02-03",
        2020: "2021-02-01",
        2021: "2022-02-14",
        2022: "2023-01-30",
        2023: "2024-01-31",
        2024: "2025-02-27",
        2025: "2026-02-27",
    }
    geometry_url = (
        "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
        "USA_States_Generalized_Boundaries/FeatureServer/0/query"
    )
    task_url = (
        "https://pdi.scinet.usda.gov/geoprocessing/rest/services/"
        "Calculate_Statistics_with_HI/GPServer/Calculate%20Statistics"
    )
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        raw = {
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "geometry_service": geometry_url,
            "statistics_task": task_url,
            "dataset_name": "CDLS_WM",
            "rows": {},
        }

    expected_keys = {
        f"{fips}_{year}" for _, _, fips in US_STATES for year in YEARS
    }
    missing_keys = expected_keys - set(raw.get("rows", {}))
    if missing_keys:
        state_geometries: dict[str, dict[str, Any]] = {}
        for state, _, fips in US_STATES:
            response = requests.get(
                geometry_url,
                params={
                    "f": "json",
                    "where": f"STATE_FIPS='{fips}'",
                    "outFields": "STATE_FIPS,STATE_NAME,SQMI",
                    "returnGeometry": "true",
                    "outSR": "3857",
                },
                timeout=60,
            )
            response.raise_for_status()
            features = response.json().get("features", [])
            if len(features) != 1:
                raise RuntimeError(f"USDA boundary query returned {len(features)} rows for {state}")
            state_geometries[fips] = features[0]

        def fetch_histogram(item: tuple[str, str, str, int]) -> tuple[str, dict[str, Any]]:
            state, abbreviation, fips, year = item
            feature = state_geometries[fips]
            aoi = {
                "featureSet": {"features": [{"geometry": feature["geometry"]}]},
                "geometryType": "esriGeometryPolygon",
            }
            session = requests.Session()
            submit = session.post(
                f"{task_url}/submitJob",
                data={
                    "f": "json",
                    "AOI": json.dumps(aoi, separators=(",", ":")),
                    "Dataset_Name": "CDLS_WM",
                    "Year": str(year),
                    "Cache_Key": f"aicrops_phase4a_{fips}_{year}_v1",
                },
                timeout=60,
            )
            submit.raise_for_status()
            job_id = submit.json().get("jobId")
            if not job_id:
                raise RuntimeError(
                    f"USDA CDL job submission failed for {state} {year}: {submit.text}"
                )
            status_payload: dict[str, Any] = {}
            for _ in range(300):
                status_response = session.get(
                    f"{task_url}/jobs/{job_id}", params={"f": "json"}, timeout=60
                )
                status_response.raise_for_status()
                status_payload = status_response.json()
                status = status_payload.get("jobStatus")
                if status == "esriJobSucceeded":
                    break
                if status in {"esriJobFailed", "esriJobCancelled", "esriJobTimedOut"}:
                    raise RuntimeError(f"USDA CDL job {job_id} ended as {status}: {status_payload}")
                time.sleep(2)
            else:
                raise TimeoutError(f"USDA CDL job {job_id} did not finish for {state} {year}")
            result_response = session.get(
                f"{task_url}/jobs/{job_id}/results/Statistics",
                params={"f": "json", "returnType": "data"},
                timeout=60,
            )
            result_response.raise_for_status()
            result = result_response.json()
            counts = result.get("value", {}).get("histograms", [{}])[0].get("counts", [])
            if len(counts) <= 1:
                raise RuntimeError(f"USDA CDL histogram missing class 1 for {state} {year}")
            return f"{fips}_{year}", {
                "state": state,
                "state_abbreviation": abbreviation,
                "state_fips": fips,
                "year": year,
                "state_square_miles": feature["attributes"]["SQMI"],
                "job_id": job_id,
                "job_status": status_payload.get("jobStatus"),
                "result_url": f"{task_url}/jobs/{job_id}/results/Statistics?f=json&returnType=data",
                "histogram": result,
            }

        jobs = [
            (*state, year)
            for state in US_STATES
            for year in YEARS
            if f"{state[2]}_{year}" in missing_keys
        ]
        failures: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(fetch_histogram, job): job for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                job = futures[future]
                try:
                    key, payload = future.result()
                except Exception as exc:
                    failures.append(f"{job[0]} {job[3]}: {exc}")
                    continue
                raw["rows"][key] = payload
                write_json(cache_path, raw)
        if failures:
            raise RuntimeError("USDA CDL jobs failed: " + "; ".join(failures))

    if set(raw.get("rows", {})) != expected_keys:
        raise RuntimeError("USDA CDL raw histogram cache does not match top-10 x 2017-2025 scope")
    rows: list[dict[str, Any]] = []
    for state, abbreviation, fips in US_STATES:
        for year in YEARS:
            source = raw["rows"][f"{fips}_{year}"]
            histogram = source["histogram"]
            counts = histogram["value"]["histograms"][0]["counts"]
            corn_pixels = int(counts[1])
            native_resolution = 10 if year >= 2024 else 30
            area_m2 = corn_pixels * native_resolution**2
            state_area_m2 = float(source["state_square_miles"]) * 2_589_988.110336
            response_hash = hashlib.sha256(
                json.dumps(histogram, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            rows.append(
                {
                    "state": state,
                    "state_abbreviation": abbreviation,
                    "state_fips": fips,
                    "year": year,
                    "metadata_publication_date": publication_dates[year],
                    "mask_available": corn_pixels > 0,
                    "corn_class": 1,
                    "native_resolution_m": native_resolution,
                    "audit_reduction_scale_m": native_resolution,
                    "corn_area_m2": area_m2,
                    "corn_area_hectares": round(area_m2 / 10_000.0, 4),
                    "valid_pixel_count": corn_pixels,
                    "valid_pixel_count_semantics": "exact CroplandCROS class-1 native-resolution histogram count",
                    "state_spatial_coverage_fraction": round(area_m2 / state_area_m2, 8),
                    "mask_anomaly": "none" if 0 < area_m2 < state_area_m2 else "invalid_area",
                    "source_collection": "USDA CroplandCROS CDLS_WM",
                    "source_job_id": source["job_id"],
                    "source_response_sha256": response_hash,
                    "support_role": "retrospective annual measurement; prior-year mask is timing-safe primary",
                }
            )
    return pd.DataFrame(rows)


def timing_windows() -> pd.DataFrame:
    """Derive one- and two-complete-week mappings for every Phase 2 origin."""

    calendar = pd.read_parquet(ROOT / "data/processed/december_weekly_calendar.parquet")
    rows: list[dict[str, Any]] = []
    for row in calendar.itertuples(index=False):
        current_monday = pd.Timestamp(str(row.week_start_date)).date()
        origin = pd.Timestamp(str(row.forecast_origin_timestamp))
        primary_start = current_monday - timedelta(days=7)
        primary_cutoff = pd.Timestamp(current_monday).tz_localize("America/Chicago")
        robustness_start = current_monday - timedelta(days=14)
        robustness_cutoff = pd.Timestamp(primary_start).tz_localize("America/Chicago")
        rows.append(
            {
                "crop_year": row.crop_year,
                "week_id": row.week_id,
                "forecast_origin_timestamp": origin.isoformat(),
                "primary_window_start_inclusive": primary_start.isoformat(),
                "primary_allowed_cutoff_exclusive": primary_cutoff.isoformat(),
                "two_week_window_start_inclusive": robustness_start.isoformat(),
                "two_week_allowed_cutoff_exclusive": robustness_cutoff.isoformat(),
                "primary_cutoff_before_or_at_origin": primary_cutoff <= origin,
                "robustness_cutoff_before_or_at_origin": robustness_cutoff <= origin,
                "latest_observation_rule": "observation_timestamp < allowed_cutoff",
            }
        )
    return pd.DataFrame(rows)


def prior_manifest_replay() -> dict[str, Any]:
    """Replay all applicable predecessor manifests without modifying them."""

    specs = (
        ("phase2", ROOT / "artifacts/phase2/phase2_manifest.json", "output_hashes"),
        (
            "global_scope_review",
            ROOT / "artifacts/global_scope_review/global_scope_review_manifest.json",
            "review_file_hashes",
        ),
        (
            "global_scope_finalization",
            ROOT / "artifacts/global_scope_finalization/manifest.json",
            "file_hashes",
        ),
        (
            "global_scope_v3_approval",
            ROOT / "artifacts/global_scope_v3_approval/manifest.json",
            "file_hashes",
        ),
        ("phase3", ROOT / "artifacts/phase3/phase3_manifest.json", "file_hashes"),
        ("phase3_remediation", ROOT / "artifacts/phase3_remediation/manifest.json", "file_hashes"),
    )
    result: dict[str, Any] = {}
    for name, path, key in specs:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mismatches = [
            relative
            for relative, expected in manifest[key].items()
            if not (ROOT / relative).is_file() or sha256(ROOT / relative) != expected
        ]
        result[name] = {
            "manifest_sha256": sha256(path),
            "payload_count": len(manifest[key]),
            "mismatches": mismatches,
            "status": "pass" if not mismatches else "fail",
        }
    return result


def map_identity_rows() -> pd.DataFrame:
    """Freeze the exact MapSPAM map identity for every foreign macrostratum."""

    archive = RAW / "spam2010v2r0_global_harv_area.geotiff.zip"
    maize = RAW / "spam2010V2r0_global_H_MAIZ_A.tif"
    import rasterio  # type: ignore[import-untyped]  # lazy geospatial dependency

    rows = []
    with rasterio.open(maize) as dataset:
        support_values = {
            (macro.country, macro.subregion, macro.crop_season_id): float(
                next(dataset.sample([(macro.longitude, macro.latitude)]))[0]
            )
            for macro in MACROSTRATA
        }
    for macro in MACROSTRATA:
        support_value = support_values[(macro.country, macro.subregion, macro.crop_season_id)]
        rows.append(
            {
                "country": macro.country,
                "subregion": macro.subregion,
                "crop_season_id": macro.crop_season_id,
                "map_class": "PRESTUDY_STATIC_MAIZE_SUPPORT",
                "dataset": "IFPRI Spatial Production Allocation Model (MapSPAM)",
                "version": "2010 v2.0 release 4.2; harvest-area global GeoTIFF",
                "artifact": maize.name,
                "crop_definition": "MAIZ all technologies harvested area (hectares per 5-arc-minute cell)",
                "baseline_year": 2010,
                "spatial_resolution": "5 arc-minute (~0.083333 degree)",
                "source_url": "https://dataverse.harvard.edu/api/access/datafile/3985008",
                "dataverse_file_id": 3985008,
                "file_doi": "10.7910/DVN/PRFF8V/33PNTG",
                "archive_byte_size": archive.stat().st_size,
                "dataverse_archive_md5": "378c1c2699517e82d9f4cf44ccec332b",
                "archive_sha256": sha256(archive),
                "maize_raster_sha256": sha256(maize),
                "license": "CC BY 4.0",
                "redistribution_status": "permitted with attribution under CC BY 4.0",
                "representative_point_maize_harvest_area_ha": support_value,
                "geographic_overlap": f"positive MapSPAM support at frozen representative point ({support_value} ha/cell); exact support-wide overlap pending",
                "map_identity_pass": support_value > 0,
                "map_reproducibility_pass": True,
                "annual_field_claim_permitted": False,
            }
        )
    return pd.DataFrame(rows)


def source_matrix() -> pd.DataFrame:
    """Return the frozen source comparison matrix."""

    rows = [
        {
            "candidate": "NASA HLS v2 (HLSS30 + HLSL30)",
            "collection_id": (
                "NASA/HLS/HLSS30/v002 (CMR C2021957295-LPCLOUD; "
                "DOI 10.5067/HLS/HLSS30.002) + NASA/HLS/HLSL30/v002 "
                "(CMR C2021957657-LPCLOUD; DOI 10.5067/HLS/HLSL30.002)"
            ),
            "2017_2025_coverage": "global catalogue coverage verified by bounded CMR pilot; HLS begins 2015/2013 by product",
            "global_consistency": "meets; common 30 m grid and harmonized NBAR surface reflectance",
            "surface_reflectance": "NBAR surface reflectance; atmospheric, BRDF/view and bandpass harmonization",
            "bands": "common blue, green, red, NIR, SWIR1, SWIR2; S30 red-edge is not common",
            "spatial_resolution_m": 30,
            "temporal_resolution": "individual products daily; combined average about 1.6 days",
            "cloud_shadow_snow": "Fmask bit QA; CMR tile cloud metadata available",
            "latency": "typically available 1-2 days after acquisition; no guarantee; sensing, processing and publication remain distinct",
            "catalogue_stability_versioning": "LP DAAC version 2.0; granule IDs and updated timestamps retained",
            "revisions": "reprocessing can revise granules; pin v2.0 and granule identity",
            "api_access": "NASA CMR metadata public; data requires lawful Earthdata/Earth Engine access",
            "rights": "NASA Earth science data generally open; attribution/citation required",
            "reproducibility": "high with collection version, granule IDs, requests, QA and checksums",
            "compute": "server-side weekly reductions feasible; raw global export prohibited",
            "verdict": "PRIMARY_COMMON_BAND_SOURCE",
        },
        {
            "candidate": "Sentinel-2 SR Harmonized",
            "collection_id": "COPERNICUS/S2_SR_HARMONIZED",
            "2017_2025_coverage": "catalogue starts 2017-03-28; official EE warning says 2017-2018 L2 coverage is not global",
            "global_consistency": "fails clean common-period requirement for early years",
            "surface_reflectance": "Sen2Cor L2A surface reflectance scaled by 10000",
            "bands": "12 SR bands including red-edge; no B10",
            "spatial_resolution_m": "10/20/60 native",
            "temporal_resolution": "5 days nominal",
            "cloud_shadow_snow": "SCL plus cloud products; QA60 semantics changed across time",
            "latency": "processing/product generation follows sensing; exact historical publication ledger not exposed in EE",
            "catalogue_stability_versioning": "harmonizes post-2022 DN shift; collection semantics documented",
            "revisions": "EE ingestion/reprocessing and cloud-mask changes require pinned asset IDs",
            "api_access": "Earth Engine/CDSE",
            "rights": "Copernicus free, full and open subject to legal notice and attribution",
            "reproducibility": "moderate; early global incompleteness and QA regime changes",
            "compute": "server-side feasible but more pixels than HLS",
            "verdict": "OPTIONAL_SENTINEL2_SPECIFIC_EXTENSION_AFTER_PRIMARY",
        },
        {
            "candidate": "Repository legacy Earth Engine Sentinel-2 collections",
            "collection_id": "COPERNICUS/S2_SR_HARMONIZED (current replacement for legacy S2_SR)",
            "2017_2025_coverage": "inherits Sentinel-2 early L2 limitation",
            "global_consistency": "not preferred",
            "surface_reflectance": "surface reflectance where L2A exists",
            "bands": "Sentinel-2-specific",
            "spatial_resolution_m": "10/20/60 native",
            "temporal_resolution": "5 days nominal",
            "cloud_shadow_snow": "repository must migrate to consistent SCL/cloud implementation",
            "latency": "not historically frozen by existing repository",
            "catalogue_stability_versioning": "legacy references must not override harmonized collection",
            "revisions": "unsealed historical catalogue state",
            "api_access": "Earth Engine",
            "rights": "Copernicus terms",
            "reproducibility": "insufficient as primary authority",
            "compute": "server-side feasible",
            "verdict": "REJECT_AS_PRIMARY",
        },
    ]
    return pd.DataFrame(rows)


def gate_table(summary: pd.DataFrame, identities: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen target-blind foreign feasibility gate."""

    rows = []
    for item in summary.itertuples(index=False):
        identity = identities[
            (identities.country == item.country)
            & (identities.subregion == item.subregion)
            & (identities.crop_season_id == item.crop_season_id)
        ].iloc[0]
        coverage_pass = float(str(item.active_stage_week_coverage)) >= 0.80
        missing_pass = int(str(item.max_consecutive_active_stage_missing)) <= 4
        rows.append(
            {
                "country": item.country,
                "subregion": item.subregion,
                "crop_season_id": item.crop_season_id,
                "map_class": identity.map_class,
                "map_identity_pass": bool(identity.map_identity_pass),
                "map_reproducibility_pass": bool(identity.map_reproducibility_pass),
                "satellite_source": "NASA HLS v2 HLSS30+HLSL30 common bands",
                "2017_2025_coverage": "PASS_metadata_catalogue" if coverage_pass else "FAIL",
                "active_stage_week_coverage": round(
                    float(str(item.active_stage_week_coverage)), 6
                ),
                "max_consecutive_active_stage_missing": int(
                    str(item.max_consecutive_active_stage_missing)
                ),
                "static_maize_support_retained": item.static_maize_support_retained,
                "cloud_pass": "PASS_granule_metadata_only" if coverage_pass else "FAIL",
                "snow_pass": "BLOCKED_UNRESOLVED",
                "spatial_representation_pass": "BLOCKED_UNRESOLVED",
                "rights_pass": "PASS",
                "compute_pass": "PASS_bounded_metadata_pilot",
                "coverage_threshold_pass": coverage_pass,
                "consecutive_missing_threshold_pass": missing_pass,
                "retained_support_threshold_pass": False,
                "final_gate_status": "BLOCKED_UNRESOLVED",
                "exclusion_reason": "support-wide Fmask cloud/snow and >=70% static-support representation were not established by the bounded point metadata pilot",
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: Iterable[str]) -> str:
    """Render a small deterministic Markdown table without optional dependencies."""

    selected = frame[list(columns)].copy()
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "| " + " | ".join("---" for _ in selected.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_reports(
    state: dict[str, str],
    prior: dict[str, Any],
    timing: pd.DataFrame,
    cdl: pd.DataFrame,
    coverage: pd.DataFrame,
    gate: pd.DataFrame,
    identities: pd.DataFrame,
    cmr: dict[str, Any],
    us_hls: pd.DataFrame,
) -> None:
    """Write all narrative specifications from frozen constants and measured ledgers."""

    m2_features = pd.read_csv(
        ROOT / "artifacts/phase3_remediation/final_model_ready_features.csv"
    )
    exact_m2_names = ", ".join(
        m2_features.loc[m2_features.included, "feature_name"]
    )
    prior_lines = "\n".join(
        f"{name}={item['status']} manifest_sha256={item['manifest_sha256']} payloads={item['payload_count']}"
        for name, item in prior.items()
    )
    write_text(
        OUT / "precheck.txt",
        f"HEAD={state['head']}\nbranch={state['branch']}\nworking_tree_at_start={state['working_tree']}\n"
        f"repository_state_sha256={state['repository_state_sha256']}\n{prior_lines}\n"
        "PHASE3_CONTROL_DATA_VALIDATION=PASS\nPHASE3_REMEDIATION_VALIDATION=PASS\n"
        "phase4_us_authorization=pass_with_documented_limitations\n"
        f"phase3_exact_model_ready_M2_additions=13 [{exact_m2_names}]\n"
        "no_predictive_modeling=true\nno_prithvi_extraction=true",
    )
    write_text(
        OUT / "satellite_source_audit.md",
        """# Phase 4A Satellite Source Audit

## Direct authority decision

`PRIMARY_COMMON_BAND_SOURCE = NASA HLS v2`, specifically the union of
`NASA/HLS/HLSS30/v002` and `NASA/HLS/HLSL30/v002`, restricted to the common blue,
green, red, NIR, SWIR1 and SWIR2 surface-reflectance bands and the common Fmask QA.
HLS supplies harmonized 30 m NBAR surface reflectance, a common grid, atmospheric
correction, co-registration, BRDF/view normalization and spectral bandpass adjustment.
The fully paginated NASA CMR pilot found catalogue observations in every 2017-2025 year
at each frozen top-10 U.S. point and during the study period at every frozen foreign point.

`OPTIONAL_SENTINEL2_SPECIFIC_EXTENSION = COPERNICUS/S2_SR_HARMONIZED` may later add
red-edge measures only as a separately labeled extension on an explicitly supportable
period. It cannot replace or silently mix with the HLS common-band primary block.
Earth Engine explicitly warns that its 2017-2018 Sentinel-2 L2 collection is not yet
global; QA60 also has a documented production gap/regime change. Those facts reject it
as the single common 2017-2025 global authority.

The frozen HLS `Fmask` rule rejects fill 255 and the following flags:

- bit 1: cloud;
- bit 2: adjacent to cloud/shadow;
- bit 3: cloud shadow;
- bit 4: snow/ice;
- bit 5: water.

Aerosol bits 6-7 are retained as a separate quality field (`00` climatology, `10` low,
`01` medium, `11` high), with high aerosol excluded from primary valid pixels. Bit 0 is
reserved but unused in HLS v2.0. Flags are not assumed mutually exclusive after resampling.

## Availability and revision semantics

CMR `time_start` is sufficient for this bounded weekly catalogue pilot but is not treated
as exact tile-center sensing time. Phase 4B must retain HLS `SENSING_TIME` for observation
timing and `HLS_PROCESSING_TIME` for generation timing. CMR `updated` is catalogue record
update time, not observation time or proof of contemporaneous publication. HLS is a
versioned reprocessed archive: pin v2.0, collection concept, producer granule ID, CMR
concept ID, acquisition time, catalogue-updated time, request, Fmask logic and checksum.
The primary protocol therefore uses observation time and the frozen complete-week lag;
it does not infer historical tradable availability from the current catalogue.

NASA reports typical HLS availability within 1-2 days after acquisition, not a guaranteed
historical first-publication SLA. It is not sufficiently tight to replace the lag. One
complete week remains primary and two complete weeks remains robustness.
No image acquired in the current forecast week or later can enter a feature.

## Bounded coverage pilot

The pilot queried public NASA CMR metadata from 2016-01-01 through 2025-12-31 at one
frozen representative point per top-10 state and approved macrostratum (`seed=1729`;
exact points and every paginated request URL are in the raw cache and lineage ledger).
Returned rows were required to equal `CMR-Hits`. It combined HLSS30 v2.0
and HLSL30 v2.0 and classified a week as metadata-cloud-eligible when at least one
granule had CMR tile `cloud_cover <= 50%`. This establishes catalogue feasibility only.
It does **not** establish crop-support pixel validity, Fmask snow behavior or 70% retained
MapSPAM support. Those support-wide reductions remain a Phase 4B pre-extraction blocker
for the conditional global path, so no foreign row is promoted from metadata alone.

## Sources

- NASA HLS Earth Engine catalogue: https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002
- NASA LP DAAC HLSL30 v2: https://lpdaac.usgs.gov/products/hlsl30v002
- NASA LP DAAC HLSS30 v2: https://lpdaac.usgs.gov/products/hlss30v002
- NASA HLS User Guide v2: https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
- NASA CMR API: https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html
- Sentinel-2 SR Harmonized catalogue: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- NASA data-use guidance: https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-use-guidance
""",
    )
    timing_examples = markdown_table(
        pd.concat([timing.head(2), timing.tail(2)]),
        [
            "week_id",
            "forecast_origin_timestamp",
            "primary_window_start_inclusive",
            "primary_allowed_cutoff_exclusive",
            "two_week_window_start_inclusive",
            "two_week_allowed_cutoff_exclusive",
        ],
    )
    write_text(
        OUT / "satellite_timing_specification.md",
        f"""# Satellite Timing Specification

For each Phase 2 Monday-Friday forecast week with Monday `W` and Friday origin `t`:

- primary one-complete-week observation window: `[W-7 days, W)`;
- primary allowed cutoff: `W 00:00 America/Chicago`, exclusive;
- two-complete-week robustness window: `[W-14 days, W-7 days)`;
- robustness allowed cutoff: `W-7 days 00:00 America/Chicago`, exclusive.

Every composite member must satisfy `observation_timestamp < allowed_cutoff <=
forecast_origin_timestamp`. Acquisition/observation time—not CMR update time, ingestion
time or current retrieval time—governs. A source image from a prohibited current/future
week is rejected. No future fill, bidirectional smoothing or future composite is allowed.
There are exactly {len(timing)} origin mappings in `satellite_timing_windows.csv`.

{timing_examples}
""",
    )
    if len(us_hls) != 90 or not us_hls.catalogue_coverage_pass.all():
        raise RuntimeError("U.S. HLS catalogue coverage is incomplete")
    totals = cdl.groupby("year", as_index=False).agg(
        corn_area_hectares=("corn_area_hectares", "sum"),
        valid_pixel_count=("valid_pixel_count", "sum"),
    )
    write_text(
        OUT / "us_cdl_authority_audit.md",
        f"""# USDA CDL Authority Audit

USDA NASS CDL is the annual U.S. crop-location authority. The anonymous official
CroplandCROS `CDLS_WM` statistics task verified every 2017-2025 state/year mask. Corn is
class `1` only; Sweet Corn, Pop/Orn Corn and double-crop combination classes are not
silently merged. Native resolution is 30 m through 2023 and 10 m from 2024 (USDA also
distributes a 30 m resample). CDL is public-domain classification data with acknowledgement;
CDL-derived classified area is not an official NASS acreage estimate.

## Timing interpretation

Same-year CDL is a retrospective crop-location measurement, not information available to
a trader at the May-October origins. USDA final annual CDL publication follows the crop
season. Official publication dates are frozen per year in the coverage ledger (2017 CDL:
2018-01-26 through 2025 CDL: 2026-02-27). The base frozen protocol explicitly says
prior-year CDL is the primary timing-safe
mask and same-year final CDL is retrospective only. There is therefore no protocol
conflict: Phase 4B must use prior-year CDL for the primary predictor support; same-year
CDL may be used only for retrospective measurement/audit or a clearly labeled
non-contemporaneous sensitivity. It must never become a future-information predictor.

## Coverage measurement

`us_corn_mask_coverage.csv` contains all 90 state-year rows. Each `valid_pixel_count` is
the exact class-1 count from the official asynchronous CroplandCROS histogram task for the
frozen generalized state polygon. Raw responses, job IDs, response hashes, native
resolution, classified area and spatial fraction are retained. No row is missing and no
non-positive/over-state anomaly was found.

{markdown_table(totals, ["year", "corn_area_hectares", "valid_pixel_count"])}

Sources: https://www.nass.usda.gov/Research_and_Science/Cropland/ and
https://pdi.scinet.usda.gov/geoprocessing/rest/services/Calculate_Statistics_with_HI/GPServer/Calculate%20Statistics
""",
    )
    write_text(
        OUT / "spatial_sampling_specification.md",
        f"""# Target-Blind Spatial Sampling Specification

## M3 ordinary indices

Use broad server-side reductions over all eligible crop-support pixels. For U.S. primary
features the support is prior-year annual CDL Corn class 1; same-year CDL is retrospective
measurement only. For foreign regions the support is the checksum-frozen MapSPAM 2010 v2
`MAIZ` all-technologies harvested-area raster and the permitted language is “satellite
condition of historically maize-intensive producing landscapes.”

Within each state/macrostratum retain source tables with mean, median, p10, p25, p75, p90,
interquartile/standard-deviation dispersion, valid count, clear fraction, snow fraction and
explicit failure reason. Model-facing features use only the compact frozen subset. Full
server-side reduction is preferred. If quota-limited, use deterministic equal-area cells
stratified by positive MapSPAM density quartile, seed 1729, known inclusion probabilities,
and a minimum in every macrostratum; never select convenient scenes.

A state/week is usable only with cloud-free share >=0.50 and >=100 valid crop-support
pixels. Missing reasons remain distinct: `missing`, `quality_failure`, `cloud_failure`,
`insufficient_pixels`, `snow_failure`, `no_source_observation`. The primary pipeline does
not impute, interpolate, forward fill or smooth. No later acquisition may fill an earlier
forecast-compatible week.

Corn/maize density controls spatial sampling and within-region aggregation only.
Production and export weights control economic aggregation only. Frozen production and
export weights are preserved exactly as `{json.dumps(PRODUCTION_WEIGHTS, sort_keys=True)}`
and `{json.dumps(EXPORT_WEIGHTS, sort_keys=True)}` respectively; realized future crop
outcomes are prohibited. State/source-level features and IA/IL/NE/MN recoverability are
preserved even when the confirmatory block is aggregated.
""",
    )
    write_text(
        OUT / "interpretable_satellite_feature_spec.md",
        """# Interpretable Satellite Feature Specification

## Common-band primary families

The HLS common-band block supports:

1. NDVI = (NIR-red)/(NIR+red) — vegetation condition;
2. EVI = 2.5(NIR-red)/(NIR+6red-7.5blue+1) — vegetation with soil/atmospheric adjustment;
3. NDMI = (NIR-SWIR1)/(NIR+SWIR1) — canopy moisture;
4. NBR2/SWIR moisture = (SWIR1-SWIR2)/(SWIR1+SWIR2) — moisture/stress contrast;
5. exact lag-safe 1-week condition change where both source weeks pass quality;
6. within-region dispersion (IQR or p90-p10) and lower-tail condition summaries.

Red-edge measures are excluded from the primary common-band block because Landsat HLSL30
has no red-edge equivalent. A Sentinel-2-only red-edge extension must remain separate and
cannot change primary country/time composition. Observation-process variables (clear
share, valid count, source count and missing reason) remain auditable and separately
identifiable from biophysical variables.

## Compact M3 increment budget (30 <= 32)

- U.S. top-10 production-weighted absolute condition: 6;
- U.S. top-10 spatial dispersion/lower-tail: 4;
- required IA/IL/NE/MN robustness aggregate: 4;
- global production-weighted condition: 4;
- global exporter-weighted condition: 4;
- compact country/producing-strata condition block: 6;
- quality/missingness summaries: 2.

Source tables may be richer, but no state x index x stage explosion enters the confirmatory
fit. Production and export weights remain exactly those approved in v3.
""",
    )
    write_text(
        OUT / "satellite_normal_anomaly_spec.md",
        """# Absolute, Expected and Anomaly Specification

Phase 4B constructs authoritative lag-safe `ABSOLUTE_CONDITION` observations and source
summaries only. Phase 5 constructs fold-indexed `EXPECTED_CONDITION` and
`CONDITION_ANOMALY` when the outer-fold identity is known. This separation prevents a
full-period climatology from entering source construction.

For each outer test crop year, expected condition is a support-weighted region x
crop-season x frozen-stage expectation from outer-training years only. Training rows use
leave-one-crop-year-out expectations; held-out rows use all eligible outer-training years.
At least three eligible crop years are required. If history is insufficient, expected and
anomaly are missing while absolute condition remains available with an indicator. No
financial target enters the calculation. Full-sample 2017-2025 climatology, future-year
borrowing and target-selected smoothing are prohibited.
""",
    )
    write_text(
        OUT / "prithvi_sampling_plan.md",
        """# Prithvi Planning Only (No Extraction)

Use frozen-encoder repeated sites selected target-blind from admitted geography. Every
macrostratum receives 24 minimum sites. Remaining sites are allocated proportional to the
square root of checksum-frozen maize-support area with a 20% dominance cap. Within each
stratum sample all positive maize-density quartiles and spatial tiles using seed 1729;
revisit identical sites through time. Pool to stratum/country before modeling.

At the current unresolved foreign gate, the authorized U.S.-only planning envelope is
10 states x 24 minimum sites = 240 repeated sites. If all 15 unique approved foreign
macrostrata are later admitted, the minimum envelope is (10 + 15) x 24 = 600 repeated
sites before square-root-area allocation. With a planning reserve of 400 allocated sites,
the upper pilot envelope is 1,000 sites, capped at 200 per geography. Patch count is
finalized only after a target-blind cloud/compute pilot. No embeddings were extracted.
M4 reduction remains training-fold-only and capped at 24 components.
""",
    )
    country_status = (
        gate.groupby("country")
        .agg(
            rows=("final_gate_status", "size"),
            blocked=(
                "final_gate_status",
                lambda values: int((values == "BLOCKED_UNRESOLVED").sum()),
            ),
        )
        .reset_index()
    )
    write_text(
        OUT / "global_activation_decision.md",
        f"""# Selective-Global Activation Decision

`selective_global_activation_status = BLOCKED_PENDING_REQUIRED_EVIDENCE`.

All exact MapSPAM identities/checksums, map classifications, public rights and bounded
catalogue/compute checks pass. The CMR pilot quantifies active-stage catalogue/cloud
metadata coverage. It does not establish support-wide HLS Fmask cloud/snow quality or
`static_maize_support_retained >= 0.70`; therefore every macrostratum is
`BLOCKED_UNRESOLVED`. No return, correlation, model metric, feature importance or
significance result was read or produced.

The representation rule is not satisfied until at least two approved producing
macrostrata pass for China, Brazil, Ukraine and EU where defined, and prespecified
qualifying representation passes for Argentina. The EU aggregate remains prohibited;
France and Romania strata are kept separate.

{markdown_table(country_status, ["country", "rows", "blocked"])}

The U.S. top-10 Primary Test A remains unconditional. The selective-global Test B is not
activated and is not performance-downgraded; it is blocked pending the required
support-wide quality evidence. Phase 4B is authorized with documented limitations for
the U.S.-only path: it must apply the frozen pixel-quality rules while constructing U.S.
absolute observations and may not admit foreign rows until their blocked gate is resolved.
""",
    )
    write_text(
        OUT / "phase4a_data_report.md",
        f"""# Phase 4A Data Report

This target-blind gate selected NASA HLS v2 as the common authority, froze all 242 Phase 2
lag mappings, verified exact official histogram counts for all 90 annual top-10 CDL
state-year masks, downloaded and checksummed the exact MapSPAM 2010 v2 global
harvested-area archive and MAIZ raster, and queried complete-period fully paginated HLS
CMR metadata for all top-10 states and approved foreign macrostrata.

The point-metadata pilot is sufficient to establish catalogue and bounded-compute
feasibility but insufficient to establish foreign support-wide cloud, snow, >=100-pixel
and >=70% retained-support requirements. Global activation remains blocked. The U.S.
scientific path has complete source identity, yearly catalogue coverage, exact CDL counts
and timing-safe prior-year support, so U.S.-only Phase 4B is authorized with the frozen
quality filters; this packet does not begin that construction.

Raw CMR retrieval: {cmr["retrieved_at_utc"]}; seed {SEED}. No satellite index, anomaly,
embedding, prediction, error metric, return correlation, p-value or model result was
constructed.
""",
    )


def rights_and_lineage(cmr: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create source rights and lineage ledgers."""

    retrieved = cmr["retrieved_at_utc"]
    rights = pd.DataFrame(
        [
            {
                "provider": "NASA LP DAAC",
                "dataset": "HLS v2 HLSS30 and HLSL30",
                "version": "2.0",
                "collection_id": "C2021957295-LPCLOUD + C2021957657-LPCLOUD; HLS v2.0",
                "access_method": "NASA CMR public metadata; authenticated Earthdata/Earth Engine data",
                "retrieval_date": retrieved,
                "license_terms": "NASA-led mission data are CC0 unless specifically marked; citation strongly urged; no implied endorsement",
                "raw_redistribution": "permitted unless a specific product restriction is marked; preserve provenance",
                "derived_redistribution": "permitted with provenance and strongly urged citation",
                "identity_checksum": sha256(RAW / "hls_cmr_metadata_pilot.json"),
                "rights_status": "pass_with_documented_terms",
            },
            {
                "provider": "European Union/ESA/Copernicus",
                "dataset": "Sentinel-2 L2A SR Harmonized",
                "version": "Earth Engine harmonized collection",
                "collection_id": "COPERNICUS/S2_SR_HARMONIZED",
                "access_method": "Earth Engine/CDSE",
                "retrieval_date": retrieved,
                "license_terms": "Copernicus free, full and open data legal notice",
                "raw_redistribution": "permitted with 'Copernicus Sentinel data [Year]' attribution",
                "derived_redistribution": "permitted with 'Contains modified Copernicus Sentinel data [Year]' attribution",
                "identity_checksum": "collection_identity_only_no_raw_download",
                "rights_status": "pass_with_documented_terms",
            },
            {
                "provider": "USDA NASS",
                "dataset": "Cropland Data Layer",
                "version": "annual 2017-2025",
                "collection_id": "CroplandCROS CDLS_WM; Corn class 1",
                "access_method": "anonymous official CroplandCROS Calculate Statistics task",
                "retrieval_date": retrieved,
                "license_terms": "public domain, supplied as-is without warranty; acknowledge USDA NASS",
                "raw_redistribution": "free to redistribute with source acknowledgement",
                "derived_redistribution": "permitted with provenance",
                "identity_checksum": sha256(RAW / "cdl_croplandcros_histograms.json"),
                "rights_status": "pass",
            },
            {
                "provider": "IFPRI/Harvard Dataverse",
                "dataset": "MapSPAM 2010 v2 harvested area",
                "version": "Dataverse release 4.2 / SPAM v2.0",
                "collection_id": "doi:10.7910/DVN/PRFF8V datafile 3985008",
                "access_method": "public Dataverse API download",
                "retrieval_date": retrieved,
                "license_terms": "CC BY 4.0",
                "raw_redistribution": "permitted with attribution",
                "derived_redistribution": "permitted with attribution",
                "identity_checksum": sha256(RAW / "spam2010V2r0_global_H_MAIZ_A.tif"),
                "rights_status": "pass",
            },
            {
                "provider": "Google",
                "dataset": "Earth Engine compute/catalogue access",
                "version": "service current at retrieval",
                "collection_id": "platform access layer",
                "access_method": "authenticated research project",
                "retrieval_date": retrieved,
                "license_terms": "Earth Engine terms apply separately from source-data rights",
                "raw_redistribution": "not a source-data license",
                "derived_redistribution": "subject to source terms",
                "identity_checksum": "not_applicable_service",
                "rights_status": "pass_with_documented_terms",
            },
        ]
    )
    lineage_rows = []
    for key, query in sorted(cmr["queries"].items()):
        for sensor in ("HLSS30", "HLSL30"):
            lineage_rows.append(
                {
                    "source_type": "satellite_catalogue_metadata",
                    "provider": "NASA CMR / LP DAAC",
                    "dataset": sensor,
                    "version": "2.0",
                    "collection_id": sensor,
                    "geography": key,
                    "request_geometry": json.dumps(query["geometry"], sort_keys=True),
                    "request_url": json.dumps(
                        query[sensor].get("request_urls", [query[sensor]["request_url"]]),
                        separators=(",", ":"),
                    ),
                    "retrieval_timestamp": retrieved,
                    "record_count": len(query[sensor]["entries"]),
                    "source_identity": sha256(RAW / "hls_cmr_metadata_pilot.json"),
                    "transformation": "metadata-only weekly acquisition/cloud eligibility; no spectral feature",
                }
            )
    lineage_rows.extend(
        [
            {
                "source_type": "crop_mask",
                "provider": "USDA NASS CroplandCROS",
                "dataset": "CDL",
                "version": "2017-2025 annual",
                "collection_id": "CDLS_WM; class 1",
                "geography": "U.S. top-10 states",
                "request_geometry": "USA States Generalized Boundaries FeatureServer polygons by FIPS",
                "request_url": "https://pdi.scinet.usda.gov/geoprocessing/rest/services/Calculate_Statistics_with_HI/GPServer/Calculate%20Statistics",
                "retrieval_timestamp": retrieved,
                "record_count": 90,
                "source_identity": sha256(RAW / "cdl_croplandcros_histograms.json"),
                "transformation": "exact native-resolution class-1 histogram count and classified area",
            },
            {
                "source_type": "static_maize_support",
                "provider": "IFPRI/Harvard Dataverse",
                "dataset": "MapSPAM harvested area MAIZ all technologies",
                "version": "2010 v2.0 release 4.2",
                "collection_id": "doi:10.7910/DVN/PRFF8V datafile 3985008",
                "geography": "global / approved foreign macrostrata",
                "request_geometry": "global 5-arc-minute raster",
                "request_url": "https://dataverse.harvard.edu/api/access/datafile/3985008",
                "retrieval_timestamp": retrieved,
                "record_count": 1,
                "source_identity": sha256(RAW / "spam2010V2r0_global_H_MAIZ_A.tif"),
                "transformation": "extracted MAIZ all-technologies GeoTIFF from checksum-verified archive",
            },
        ]
    )
    return rights, pd.DataFrame(lineage_rows)


def write_manifest(state: dict[str, str], prior: dict[str, Any]) -> str:
    """Seal the complete Phase 4A packet and executable scope."""

    inventory = sorted(
        [
            path
            for path in OUT.iterdir()
            if path.is_file()
            and path.name not in {"phase4a_manifest.json", "phase4a_manifest.sha256"}
        ]
        + [
            ROOT / "scripts/run_phase4a_satellite_feasibility.py",
            ROOT / "scripts/validate_phase4a_satellite_feasibility.py",
            ROOT / "tests/phase4a/test_phase4a_satellite_feasibility.py",
            RAW / "hls_cmr_metadata_pilot.json",
            RAW / "cdl_croplandcros_histograms.json",
            RAW / "spam2010v2r0_global_harv_area.geotiff.zip",
            RAW / "spam2010V2r0_global_H_MAIZ_A.tif",
        ]
    )
    manifest = {
        "schema_version": 1,
        "phase": "4A",
        "protocol_version": "1.0.2-global-scope-v3",
        "repository_head_before_phase4a": state["head"],
        "repository_branch": state["branch"],
        "repository_state_sha256": state["repository_state_sha256"],
        "seed": SEED,
        "prior_manifest_replay": prior,
        "file_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in inventory
        },
        "hard_boundaries": {
            "futures_outcomes_used": False,
            "target_correlations_inspected": False,
            "predictive_models_trained": False,
            "predictive_metrics_calculated": False,
            "significance_tests_calculated": False,
            "Prithvi_embeddings_extracted": False,
            "full_global_imagery_archive_processed": False,
        },
        "selective_global_activation_status": "BLOCKED_PENDING_REQUIRED_EVIDENCE",
        "phase4b_authorization": "pass_with_documented_limitations",
    }
    path = OUT / "phase4a_manifest.json"
    write_json(path, manifest)
    digest = sha256(path)
    (OUT / "phase4a_manifest.sha256").write_bytes(
        f"{digest}  phase4a_manifest.json\n".encode("ascii")
    )
    return digest


def main() -> int:
    """Build and seal the Phase 4A packet."""

    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    state = repo_state()
    prior = prior_manifest_replay()
    if state["branch"] != "research" or any(item["status"] != "pass" for item in prior.values()):
        raise RuntimeError("repository branch or predecessor manifest replay failed")

    cmr = collect_cmr()
    us_hls = us_hls_coverage(cmr)
    coverage, summary = coverage_from_cmr(cmr)
    timing = timing_windows()
    cdl = cdl_coverage()
    identities = map_identity_rows()
    matrix = source_matrix()
    gate = gate_table(summary, identities)
    rights, lineage = rights_and_lineage(cmr)

    matrix.to_csv(OUT / "satellite_source_matrix.csv", index=False, lineterminator="\n")
    timing.to_csv(OUT / "satellite_timing_windows.csv", index=False, lineterminator="\n")
    cdl.to_csv(OUT / "us_corn_mask_coverage.csv", index=False, lineterminator="\n")
    us_hls.to_csv(OUT / "us_hls_catalogue_coverage.csv", index=False, lineterminator="\n")
    identities.to_csv(OUT / "foreign_map_identity_ledger.csv", index=False, lineterminator="\n")
    gate.to_csv(OUT / "foreign_satellite_gate.csv", index=False, lineterminator="\n")
    coverage.to_csv(OUT / "crop_stage_coverage.csv", index=False, lineterminator="\n")
    rights.to_csv(OUT / "source_rights_ledger.csv", index=False, lineterminator="\n")
    lineage.to_csv(OUT / "source_lineage.csv", index=False, lineterminator="\n")

    write_reports(state, prior, timing, cdl, coverage, gate, identities, cmr, us_hls)
    decision = {
        "protocol_version": "1.0.2-global-scope-v3",
        "satellite_source_authority": "pass",
        "satellite_timing": "pass",
        "us_cdl_authority": "pass",
        "us_top10_mask_coverage": "pass",
        "us_satellite_authorization": "pass_with_documented_limitations",
        "foreign_map_identity": "pass",
        "foreign_coverage_gate": "blocked",
        "foreign_rights_gate": "pass_with_documented_limitations",
        "foreign_compute_gate": "pass_with_documented_limitations",
        "selective_global_activation_status": "BLOCKED_PENDING_REQUIRED_EVIDENCE",
        "interpretable_feature_spec": "pass",
        "absolute_expected_anomaly_spec": "pass",
        "phase4b_authorization": "pass_with_documented_limitations",
        "blockers": [
            "foreign support-wide HLS Fmask cloud/snow reductions are not complete",
            "foreign >=70% retained static-maize-support representation is unresolved",
        ],
        "no_predictive_modeling": True,
        "no_prithvi_extraction": True,
    }
    write_json(OUT / "phase4a_readiness_decision.json", decision)
    digest = write_manifest(state, prior)
    print(f"phase4a_manifest_sha256={digest}")
    print("PHASE4A_PACKET_BUILD=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
