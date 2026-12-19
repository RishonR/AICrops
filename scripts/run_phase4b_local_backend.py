"""Precheck and bootstrap the Phase 4B local satellite backend.

The command intentionally stops before imagery acquisition unless protected LP DAAC
access is available. It never initializes Earth Engine and never changes EE tasks.
"""

# ruff: noqa: E501 -- frozen scientific design prose is intentionally literal.

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from aicrops.phase4b_local import (
    ANALYSIS_CRS,
    ANALYSIS_RESOLUTION_METRES,
    BoundedCache,
    DiskBudget,
    atomic_json,
    probe_protected_asset,
    required_hls_assets,
    select_cmr_band_links,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/phase4b_local_backend"
CACHE = ROOT / "data/raw/phase4b_local"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
HEAD_AUTHORITY = "47ab8fbd143b983af8defe305fb103b3e30752f7"


def git(*arguments: str) -> str:
    """Run a read-only Git command."""
    return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True).strip()


def replay_manifest(path: Path) -> dict[str, Any]:
    """Replay exact file hashes from one inherited manifest."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    mismatches = []
    for relative, expected in payload["file_hashes"].items():
        candidate = ROOT / relative
        if not candidate.is_file():
            mismatches.append(f"missing:{relative}")
        elif sha256_file(candidate) != expected:
            mismatches.append(f"hash:{relative}")
    return {
        "manifest": path.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256_file(path),
        "payload_count": len(payload["file_hashes"]),
        "mismatches": mismatches,
        "status": "PASS" if not mismatches else "FAIL",
    }


def reference_entry() -> tuple[dict[str, Any], str]:
    """Load one frozen Iowa 2020 identity and retrieve its current CMR record."""
    metadata = json.loads(
        (ROOT / "data/raw/phase4b/cmr_us_scene_metadata.json").read_text(encoding="utf-8")
    )
    row = next(
        item
        for item in metadata["rows"]
        if item["state"] == "Iowa" and int(item["crop_year"]) == 2020
    )
    response = requests.get(CMR, params={"concept_id": row["cmr_concept_id"]}, timeout=60)
    response.raise_for_status()
    entries = response.json()["feed"]["entry"]
    if len(entries) != 1:
        raise RuntimeError("CMR concept lookup did not return exactly one granule")
    return entries[0], str(row["sensor_stream"])


def write_designs(precheck: dict[str, Any], source_status: dict[str, Any]) -> None:
    """Persist the required design and safety artifacts."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    status_lines = [
        "Phase 4B local-backend precheck",
        "================================",
        f"recorded_utc={precheck['recorded_utc']}",
        f"HEAD={precheck['head']}",
        f"branch={precheck['branch']}",
        f"porcelain_sha256={precheck['porcelain_sha256']}",
        f"phase4a_replay={precheck['phase4a_replay']['status']}",
        f"benchmark_authority_replay={precheck['benchmark_authority_replay']}",
        "earth_engine_v12_touched=false",
        "earth_engine_computation_used=false",
        f"source_access={source_status['status']}",
        "phase5_started=false",
        "futures_outcomes_accessed=false",
        "foreign_imagery_processed=false",
        "prithvi_used=false",
    ]
    (ARTIFACTS / "precheck.txt").write_text("\n".join(status_lines) + "\n", encoding="utf-8")
    (ARTIFACTS / "local_backend_design.md").write_text(
        """# Phase 4B local backend design

## Boundary

This is a compute-backend migration only. Earth Engine is excluded from local computation and is retained solely as the frozen Iowa 2020 reference. The local identity is `v13local`. No Phase 5, target, foreign-imagery, Prithvi, interpolation, future fill, lower-resolution, or reduced-scene path exists.

## Execution graph

CMR concept and producer identities → required-band LP DAAC objects → atomic bounded cache → 30 m windowed raster reads → frozen masks and indices → UTC daily pixel medians → weekly pixel median → EPSG:5070 state reductions → weekly and source-scene records → atomic progress and finalized outputs → source eviction.

Processing is scene-centric within a state-year/chunk so an object is acquired once and reused by all overlapping output mappings. Final tables and provenance are outside eviction scope. Downloads use `.part` files and atomic rename. Cache hits require byte count and SHA-256 replay.

## Resource policy

The initial worker ceiling is four concurrent network workers and two raster workers. This deliberately protects 32 GB RAM, source-service limits, and disk. Worker selection must be benchmarked after a complete Iowa 2020 pass. Raster operations are CPU/I/O bound; the AMD GPU is not required. Arrays are processed in raster windows rather than whole state-years.

## Resumability

The cache index, source metadata, chunk status, finalized state/window rows, and scene ledger are independent atomic records. A chunk is complete only after weekly cardinality, scene-ledger cardinality, keys, and persisted output validation pass. Partial downloads and temporary rasters are never completion evidence.
""",
        encoding="utf-8",
    )
    (ARTIFACTS / "source_access_design.md").write_text(
        f"""# Authoritative source access design

- HLS identities remain NASA HLS v2 `HLSS30.020` and `HLSL30.020`, DOIs `10.5067/HLS/HLSS30.002` and `10.5067/HLS/HLSL30.002`.
- Discovery is NASA CMR by frozen concept/producer identity.
- Retrieval uses only first-party `data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/` band objects returned by CMR. Required objects are the six frozen common reflectance bands plus `Fmask`; browse and ancillary-angle files are excluded.
- Protected HLS objects require NASA Earthdata authorization. Local `~/.netrc` or an ephemeral `EARTHDATA_TOKEN` is accepted; secret values are neither logged nor persisted.
- CDL remains USDA NASS prior-year Cropland Data Layer, class 1. No alternate crop product is authorized. Its exact local retrieval implementation remains gated behind successful HLS source access so the benchmark cannot be represented as runnable prematurely.
- Network behavior: bounded concurrency, HTTP range support where available, retries with exponential backoff, checksummed atomic completion, and no scraping.

Current bounded protected-object probe: **{source_status['status']}** (HTTP status {source_status['http_status']}).
""",
        encoding="utf-8",
    )
    (ARTIFACTS / "scientific_semantics_mapping.md").write_text(
        f"""# Frozen scientific semantics mapping

| Frozen Earth Engine operation | Local equivalent |
|---|---|
| `NASA/HLS/HLSS30/v002`, `NASA/HLS/HLSL30/v002` | CMR-discovered HLS v2 LP DAAC COG bands, exact producer identities |
| HLS common-band mappings | `required_hls_assets`; S30 B2/B3/B4/B8A/B11/B12, L30 B2/B3/B4/B5/B6/B7 |
| EE reflectance-valued pixels | Raw package integers scaled exactly once by 0.0001; -9999 nodata masked |
| Fmask fill/bit exclusions | fill 255; bits 1–5 rejected; aerosol bits 6–7 retained diagnostically and level 3 rejected |
| Prior-year CDL corn support | USDA CDL year Y-1, class 1, categorical nearest-neighbor |
| `EPSG:5070` at 30 m | `{ANALYSIS_CRS}` fixed `{ANALYSIS_RESOLUTION_METRES}` m target grid; exact transform still requires Iowa grid equivalence audit |
| Reflectance `bilinear` reprojection | Rasterio/GDAL bilinear warp on the frozen target transform |
| Categorical layers | nearest-neighbor warp |
| Per-UTC-day median then weekly median | `daily_then_weekly_median`, same-day S30/L30 retained |
| NDVI/EVI/NDMI/NBR2 | exact frozen formulas with zero denominators missing |
| mean/median/p10/p25/p75/p90/stdDev/count/IQR | unweighted finite target-cell reducers; percentile implementation must be compared before acceptance |
| QA and support reductions | opportunity, cloud/snow/water/shadow/aerosol and quality counts on the same target grid |
| Scene ledger | exact producer, CMR concept, stream, sensing, HLS processing, catalogue, support, and QA identities |
| `[W-7d,W)` and `[W-14d,W-7d)` | sensing-time membership with exclusive end; no future fill |
| missingness and aggregation | existing frozen `hls_phase4b` classifier, state rows, top-10/four-state weights and lag-safe changes |

Pixel origin/alignment, boundary inclusion, area treatment, and percentile behavior are acceptance-critical benchmark questions, not assumptions. Full production is forbidden until exhaustive Iowa 2020 comparison passes without material changes in science, QA state, or missingness.
""",
        encoding="utf-8",
    )


def run() -> int:
    """Replay authority, probe source access, and stop safely when auth is absent."""
    started = time.perf_counter()
    head = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    if head != HEAD_AUTHORITY or branch != "research":
        raise RuntimeError(f"Unexpected repository authority: {branch}@{head}")
    phase4a = replay_manifest(ROOT / "artifacts/phase4a/phase4a_manifest.json")
    if phase4a["status"] != "PASS":
        raise RuntimeError(f"Phase 4A replay failed: {phase4a['mismatches']}")
    benchmark_summary = json.loads(
        (ROOT / "artifacts/phase4b_performance_remediation/scientific_equivalence_summary.json").read_text(
            encoding="utf-8"
        )
    )
    if benchmark_summary.get("status") != "PASS" or benchmark_summary.get("reference_weekly_rows") != 28 or benchmark_summary.get("reference_scene_rows") != 2734:
        raise RuntimeError("Iowa 2020 benchmark authority is not the expected 28/2734 PASS")
    entry, stream = reference_entry()
    links = select_cmr_band_links(entry, stream)
    probe_url = links[required_hls_assets(stream)[0]]
    accessible, http_status = probe_protected_asset(probe_url)
    source_status = {
        "status": "PASS" if accessible else "BLOCKED_EARTHDATA_AUTHENTICATION_REQUIRED",
        "http_status": http_status,
        "probe_granule": entry["producer_granule_id"],
        "required_band_count": len(links),
        "credentials_persisted": False,
    }
    status = git("status", "--porcelain=v1")
    import hashlib

    precheck = {
        "recorded_utc": datetime.now(UTC).isoformat(),
        "head": head,
        "branch": branch,
        "porcelain_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "phase4a_replay": phase4a,
        "benchmark_authority_replay": "PASS_28_WEEKLY_2734_SCENES",
    }
    write_designs(precheck, source_status)
    cache = BoundedCache(CACHE, DiskBudget())
    disk = {
        "schema_version": 1,
        "normal_target_bytes": cache.budget.normal_cache_bytes,
        "hard_working_data_ceiling_bytes": cache.budget.hard_working_bytes,
        "emergency_free_disk_bytes": cache.budget.emergency_free_bytes,
        "current_working_bytes": cache.working_bytes(),
        "current_free_bytes": __import__("shutil").disk_usage(CACHE).free,
        "benchmark_peak_cache_bytes": None,
        "benchmark_peak_temporary_bytes": None,
        "benchmark_peak_total_bytes": None,
        "benchmark_not_run_reason": None if accessible else source_status["status"],
    }
    atomic_json(ARTIFACTS / "disk_budget.json", disk)
    benchmark = {
        "LOCAL_BACKEND_BENCHMARK_STATUS": "READY" if accessible else "BLOCKED",
        "LOCAL_VS_EE_EQUIVALENCE_STATUS": "NOT_RUN",
        "LOCAL_IOWA_2020_TOTAL_RUNTIME": None,
        "LOCAL_IOWA_2020_DOWNLOAD_GB": None,
        "LOCAL_IOWA_2020_PEAK_DISK_GB": None,
        "LOCAL_IOWA_2020_PEAK_RAM_GB": None,
        "PROJECTED_FULL_LOCAL_RUNTIME": None,
        "CURRENT_EE_PROJECTED_RUNTIME_HOURS": 84.25029460317461,
        "PRODUCTION_BACKEND_DECISION": "KEEP_V12FOURWEEK_RUNNING_PENDING_LOCAL_BENCHMARK",
        "bootstrap_runtime_seconds": time.perf_counter() - started,
        "source_access": source_status,
    }
    atomic_json(ARTIFACTS / "benchmark_status.json", benchmark)
    if not accessible:
        print("LOCAL_BACKEND_BENCHMARK_STATUS=BLOCKED")
        print("LOCAL_VS_EE_EQUIVALENCE_STATUS=NOT_RUN")
        print("PRODUCTION_BACKEND_DECISION=KEEP_V12FOURWEEK_RUNNING_PENDING_LOCAL_BENCHMARK")
        print("BLOCKER=EARTHDATA_AUTHENTICATION_REQUIRED")
        return 2
    print("LOCAL_BACKEND_BOOTSTRAP=PASS")
    return 0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    return argparse.ArgumentParser(description=__doc__).parse_args()


def main() -> None:
    """CLI entry point."""
    parse_args()
    raise SystemExit(run())


if __name__ == "__main__":
    main()
