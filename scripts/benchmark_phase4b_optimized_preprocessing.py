"""Benchmark isolated Phase 4B scene preprocessing on the validated local HLS cache.

This script is read-only with respect to source imagery and never invokes Earth Engine.
It measures process-level scaling for the frozen reprojection, QA, reflectance, index,
CDL-mask, compositing, and reducer operations. It does not alter the Iowa reference run.
"""
# ruff: noqa: E501,E702 -- compact benchmark stage boundaries remain visible.

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from aicrops.phase4b_local import (
    ANALYSIS_CRS,
    compute_index_arrays,
    fmask_flags,
    scale_reflectance_array,
    spatial_statistics,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/phase4b_local"
OUT = ROOT / "artifacts/phase4b_local_backend/optimized_production_benchmark"
CDL = RAW / "sources/cdl/2019_30m_cdls.tif"
# Exact frozen Iowa grid recovered from TIGER 2018 STATEFP=19 through target_grid().
GRID_TRANSFORM = from_origin(-52080.0, 2288310.0, 30.0, 30.0)
GRID_WIDTH = 17795
GRID_HEIGHT = 11672
COMMON = {
    "HLSL30": {"blue": "B02", "green": "B03", "red": "B04", "nir": "B05", "swir1": "B06", "swir2": "B07"},
    "HLSS30": {"blue": "B02", "green": "B03", "red": "B04", "nir": "B8A", "swir1": "B11", "swir2": "B12"},
}


@dataclass(frozen=True)
class Job:
    scene: str
    stream: str
    paths: dict[str, str]
    window: tuple[int, int, int, int]


@dataclass
class Result:
    scene: str
    open_vrt_seconds: float
    source_read_reproject_seconds: float
    cdl_read_reproject_seconds: float
    fmask_seconds: float
    scaling_seconds: float
    index_seconds: float
    compositing_seconds: float
    reducer_seconds: float
    serialization_seconds: float
    total_seconds: float
    valid_pixels: int
    digest: str


def _stream(scene: str) -> str:
    return "HLSL30" if scene.startswith("HLS.L30") else "HLSS30"


def _window_for_scene(path: Path, block_size: int) -> tuple[int, int, int, int] | None:
    with rasterio.open(path) as source:
        bounds = transform_bounds(source.crs, ANALYSIS_CRS, *source.bounds, densify_pts=21)
    left, bottom, right, top = bounds
    col0 = max(0, int((left - GRID_TRANSFORM.c) // 30))
    col1 = min(GRID_WIDTH, int(np.ceil((right - GRID_TRANSFORM.c) / 30)))
    row0 = max(0, int((GRID_TRANSFORM.f - top) // 30))
    row1 = min(GRID_HEIGHT, int(np.ceil((GRID_TRANSFORM.f - bottom) / 30)))
    if col1 <= col0 or row1 <= row0:
        return None
    col = max(col0, min(col1 - block_size, (col0 + col1 - block_size) // 2))
    row = max(row0, min(row1 - block_size, (row0 + row1 - block_size) // 2))
    return col, row, min(block_size, col1 - col), min(block_size, row1 - row)


def cached_jobs(limit: int, block_size: int) -> list[Job]:
    index = json.loads((RAW / "state/source_index.json").read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, str]] = {}
    for identity, record in index.items():
        scene, band = identity.rsplit("|", 1)
        path = RAW / record["local_path"]
        if path.is_file() and path.stat().st_size == int(record["size_bytes"]):
            grouped.setdefault(scene, {})[band] = str(path)
    jobs: list[Job] = []
    for scene, paths in sorted(grouped.items()):
        stream = _stream(scene)
        required = set(COMMON[stream].values()) | {"Fmask"}
        if not required.issubset(paths):
            continue
        window = _window_for_scene(Path(paths["Fmask"]), block_size)
        if window is not None:
            jobs.append(Job(scene, stream, {band: paths[band] for band in required}, window))
        if len(jobs) >= limit:
            break
    if not jobs:
        raise RuntimeError("No complete cached HLS scenes intersect the frozen Iowa grid")
    return jobs


def process_job(job: Job) -> Result:
    started = time.perf_counter()
    window = Window(*job.window)
    opened = time.perf_counter()
    sources: list[Any] = []
    vrts: dict[str, Any] = {}
    cdl_source = cdl_vrt = None
    try:
        for common, band in COMMON[job.stream].items():
            source = rasterio.open(job.paths[band]); sources.append(source)
            vrts[common] = WarpedVRT(
                source, crs=ANALYSIS_CRS, transform=GRID_TRANSFORM,
                width=GRID_WIDTH, height=GRID_HEIGHT, resampling=Resampling.bilinear,
                src_nodata=-9999, nodata=-9999,
            )
        source = rasterio.open(job.paths["Fmask"]); sources.append(source)
        vrts["Fmask"] = WarpedVRT(
            source, crs=ANALYSIS_CRS, transform=GRID_TRANSFORM,
            width=GRID_WIDTH, height=GRID_HEIGHT, resampling=Resampling.nearest,
            src_nodata=255, nodata=255,
        )
        cdl_source = rasterio.open(CDL)
        cdl_vrt = WarpedVRT(
            cdl_source, crs=ANALYSIS_CRS, transform=GRID_TRANSFORM,
            width=GRID_WIDTH, height=GRID_HEIGHT, resampling=Resampling.nearest,
            src_nodata=cdl_source.nodata, nodata=cdl_source.nodata,
        )
        after_open = time.perf_counter()
        raw = {name: vrt.read(1, window=window) for name, vrt in vrts.items()}
        after_read = time.perf_counter()
        cdl = cdl_vrt.read(1, window=window)
        after_cdl = time.perf_counter()
        flags = fmask_flags(raw["Fmask"])
        after_fmask = time.perf_counter()
        scaled = {name: scale_reflectance_array(values) for name, values in raw.items() if name != "Fmask"}
        after_scale = time.perf_counter()
        indices = compute_index_arrays(scaled)
        support = cdl == 1
        quality = support & flags["quality"] & np.logical_and.reduce([np.isfinite(x) for x in scaled.values()])
        masked = {name: np.where(quality, values, np.nan).astype(np.float32) for name, values in indices.items()}
        after_index = time.perf_counter()
        # One observation has identical daily and weekly medians; copy preserves the
        # exact values while timing the immutable compositing boundary.
        composites = {name: values.copy() for name, values in masked.items()}
        after_composite = time.perf_counter()
        stats = {name: spatial_statistics(values) for name, values in composites.items()}
        after_reduce = time.perf_counter()
        encoded = json.dumps(stats, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        after_serialize = time.perf_counter()
    finally:
        for vrt in vrts.values():
            vrt.close()
        for source in sources:
            source.close()
        if cdl_vrt is not None:
            cdl_vrt.close()
        if cdl_source is not None:
            cdl_source.close()
    return Result(
        scene=job.scene,
        open_vrt_seconds=after_open - opened,
        source_read_reproject_seconds=after_read - after_open,
        cdl_read_reproject_seconds=after_cdl - after_read,
        fmask_seconds=after_fmask - after_cdl,
        scaling_seconds=after_scale - after_fmask,
        index_seconds=after_index - after_scale,
        compositing_seconds=after_composite - after_index,
        reducer_seconds=after_reduce - after_composite,
        serialization_seconds=after_serialize - after_reduce,
        total_seconds=after_serialize - started,
        valid_pixels=int(quality.sum()),
        digest=digest,
    )


class Monitor:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.cpu: list[float] = []
        self.peak_rss = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        parent = psutil.Process()
        while not self.stop.wait(0.2):
            self.cpu.append(psutil.cpu_percent(interval=None))
            processes = [parent, *parent.children(recursive=True)]
            total = 0
            for process in processes:
                try:
                    total += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_rss = max(self.peak_rss, total)


def run_level(jobs: list[Job], workers: int, reference: dict[str, str]) -> dict[str, Any]:
    disk0 = psutil.disk_io_counters(); net0 = psutil.net_io_counters()
    monitor = Monitor(); monitor.thread.start(); started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(process_job, jobs))
    elapsed = time.perf_counter() - started; monitor.stop.set(); monitor.thread.join()
    disk1 = psutil.disk_io_counters(); net1 = psutil.net_io_counters()
    mismatches = sum(reference[result.scene] != result.digest for result in results)
    fields = [field for field in asdict(results[0]) if field.endswith("_seconds")]
    return {
        "workers": workers,
        "jobs": len(jobs),
        "elapsed_seconds": elapsed,
        "scientific_units_per_hour": len(jobs) / elapsed * 3600,
        "average_total_cpu_percent": statistics.fmean(monitor.cpu) if monitor.cpu else None,
        "peak_ram_gib": monitor.peak_rss / 1024**3,
        "disk_read_mib_s": (disk1.read_bytes - disk0.read_bytes) / elapsed / 1024**2,
        "disk_write_mib_s": (disk1.write_bytes - disk0.write_bytes) / elapsed / 1024**2,
        "network_receive_mib_s": (net1.bytes_recv - net0.bytes_recv) / elapsed / 1024**2,
        "equivalence_mismatches": mismatches,
        **{f"sum_{field}": sum(getattr(result, field) for result in results) for field in fields},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--workers", default="1,2,4,6,8,12,16")
    args = parser.parse_args()
    jobs = cached_jobs(args.jobs, args.block_size)
    reference_results = [process_job(job) for job in jobs]
    reference = {result.scene: result.digest for result in reference_results}
    rows = [run_level(jobs, int(level), reference) for level in args.workers.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "recorded_utc": datetime.now(UTC).isoformat(),
        "source": "validated_existing_HLS_cache",
        "block_size": args.block_size,
        "jobs": len(jobs),
        "rows": rows,
        "reference_equivalence": (
            "parallel_vs_sequential_same_local_implementation_exact_digest_only"
        ),
        "active_iowa_process_modified": False,
        "earth_engine_touched": False,
    }
    temporary = OUT / "worker_scaling.json.part"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, OUT / "worker_scaling.json")
    with (OUT / "worker_scaling.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
