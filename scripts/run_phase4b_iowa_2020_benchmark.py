"""Run the resumable, non-EE Iowa-2020 Phase-4B raster benchmark.

The program discovers exact HLS v2 object links in NASA CMR, uses USDA's official
2019 CDL and the frozen 2018 TIGER/Line state boundary, and reads only bounded
EPSG:5070 30-m windows through rasterio WarpedVRT.  It never initializes Earth
Engine or changes an Earth Engine task.
"""
# ruff: noqa: E501,E701,E702 -- dense frozen-field mappings remain auditable in one place.

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import math
import os
import shutil
import time
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyogrio
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from shapely.geometry import mapping
from shapely.ops import transform as shape_transform

from aicrops.hls_phase4b import hls_band_map
from aicrops.phase4b_local import (
    ANALYSIS_CRS,
    BoundedCache,
    LocalBackendError,
    SourceAsset,
    atomic_json,
    compute_index_arrays,
    download_asset,
    fmask_flags,
    iter_grid_windows,
    scale_reflectance_array,
    select_cmr_band_links,
    spatial_statistics,
    target_grid,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/phase4b_local"
OUT = ROOT / "artifacts/phase4b_local_backend/iowa_2020_benchmark"
REFERENCE = ROOT / "data/raw/phase4b/weekly_state_window_metrics.json"
METADATA = ROOT / "data/raw/phase4b/cmr_us_scene_metadata.json"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
TIGER_URL = "https://www2.census.gov/geo/tiger/TIGER2018/STATE/tl_2018_us_state.zip"
CDL_SERVICE = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
INDEX_NAMES = ("ndvi", "evi", "ndmi", "nbr2")
STATS = ("mean", "median", "p10", "p25", "p75", "p90", "stdDev", "count", "iqr")


@dataclass
class Metrics:
    started_utc: str
    started_monotonic: float
    network_bytes: int = 0
    cmr_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    peak_cache_bytes: int = 0
    peak_temp_bytes: int = 0
    peak_rss_bytes: int = 0
    completed_windows: int = 0
    completed_scenes: int = 0
    all_nan_composite_calls: int = 0
    all_nan_composite_pixels: int = 0

    def sample(self) -> None:
        self.peak_rss_bytes = max(self.peak_rss_bytes, psutil.Process().memory_info().rss)
        self.peak_cache_bytes = max(self.peak_cache_bytes, tree_bytes(RAW / "sources"))
        self.peak_temp_bytes = max(self.peak_temp_bytes, tree_bytes(RAW / "temporary"))

    def payload(self, status: str) -> dict[str, Any]:
        self.sample()
        return asdict(self) | {
            "status": status,
            "runtime_seconds": time.perf_counter() - self.started_monotonic,
            "recorded_utc": datetime.now(UTC).isoformat(),
        }


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row})
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def download_small(url: str, destination: Path, metrics: Metrics) -> Path:
    if destination.is_file():
        metrics.cache_hits += 1
        return destination
    metrics.cache_misses += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with part.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk); metrics.network_bytes += len(chunk)
    os.replace(part, destination)
    return destination


def load_reference() -> tuple[dict[str, Any], dict[str, Any], dict[str, list[str]]]:
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    weekly = {k: v for k, v in data["rows"].items() if k.startswith("Iowa|2020_")}
    scenes = {k: v for k, v in data["scene_rows"].items() if k.startswith("Iowa|2020_")}
    if len(weekly) != 28 or len(scenes) != 2734:
        raise LocalBackendError(f"Frozen _v8 authority is not 28/2734: {len(weekly)}/{len(scenes)}")
    by_window: dict[str, list[str]] = defaultdict(list)
    for key in scenes:
        _, window, ee_id = key.split("|", 2)
        by_window[window].append(ee_id)
    return weekly, scenes, {k: sorted(v) for k, v in by_window.items()}


def frozen_metadata() -> dict[str, dict[str, Any]]:
    data = json.loads(METADATA.read_text(encoding="utf-8"))
    rows = [x for x in data["rows"] if x["state"] == "Iowa" and int(x["crop_year"]) == 2020]
    result = {x["ee_system_index"]: x for x in rows}
    if len(result) != 2734:
        raise LocalBackendError(f"Frozen Iowa metadata identity count is {len(result)}, not 2734")
    return result


def discover_links(rows: Mapping[str, Mapping[str, Any]], metrics: Metrics) -> dict[str, Any]:
    path = RAW / "state/iowa_2020_cmr_links.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"rows": {}}
    result: dict[str, Any] = dict(saved.get("rows", {}))
    session = requests.Session(); session.headers["User-Agent"] = "AICrops-Iowa-benchmark/1.0"
    for index, row in sorted(rows.items()):
        if index in result:
            metrics.cache_hits += 1; continue
        metrics.cache_misses += 1; metrics.cmr_requests += 1
        response = session.get(CMR, params={"concept_id": row["cmr_concept_id"]}, timeout=60)
        metrics.network_bytes += len(response.content); response.raise_for_status()
        entries = response.json()["feed"]["entry"]
        if len(entries) != 1 or entries[0].get("producer_granule_id") != row["producer_granule_id"]:
            raise LocalBackendError(f"CMR identity mismatch for {index}")
        links = select_cmr_band_links(entries[0], str(row["sensor_stream"]))
        result[index] = {"metadata": dict(row), "links": links}
        if len(result) % 25 == 0:
            atomic_json(path, {"schema_version": 1, "rows": result})
            atomic_json(OUT / "runtime_metrics.json", metrics.payload("DISCOVERING_CMR_LINKS"))
    atomic_json(path, {"schema_version": 1, "rows": result})
    return result


def official_inputs(metrics: Metrics) -> tuple[Path, Any]:
    # Reuse the already-running official full-US 2019 CDL download; never duplicate it.
    cdl_zip = RAW / "sources/cdl/2019_30m_cdls.zip"
    existing_part = RAW / "partials/2019_30m_cdls.zip.part"
    if not cdl_zip.exists() and existing_part.exists():
        # The prior curl writes this exact part. A valid ZIP central directory—not a
        # stable byte count—is completion evidence, so a temporarily stalled transfer
        # can never be published as source data.
        while True:
            try:
                with zipfile.ZipFile(existing_part) as candidate:
                    complete = candidate.testzip() is None
            except (zipfile.BadZipFile, OSError):
                complete = False
            if complete:
                break
            atomic_json(OUT / "runtime_metrics.json", metrics.payload("WAITING_FOR_EXISTING_CDL_DOWNLOAD"))
            time.sleep(30)
        os.replace(existing_part, cdl_zip)
    if not cdl_zip.exists():
        response = requests.get(CDL_SERVICE, params={"year": "2019", "fips": "19"}, timeout=60)
        metrics.network_bytes += len(response.content); response.raise_for_status()
        import re
        match = re.search(r"<returnURL>(https?://[^<]+)</returnURL>", response.text)
        if not match: raise LocalBackendError("Official CDL service supplied no URL")
        download_small(match.group(1), cdl_zip, metrics)
    cdl_tif = RAW / "sources/cdl/2019_30m_cdls.tif"
    if not cdl_tif.exists():
        with zipfile.ZipFile(cdl_zip) as archive:
            with archive.open("2019_30m_cdls.tif") as source, cdl_tif.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)

    tiger_zip = download_small(TIGER_URL, RAW / "sources/tiger2018/tl_2018_us_state.zip", metrics)
    tiger_dir = RAW / "sources/tiger2018/extracted"
    if not (tiger_dir / "tl_2018_us_state.shp").exists():
        tiger_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tiger_zip) as archive: archive.extractall(tiger_dir)
    frame = pyogrio.read_dataframe(tiger_dir / "tl_2018_us_state.shp", where="STATEFP='19'")
    if len(frame) != 1: raise LocalBackendError("TIGER 2018 Iowa STATEFP=19 was not unique")
    geom = frame.geometry.iloc[0]
    transformer = Transformer.from_crs(frame.crs, ANALYSIS_CRS, always_xy=True)
    return cdl_tif, shape_transform(transformer.transform, geom)


def common_name_map(stream: str) -> dict[str, str]:
    # hls_band_map returns common -> package spelling (B2 etc.); normalize zero padding.
    return {common: (f"B{int(band[1:]):02d}" if band[1:].isdigit() else band)
            for common, band in hls_band_map(stream).items()}


def vrt_for(
    stack: ExitStack,
    path: Path,
    grid: Any,
    resampling: Resampling,
    nodata: int | None = None,
) -> Any:
    source = stack.enter_context(rasterio.open(path))
    return stack.enter_context(WarpedVRT(source, crs=grid.crs, transform=grid.transform,
                                         width=grid.width, height=grid.height,
                                         resampling=resampling, src_nodata=nodata,
                                         nodata=nodata))


def localize_window_assets(
    ids: list[str], links: Mapping[str, Any], metrics: Metrics, workers: int = 4
) -> tuple[dict[str, dict[str, Path]], list[str]]:
    """Download one weekly scene universe using a bounded atomic cache."""
    cache = BoundedCache(RAW)
    jobs: list[tuple[str, str, SourceAsset]] = []
    for scene in ids:
        metadata = links[scene]["metadata"]
        for band, url in links[scene]["links"].items():
            asset = SourceAsset(
                producer_granule_id=str(metadata["producer_granule_id"]),
                cmr_concept_id=str(metadata["cmr_concept_id"]),
                sensor_stream=str(metadata["sensor_stream"]),
                band=band,
                url=url,
                sensing_time=str(metadata["sensing_time"]),
                catalogue_timestamp=str(metadata["catalogue_updated_time"]),
            )
            jobs.append((scene, band, asset))
    before = cache.working_bytes()

    def retrieve(job: tuple[str, str, SourceAsset]) -> tuple[str, str, SourceAsset, Path]:
        scene, band, asset = job
        return scene, band, asset, download_asset(asset, cache)

    localized: dict[str, dict[str, Path]] = defaultdict(dict)
    identities: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for scene, band, asset, path in executor.map(retrieve, jobs):
            localized[scene][band] = path
            identities.append(asset.identity)
            metrics.sample()
    metrics.network_bytes += max(0, cache.working_bytes() - before)
    return dict(localized), identities


def nanmedian(arrays: list[np.ndarray], metrics: Metrics) -> np.ndarray:
    stack = np.stack(arrays)
    all_nan = np.all(np.isnan(stack), axis=0)
    metrics.all_nan_composite_calls += 1
    metrics.all_nan_composite_pixels += int(all_nan.sum())
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0).astype(np.float32)


def process_window(window_key: str, ids: list[str], links: Mapping[str, Any], cdl_path: Path,
                   iowa: Any, grid: Any, block_size: int, metrics: Metrics) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    checkpoint = OUT / "checkpoints" / f"{window_key}.json"
    if checkpoint.exists():
        payload = json.loads(checkpoint.read_text(encoding="utf-8")); metrics.cache_hits += 1
        return payload["weekly"], payload["scenes"]
    metrics.cache_misses += 1
    localized, cache_identities = localize_window_assets(ids, links, metrics)
    temp_root = RAW / "temporary" / window_key; temp_root.mkdir(parents=True, exist_ok=True)
    value_files = {name: temp_root / f"{name}.f32" for name in INDEX_NAMES}
    handles = {name: value_files[name].open("wb") for name in INDEX_NAMES}
    qa = defaultdict(int); scene_qa = {scene: defaultdict(int) for scene in ids}
    scene_meta = {scene: links[scene]["metadata"] for scene in ids}
    try:
        with ExitStack() as stack, rasterio.open(cdl_path) as cdl_src:
            cdl_vrt = stack.enter_context(WarpedVRT(cdl_src, crs=grid.crs, transform=grid.transform,
                width=grid.width, height=grid.height, resampling=Resampling.nearest, src_nodata=cdl_src.nodata,
                nodata=cdl_src.nodata))
            vrts: dict[str, dict[str, Any]] = {}
            for scene in ids:
                stream = scene_meta[scene]["sensor_stream"]; names = common_name_map(stream)
                vrts[scene] = {common: vrt_for(stack, localized[scene][band], grid,
                                Resampling.bilinear, -9999) for common, band in names.items()}
                vrts[scene]["Fmask"] = vrt_for(stack, localized[scene]["Fmask"], grid,
                                                Resampling.nearest, 255)
            for number, win in enumerate(iter_grid_windows(grid, block_size), 1):
                transform = rasterio.windows.transform(win, grid.transform)
                state = geometry_mask([mapping(iowa)], out_shape=(int(win.height), int(win.width)),
                                      transform=transform, invert=True, all_touched=False)
                if not state.any(): continue
                cdl = cdl_vrt.read(1, window=win); support = state & (cdl == 1)
                if not support.any(): continue
                qa["crop_support_pixel_count"] += int(support.sum())
                by_index: dict[str, dict[str, list[np.ndarray]]] = {x: defaultdict(list) for x in INDEX_NAMES}
                for scene in ids:
                    raw = {name: vrt.read(1, window=win) for name, vrt in vrts[scene].items()}
                    flags = fmask_flags(raw["Fmask"]); scaled = {k: scale_reflectance_array(v) for k,v in raw.items() if k != "Fmask"}
                    finite = np.logical_and.reduce([np.isfinite(v) for v in scaled.values()])
                    quality = support & finite & flags["quality"]
                    reject = support & ~flags["quality"]
                    sq = scene_qa[scene]; opp = int(support.sum())
                    sq["crop_support_pixel_count"] += opp; sq["quality_pass_pixel_count"] += int(quality.sum())
                    sq["reject_any_pixel_count"] += int(reject.sum()); sq["cloud_pixel_count"] += int((support & flags["cloud"]).sum())
                    sq["adjacent_pixel_count"] += int((support & flags["adjacent"]).sum()); sq["shadow_pixel_count"] += int((support & flags["shadow"]).sum())
                    sq["snow_pixel_count"] += int((support & flags["snow"]).sum()); sq["water_pixel_count"] += int((support & flags["water"]).sum())
                    sq["high_aerosol_pixel_count"] += int((support & (flags["aerosol"] == 3)).sum())
                    sq["moderate_aerosol_pixel_count"] += int((support & (flags["aerosol"] == 2)).sum())
                    indices = compute_index_arrays(scaled); day = scene_meta[scene]["sensing_time"][:10]
                    for name, values in indices.items(): by_index[name][day].append(np.where(quality, values, np.nan))
                    qa["opportunity"] += opp
                    qa["cloud"] += int((support & (flags["cloud"] | flags["adjacent"] | flags["shadow"])).sum())
                    qa["snow"] += int((support & flags["snow"]).sum()); qa["water"] += int((support & flags["water"]).sum())
                    for level in range(4): qa[f"aerosol_{level}"] += int((support & (flags["aerosol"] == level)).sum())
                    qa["quality"] += int(quality.sum())
                for name in INDEX_NAMES:
                    daily = [nanmedian(by_index[name][day], metrics) for day in sorted(by_index[name])]
                    weekly = nanmedian(daily, metrics); finite = weekly[np.isfinite(weekly)]
                    finite.astype("float32").tofile(handles[name])
                if number % 10 == 0:
                    metrics.sample(); atomic_json(OUT / "runtime_metrics.json", metrics.payload(f"PROCESSING_{window_key}"))
    finally:
        for handle in handles.values(): handle.close()
    weekly: dict[str, Any] = {"record_type":"WEEKLY", "state":"Iowa", "crop_year":2020,
        "window_key":window_key, "analysis_crs":ANALYSIS_CRS, "hls_grid_resolution_m":30,
        "crop_support_year":2019, "crop_support_native_resolution_m":30,
        "source_observation_count":len(ids), "cmr_catalogue_observation_count":len(ids),
        "available_scene_ids":json.dumps(ids,separators=(",",":")),
        "hlsl30_count":sum(scene_meta[x]["sensor_stream"]=="HLSL30" for x in ids),
        "hlss30_count":sum(scene_meta[x]["sensor_stream"]=="HLSS30" for x in ids),
        "crop_support_pixel_count":qa["crop_support_pixel_count"],
        "crop_support_area_m2":qa["crop_support_pixel_count"]*900,
        "opportunity":qa["opportunity"], "cloud":qa["cloud"], "snow":qa["snow"]}
    weekly["quality_pass_share"] = qa["quality"] / qa["opportunity"] if qa["opportunity"] else None
    weekly["cloud_fraction"] = qa["cloud"] / qa["opportunity"] if qa["opportunity"] else None
    weekly["snow_fraction"] = qa["snow"] / qa["opportunity"] if qa["opportunity"] else None
    for level in range(4):
        weekly[f"aerosol_{level}"] = qa[f"aerosol_{level}"]
        weekly[f"aerosol_level_{level}_fraction"] = qa[f"aerosol_{level}"]/qa["opportunity"] if qa["opportunity"] else None
    for name, path in value_files.items():
        values = np.memmap(path, dtype="float32", mode="r")
        weekly.update({f"{name}_{k}":v for k,v in spatial_statistics(values).items()})
        del values
    weekly["valid_pixel_count"] = weekly["ndvi_count"]
    weekly["represented_valid_area_m2"] = weekly["valid_pixel_count"]*900
    scene_rows=[]
    for scene in ids:
        m=scene_meta[scene]; q=scene_qa[scene]; opp=q["crop_support_pixel_count"]
        scene_rows.append({"record_type":"SCENE","state":"Iowa","crop_year":2020,"window_key":window_key,
            "ee_system_index":scene,"scene_granule_identity":m["producer_granule_id"],"producer_granule_id":m["producer_granule_id"],
            "cmr_concept_id":m["cmr_concept_id"],"sensor_stream":m["sensor_stream"],"sensing_time":m["sensing_time"],
            "catalogue_timestamp":m["catalogue_updated_time"],"catalog_cloud_coverage_percent":m["cmr_cloud_cover_percent"],
            **q,"valid_pixel_count":q["quality_pass_pixel_count"],"crop_support_area_m2":opp*900,
            "represented_valid_area_m2":q["quality_pass_pixel_count"]*900,
            "quality_pass_share":q["quality_pass_pixel_count"]/opp if opp else None,
            "cloud_fraction":q["cloud_pixel_count"]/opp if opp else None,
            "snow_fraction":q["snow_pixel_count"]/opp if opp else None})
    atomic_json(checkpoint, {"weekly":weekly,"scenes":scene_rows})
    shutil.rmtree(temp_root, ignore_errors=True)
    BoundedCache(RAW).evict_identities(cache_identities)
    gc.collect()
    return weekly, scene_rows


def compare(local: Mapping[str, Mapping[str, Any]], reference: Mapping[str, Mapping[str, Any]], record_type: str) -> list[dict[str, Any]]:
    rows=[]; keys=sorted(set(local)|set(reference))
    for key in keys:
        a=local.get(key); e=reference.get(key)
        if a is None or e is None:
            rows.append({"record_type":record_type,"row_key":key,"field":"__key__","expected":e is not None,"actual":a is not None,"absolute_difference":None,"equal":False}); continue
        for field in sorted(set(a)|set(e)):
            ev,av=e.get(field),a.get(field); diff=None
            if isinstance(ev,(int,float)) and not isinstance(ev,bool) and isinstance(av,(int,float)) and not isinstance(av,bool):
                diff=abs(float(ev)-float(av)) if math.isfinite(float(ev)) and math.isfinite(float(av)) else None
                equal=(diff == 0.0)
            else: equal=(ev==av)
            rows.append({"record_type":record_type,"row_key":key,"field":field,"expected":ev,"actual":av,"absolute_difference":diff,"equal":equal})
    return rows


def run(block_size: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True); (RAW/"state").mkdir(parents=True,exist_ok=True)
    (OUT / "failure.json").unlink(missing_ok=True)
    metrics=Metrics(datetime.now(UTC).isoformat(),time.perf_counter())
    atomic_json(OUT/"runtime_metrics.json",metrics.payload("STARTED"))
    weekly_ref, scene_ref, by_window=load_reference(); metadata=frozen_metadata()
    links=discover_links(metadata,metrics)
    if set(metadata) != set(links): raise LocalBackendError("Exact CMR link universe is incomplete")
    cdl,iowa=official_inputs(metrics); grid=target_grid(tuple(iowa.bounds))
    weekly_rows=[]; scene_rows=[]
    for window_key in sorted(by_window):
        weekly,scenes=process_window(window_key,by_window[window_key],links,cdl,iowa,grid,block_size,metrics)
        weekly_rows.append(weekly); scene_rows.extend(scenes)
        metrics.completed_windows=len(weekly_rows); metrics.completed_scenes=len(scene_rows)
        write_csv(OUT/"iowa_2020_weekly_metrics.csv",weekly_rows); write_csv(OUT/"iowa_2020_scene_ledger.csv",scene_rows)
        atomic_json(OUT/"runtime_metrics.json",metrics.payload("RUNNING"))
    local_w={f"Iowa|{x['window_key']}":x for x in weekly_rows}
    local_s={f"Iowa|{x['window_key']}|{x['ee_system_index']}":x for x in scene_rows}
    differences=compare(local_w,weekly_ref,"WEEKLY")+compare(local_s,scene_ref,"SCENE")
    write_csv(OUT/"iowa_2020_vs_v8_exhaustive_differences.csv",differences)
    key_ok=set(local_w)==set(weekly_ref) and set(local_s)==set(scene_ref)
    mismatches=sum(not x["equal"] for x in differences); numeric=sum(x["absolute_difference"] is not None for x in differences)
    summary={"status":"COMPLETE","exact_key_universe":key_ok,"weekly_rows":len(local_w),"scene_rows":len(local_s),
             "exhaustive_field_comparisons":len(differences),"numeric_comparisons":numeric,"non_exact_fields":mismatches,
             "runtime":metrics.payload("COMPLETE"),"earth_engine_used":False,"earth_engine_tasks_touched":False}
    atomic_json(OUT/"benchmark_summary.json",summary)
    (OUT/"benchmark_report.md").write_text("# Iowa 2020 local benchmark\n\n"+"\n".join(f"- **{k}**: `{v}`" for k,v in summary.items() if k!="runtime")+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2)); return 0


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--block-size",type=int,default=256)
    args=parser.parse_args()
    try: raise SystemExit(run(args.block_size))
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True)
        atomic_json(OUT/"failure.json",{"recorded_utc":datetime.now(UTC).isoformat(),"type":type(error).__name__,"message":str(error)})
        raise

if __name__=="__main__": main()
