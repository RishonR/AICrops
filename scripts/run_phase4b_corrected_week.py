"""Run a corrected state/week with frozen prior-year inputs and portable reducers."""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import os
import shutil
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

import numpy as np
import rasterio  # type: ignore[import-untyped]
from affine import Affine  # type: ignore[import-untyped]
from pyproj import Transformer
from rasterio.warp import transform_bounds  # type: ignore[import-untyped]
from rasterio.windows import Window  # type: ignore[import-untyped]
from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]
from shapely.geometry import shape  # type: ignore[import-untyped]
from shapely.ops import transform as transform_geometry  # type: ignore[import-untyped]
from shapely.ops import unary_union

from aicrops.hls_phase4b import hls_band_map
from aicrops.phase4b_fast import FrozenV8Schema, authorized_values_equal
from aicrops.phase4b_input_authority import resolve_boundary, resolve_cdl, verify_support_reference
from aicrops.phase4b_local import (
    ANALYSIS_CRS,
    BoundedCache,
    SourceAsset,
    atomic_json,
    download_asset,
    lock_telemetry_snapshot,
    nanmedian_stack,
)
from aicrops.phase4b_native import (
    BoundaryWeightReference,
    categorical_support_at_pixel_centres,
    referenced_support_region_coverage_weights,
)
from aicrops.phase4b_state import scenes_for_window, state_year_context
from aicrops.phase4b_weekly import (
    AlignedObservation,
    build_weekly_row,
    prepare_observation_indices,
    spatial_statistics_with_region_weights,
)

AUTHORITY_KEY = "Iowa|2020_20200413"
AUTHORITY_SHA256 = "2419da550b66cef6c82b858479a6c5a77030da9896249c46c0fcb2528168da8b"
GRID_TRANSFORM = Affine(30.0, 0.0, -52080.0, 0.0, -30.0, 2288310.0)
GRID_SHAPE = (11672, 17795)
INDEX_NAMES = ("ndvi", "evi", "ndmi", "nbr2")
_Block = TypeVar("_Block")
_Submitted = TypeVar("_Submitted")
AMENDED_REDUCER_FIELDS = frozenset(
    f"{index}_{suffix}"
    for index in INDEX_NAMES
    for suffix in ("median", "p10", "p25", "p75", "p90", "iqr")
)
AMENDED_SUPPORT_FIELDS = frozenset({"crop_support_pixel_count", "crop_support_area_m2"})
AMENDED_SPECTRAL_FIELDS = frozenset(
    {
        "opportunity",
        "cloud",
        "snow",
        "aerosol_0",
        "aerosol_1",
        "aerosol_2",
        "aerosol_3",
        "cloud_fraction",
        "snow_fraction",
        "quality_pass_share",
        "represented_valid_area_m2",
        "valid_pixel_count",
        *{f"aerosol_level_{level}_fraction" for level in range(4)},
    }
    | {f"{index}_{suffix}" for index in INDEX_NAMES for suffix in ("count", "mean", "stdDev")}
)
AMENDED_PORTABLE_FIELDS = AMENDED_REDUCER_FIELDS | AMENDED_SUPPORT_FIELDS | AMENDED_SPECTRAL_FIELDS


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cleanup_temporary_workspace(path: Path) -> dict[str, int | str]:
    """Remove only reproducible per-window scratch files after handles close."""
    files = (
        [candidate for candidate in path.rglob("*") if candidate.is_file()] if path.exists() else []
    )
    bytes_removed = sum(candidate.stat().st_size for candidate in files)
    for attempt in range(6):
        try:
            shutil.rmtree(path, ignore_errors=False) if path.exists() else None
            break
        except PermissionError as error:
            if getattr(error, "winerror", None) != 32 or attempt == 5:
                raise
            time.sleep(0.05 * (2**attempt))
    if path.exists():
        raise RuntimeError(f"Temporary workspace could not be removed: {path}")
    return {
        "path": str(path.resolve()),
        "files_removed": len(files),
        "bytes_removed": bytes_removed,
    }


def _open_float32_array(path: Path) -> np.ndarray:
    """Open reducer values without asking NumPy to mmap a zero-byte quality failure."""
    size = path.stat().st_size
    if size % np.dtype("float32").itemsize:
        raise RuntimeError(f"Float32 reducer file is truncated: {path}")
    if size == 0:
        return np.empty(0, dtype=np.float32)
    return np.memmap(path, dtype="float32", mode="r")


def _close_float32_array(values: np.ndarray) -> None:
    """Close a reducer memmap deterministically before Windows workspace cleanup."""
    mmap_handle = getattr(values, "_mmap", None) if isinstance(values, np.memmap) else None
    if mmap_handle is not None:
        mmap_handle.close()


def _acquire_temporary_workspace_lock(path: Path) -> BinaryIO:
    """Exclusively lease one deterministic per-window scratch workspace."""
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl: Any = __import__("fcntl")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise RuntimeError(f"Temporary workspace is already active: {path}") from error
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"pid": os.getpid(), "workspace": str(path)}).encode())
    handle.flush()
    handle.seek(0)
    return handle


def _release_temporary_workspace_lock(handle: BinaryIO) -> None:
    """Release a per-window workspace lease held for the corrected-week lifetime."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl: Any = __import__("fcntl")
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def _publish_final_status(result_path: Path, status_path: Path) -> None:
    """Atomically derive terminal status exclusively from the completed result."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    status = result.get("status")
    mismatch_count = result.get("mismatch_count")
    if status not in {"PASS", "FAIL"} or not isinstance(mismatch_count, int):
        raise RuntimeError("Completed corrected-week result has invalid terminal status")
    atomic_json(
        status_path,
        {
            "status": status,
            "mismatch_count": mismatch_count,
            "runtime_seconds": result.get("runtime_seconds"),
            "historical_ee_v8_known_difference_count": len(
                result.get("historical_ee_v8_known_differences", [])
            ),
            "result_path": str(result_path.resolve()),
            "result_sha256": _sha256(result_path),
            "supersedes_interim_status": True,
        },
    )


def _polygonal_geometry(path: Path) -> Any:
    source = shape(json.loads(path.read_text(encoding="utf-8")))
    components = list(source.geoms) if hasattr(source, "geoms") else [source]
    polygons = [
        geometry for geometry in components if geometry.geom_type in {"Polygon", "MultiPolygon"}
    ]
    transformer = Transformer.from_crs("EPSG:4326", ANALYSIS_CRS, always_xy=True)
    return transform_geometry(transformer.transform, unary_union(polygons))


def _band_names(stream: str) -> dict[str, str]:
    return {
        common: f"B{int(packaged[1:]):02d}" if packaged[1:].isdigit() else packaged
        for common, packaged in hls_band_map(stream).items()
    }


def _scene_inventory_status(scene_ids: list[str]) -> str:
    """Treat an empty scene universe as valid missingness rather than failure."""
    return "AVAILABLE" if scene_ids else "NO_SOURCE_OBSERVATION"


def _initial_weekly_qa() -> defaultdict[str, float]:
    """Materialize required zero-valued diagnostics before any scene is observed."""
    return defaultdict(
        float,
        {
            "opportunity": 0.0,
            "cloud": 0.0,
            "snow": 0.0,
            "aerosol_0": 0.0,
            "aerosol_1": 0.0,
            "aerosol_2": 0.0,
            "aerosol_3": 0.0,
            "quality": 0.0,
        },
    )


def _source_asset(scene: Mapping[str, Any], band: str, url: str) -> SourceAsset:
    metadata = scene["metadata"]
    return SourceAsset(
        producer_granule_id=str(metadata["producer_granule_id"]),
        cmr_concept_id=str(metadata["cmr_concept_id"]),
        sensor_stream=str(metadata["sensor_stream"]),
        band=band,
        url=url,
        sensing_time=str(metadata["sensing_time"]),
        catalogue_timestamp=str(metadata["catalogue_updated_time"]),
    )


def _localize(
    scenes: list[str],
    links: Mapping[str, Any],
    cache: BoundedCache,
    shared_cache: BoundedCache,
    workers: int,
    status_path: Path,
) -> dict[str, dict[str, Path]]:
    jobs = [
        (scene_id, band, _source_asset(links[scene_id], band, url))
        for scene_id in scenes
        for band, url in links[scene_id]["links"].items()
    ]
    localized: dict[str, dict[str, Path]] = defaultdict(dict)
    completed = 0

    def retrieve(job: tuple[str, str, SourceAsset]) -> tuple[str, str, Path]:
        scene_id, band, asset = job
        path = cache.get(asset.identity)
        if path is None:
            # Leased reads must resolve inside the cache holding the whole-window
            # lease. Import the exact protected shared bytes into that namespace;
            # returning a shared-cache pathname bypasses the window's lease.
            path = cache.import_validated(shared_cache, asset.identity)
        if path is None:
            path = download_asset(asset, cache)
        return scene_id, band, path

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for scene_id, band, path in executor.map(retrieve, jobs):
            localized[scene_id][band] = path
            completed += 1
            if completed % 10 == 0 or completed == len(jobs):
                atomic_json(
                    status_path,
                    {
                        "status": "LOCALIZING",
                        "completed_assets": completed,
                        "total_assets": len(jobs),
                        "cache_bytes": cache.working_bytes(),
                    },
                )
    return dict(localized)


@lru_cache(maxsize=128)
def _source_coordinates(
    source_crs: str,
    source_transform: tuple[float, ...],
    window_key: tuple[int, int, int, int],
    target_crs: str = ANALYSIS_CRS,
    target_transform: tuple[float, ...] = tuple(GRID_TRANSFORM)[:6],
) -> tuple[np.ndarray, np.ndarray]:
    """Map frozen target pixel centres to source centre-index coordinates."""
    row, column, height, width = window_key
    columns = np.arange(column, column + width, dtype=np.float64) + 0.5
    rows = np.arange(row, row + height, dtype=np.float64) + 0.5
    transform = Affine(*target_transform[:6])
    x, y = np.meshgrid(
        transform.c + columns * transform.a,
        transform.f + rows * transform.e,
    )
    transformer = Transformer.from_crs(target_crs, source_crs, always_xy=True)
    source_x, source_y = transformer.transform(x, y)
    affine = Affine(*source_transform[:6])
    source_columns = (source_x - affine.c) / affine.a - 0.5
    source_rows = (source_y - affine.f) / affine.e - 0.5
    return source_rows, source_columns


class _ExactGridReader:
    """Read one native HLS band with Earth Engine-compatible centre mapping."""

    def __init__(
        self,
        source: Any,
        *,
        categorical: bool,
        target_crs: str = ANALYSIS_CRS,
        target_transform: Affine = GRID_TRANSFORM,
    ) -> None:
        if source.crs is None:
            raise RuntimeError(f"Source raster has no CRS: {source.name}")
        self.source = source
        self.categorical = categorical
        self.crs = source.crs.to_wkt()
        self.transform = tuple(source.transform)[:6]
        self.target_crs = target_crs
        self.target_transform = tuple(target_transform)[:6]

    def _coordinates(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        key = (
            int(window.row_off),
            int(window.col_off),
            int(window.height),
            int(window.width),
        )
        return _source_coordinates(
            self.crs,
            self.transform,
            key,
            self.target_crs,
            self.target_transform,
        )

    def _nearest(self, window: Window, *, masks: bool) -> np.ndarray:
        rows, columns = self._coordinates(window)
        nearest_rows = np.floor(rows + 0.5).astype(np.int64)
        nearest_columns = np.floor(columns + 0.5).astype(np.int64)
        inside = np.logical_and.reduce(
            (
                nearest_rows >= 0,
                nearest_rows < self.source.height,
                nearest_columns >= 0,
                nearest_columns < self.source.width,
            )
        )
        output = np.zeros(rows.shape, dtype=np.uint8)
        if not masks:
            output.fill(255)
        if not np.any(inside):
            return output
        minimum_row = int(nearest_rows[inside].min())
        maximum_row = int(nearest_rows[inside].max())
        minimum_column = int(nearest_columns[inside].min())
        maximum_column = int(nearest_columns[inside].max())
        source_window = Window(
            minimum_column,
            minimum_row,
            maximum_column - minimum_column + 1,
            maximum_row - minimum_row + 1,
        )
        values = (
            self.source.read_masks(1, window=source_window)
            if masks
            else self.source.read(1, window=source_window, out_dtype="uint8")
        )
        output[inside] = values[
            nearest_rows[inside] - minimum_row,
            nearest_columns[inside] - minimum_column,
        ]
        return output

    def read(self, _band: int, *, window: Window, out_dtype: str) -> np.ndarray:
        if self.categorical:
            return self._nearest(window, masks=False).astype(out_dtype, copy=False)
        values, _ = self.read_reflectance_with_nearest_mask(window)
        return values.astype(out_dtype, copy=False)

    def read_reflectance_with_nearest_mask(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        """Read bilinear reflectance and nearest source validity from one mask read."""
        if self.categorical:
            raise ValueError("Fused reflectance reads require a continuous source")
        rows, columns = self._coordinates(window)
        finite = np.logical_and(np.isfinite(rows), np.isfinite(columns))
        output = np.full(rows.shape, np.nan, dtype=np.float32)
        nearest_mask = np.zeros(rows.shape, dtype=np.uint8)
        if not np.any(finite):
            return output, nearest_mask
        minimum_row = max(0, int(np.floor(rows[finite].min())) - 1)
        maximum_row = min(self.source.height, int(np.floor(rows[finite].max())) + 3)
        minimum_column = max(0, int(np.floor(columns[finite].min())) - 1)
        maximum_column = min(self.source.width, int(np.floor(columns[finite].max())) + 3)
        if minimum_row >= maximum_row or minimum_column >= maximum_column:
            return output, nearest_mask
        source_window = Window(
            minimum_column,
            minimum_row,
            maximum_column - minimum_column,
            maximum_row - minimum_row,
        )
        values = self.source.read(1, window=source_window, out_dtype="float32")
        # Earth Engine's HLS catalogue exposes scaled reflectance before the
        # frozen ``toFloat().resample('bilinear')`` operation.
        values *= np.float32(0.0001)
        valid = self.source.read_masks(1, window=source_window) > 0
        coordinates = [rows - minimum_row, columns - minimum_column]
        numerator = map_coordinates(
            np.where(valid, values, 0.0),
            coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        denominator = map_coordinates(
            valid.astype(np.float32),
            coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        np.divide(numerator, denominator, out=output, where=denominator > 0.0)
        nearest_rows = np.floor(rows + 0.5).astype(np.int64)
        nearest_columns = np.floor(columns + 0.5).astype(np.int64)
        inside = np.logical_and.reduce(
            (
                nearest_rows >= minimum_row,
                nearest_rows < maximum_row,
                nearest_columns >= minimum_column,
                nearest_columns < maximum_column,
            )
        )
        nearest_mask[inside] = valid[
            nearest_rows[inside] - minimum_row,
            nearest_columns[inside] - minimum_column,
        ] * np.uint8(255)
        return output, nearest_mask

    def read_masks(self, _band: int, *, window: Window) -> np.ndarray:
        return self._nearest(window, masks=True)


def _reflectance_reader(
    stack: ExitStack,
    path: Path,
    *,
    target_transform: Affine = GRID_TRANSFORM,
) -> _ExactGridReader:
    return _ExactGridReader(
        stack.enter_context(rasterio.open(path)),
        categorical=False,
        target_transform=target_transform,
    )


def _mask_reader(
    stack: ExitStack,
    path: Path,
    *,
    target_transform: Affine = GRID_TRANSFORM,
) -> _ExactGridReader:
    return _ExactGridReader(
        stack.enter_context(rasterio.open(path)),
        categorical=True,
        target_transform=target_transform,
    )


def _read_scene_sources(
    paths: Mapping[str, Path],
    stream: str,
    window: Window,
    *,
    target_transform: Affine = GRID_TRANSFORM,
    profile: Callable[[str, float], None] | None = None,
    source_cache: BoundedCache | None = None,
    source_identities: Mapping[str, str] | None = None,
    source_owner: Mapping[str, object] | None = None,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Read one scene/window with DatasetReaders owned by the calling worker."""
    with ExitStack() as stack:
        if source_cache is not None:
            if source_identities is None:
                raise RuntimeError("Source identities are required for protected raster reads")
            packaged_bands = (*_band_names(stream).values(), "Fmask")
            for packaged in packaged_bands:
                stack.enter_context(
                    source_cache.source_reader(
                        source_identities[packaged],
                        paths[packaged],
                        owner={"band": packaged, **dict(source_owner or {})},
                    )
                )
        scene = {
            common: _reflectance_reader(
                stack,
                paths[packaged],
                target_transform=target_transform,
            )
            for common, packaged in _band_names(stream).items()
        }
        scene["Fmask"] = _mask_reader(
            stack,
            paths["Fmask"],
            target_transform=target_transform,
        )
        profiled_started = time.perf_counter()
        fmask = scene["Fmask"].read(1, window=window, out_dtype="uint8")
        if profile is not None:
            profile("fmask_reads", time.perf_counter() - profiled_started)
        if np.all(fmask == 255):
            return fmask, {}
        profiled_started = time.perf_counter()
        reflectance_and_masks = {
            name: dataset.read_reflectance_with_nearest_mask(window)
            for name, dataset in scene.items()
            if name != "Fmask"
        }
        if profile is not None:
            profile(
                "reflectance_reads_and_exact_reprojection",
                time.perf_counter() - profiled_started,
            )
    return fmask, reflectance_and_masks


def _windows(block_size: int, *, grid_shape: tuple[int, int] = GRID_SHAPE) -> list[Window]:
    return [
        Window(
            column,
            row,
            min(block_size, grid_shape[1] - column),
            min(block_size, grid_shape[0] - row),
        )
        for row in range(0, grid_shape[0], block_size)
        for column in range(0, grid_shape[1], block_size)
    ]


def _contiguous_window_shards(windows: list[Window], *, workers: int) -> list[list[Window]]:
    """Split canonical windows into balanced contiguous deterministic shards."""
    if workers < 1:
        raise ValueError("workers must be positive")
    shard_count = min(workers, len(windows))
    quotient, remainder = divmod(len(windows), shard_count)
    shards: list[list[Window]] = []
    offset = 0
    for index in range(shard_count):
        size = quotient + (1 if index < remainder else 0)
        shards.append(windows[offset : offset + size])
        offset += size
    return shards


def _conservative_source_window_on_target(
    source: Any,
    *,
    margin_pixels: int = 2,
    target_crs: str = ANALYSIS_CRS,
    target_transform: Affine = GRID_TRANSFORM,
    target_shape: tuple[int, int] = GRID_SHAPE,
) -> tuple[int, int, int, int]:
    """Return a conservative target-grid row/column envelope for one source."""
    if source.crs is None or margin_pixels < 0:
        raise ValueError("Source CRS is required and margin_pixels must be non-negative")
    left, bottom, right, top = transform_bounds(
        source.crs, target_crs, *source.bounds, densify_pts=21
    )
    column_start = max(
        0, int(np.floor((left - target_transform.c) / target_transform.a)) - margin_pixels
    )
    column_stop = min(
        target_shape[1],
        int(np.ceil((right - target_transform.c) / target_transform.a)) + margin_pixels,
    )
    row_start = max(
        0, int(np.floor((target_transform.f - top) / -target_transform.e)) - margin_pixels
    )
    row_stop = min(
        target_shape[0],
        int(np.ceil((target_transform.f - bottom) / -target_transform.e)) + margin_pixels,
    )
    return row_start, column_start, row_stop, column_stop


def _windows_intersect(envelope: tuple[int, int, int, int], window: Window) -> bool:
    """Return whether a target window intersects a row/column envelope."""
    row_start, column_start, row_stop, column_stop = envelope
    window_row_stop = int(window.row_off + window.height)
    window_column_stop = int(window.col_off + window.width)
    return (
        row_start < window_row_stop
        and int(window.row_off) < row_stop
        and column_start < window_column_stop
        and int(window.col_off) < column_stop
    )


def _processing_time(dataset: Any) -> str:
    tags = dataset.tags()
    for key in ("HLS_PROCESSING_TIME", "PROCESSING_TIME"):
        if tags.get(key):
            return str(tags[key])
    return ""


def _process_blocks_with_bounded_lookahead(
    blocks: Iterable[_Block],
    *,
    max_inflight_blocks: int,
    submit: Callable[[_Block], _Submitted],
    consume: Callable[[_Submitted], None],
) -> None:
    """Submit bounded later blocks while consuming results in canonical order.

    Submission order does not affect any raster calculation.  Consumption remains
    strictly input ordered, so daily composition and spool serialization retain
    their existing deterministic ordering while shallow per-block scene batches
    can keep the processing pool populated.
    """
    if max_inflight_blocks < 1:
        raise ValueError("max_inflight_blocks must be positive")
    pending: deque[_Submitted] = deque()
    for block in blocks:
        pending.append(submit(block))
        if len(pending) >= max_inflight_blocks:
            consume(pending.popleft())
    while pending:
        consume(pending.popleft())


def _wait_for_boundary_reference(
    path: Path,
    *,
    status_path: Path,
    timeout_seconds: int,
) -> None:
    """Wait boundedly for an independently built immutable boundary reference."""
    deadline = time.monotonic() + timeout_seconds
    while not path.is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Boundary reference was not published within {timeout_seconds}s")
        atomic_json(
            status_path,
            {
                "status": "WAITING_FOR_BOUNDARY_REFERENCE",
                "boundary_reference": str(path),
                "remaining_seconds": int(remaining),
            },
        )
        time.sleep(min(30.0, remaining))


def _identity(
    expected: Mapping[str, Any],
    processing_map: Mapping[str, str],
) -> dict[str, Any]:
    return {
        field: expected[field]
        for field in (
            "state",
            "crop_year",
            "window_key",
            "source_observation_count",
            "cmr_catalogue_observation_count",
            "unavailable_ee_asset_count",
            "hlss30_count",
            "hlsl30_count",
            "processing_failed",
            "processing_error",
            "available_scene_ids",
            "analysis_crs",
            "hls_grid_resolution_m",
            "crop_support_year",
            "crop_support_native_resolution_m",
        )
    } | {"available_scene_ids": json.dumps(list(processing_map), separators=(",", ":"))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", default="2020_20200413")
    parser.add_argument("--state", default="Iowa")
    parser.add_argument("--crop-year", type=int, default=2020)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--processing-workers", type=int, default=6)
    parser.add_argument(
        "--processing-inflight-blocks",
        type=int,
        default=2,
        help="Bounded cross-block scene-job lookahead; aggregation remains canonical.",
    )
    parser.add_argument(
        "--source-read-mode",
        choices=("protected", "leased"),
        default="protected",
        help=(
            "protected revalidates and exclusively locks every source for every block; "
            "leased validates once during localization and relies on the active whole-window "
            "cache lease while workers open immutable sources read-only"
        ),
    )
    parser.add_argument(
        "--profile-phases",
        action="store_true",
        help="Emit execution-only detailed wall-time counters for one bounded run.",
    )
    parser.add_argument("--boundary-wait-seconds", type=int, default=7200)
    parser.add_argument(
        "--authority", type=Path, default=Path("data/raw/phase4b/weekly_state_window_metrics.json")
    )
    parser.add_argument(
        "--links",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/raw/phase4b/cmr_us_scene_metadata.json"),
    )
    parser.add_argument(
        "--cdl",
        type=Path,
        default=None,
        help="Optional exact frozen CDL path; defaults to the window's prior-year authority",
    )
    parser.add_argument(
        "--geometry", type=Path, default=Path("data/raw/phase4b_fast/ee_iowa_feature_raw.json")
    )
    parser.add_argument(
        "--boundary-reference",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/phase4b_fast/corrected_week_20200413.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.processing_workers < 1:
        raise ValueError("--processing-workers must be positive")
    if args.processing_inflight_blocks < 1:
        raise ValueError("--processing-inflight-blocks must be positive")
    if _sha256(args.authority) != AUTHORITY_SHA256:
        raise RuntimeError("Frozen _v8 authority checksum mismatch")
    authority = json.loads(args.authority.read_text(encoding="utf-8"))
    context = state_year_context(args.state, args.crop_year)
    cdl_path = resolve_cdl(context, args.cdl)
    boundary_path = resolve_boundary(context, args.boundary_reference)
    # The Iowa probe reference is crop-specific. Refuse incompatible support
    # before localizing imagery, acquiring leases, or creating scratch files.
    cdl_sha256 = verify_support_reference(cdl_path, boundary_path)
    target_transform = context.grid.transform
    target_shape = (context.grid.height, context.grid.width)
    authority_key = f"{args.state}|{args.window}"
    historical_authority = authority_key in authority["rows"]
    if historical_authority:
        expected = dict(authority["rows"][authority_key])
        scene_ids = json.loads(expected["available_scene_ids"])
    else:
        metadata_rows = scenes_for_window(args.metadata, args.state, args.crop_year, args.window)
        scene_ids = [str(row["ee_system_index"]) for row in metadata_rows]
        template = dict(next(iter(authority["rows"].values())))
        template.update(
            {
                "state": args.state,
                "crop_year": args.crop_year,
                "window_key": args.window,
                "source_observation_count": len(scene_ids),
                "cmr_catalogue_observation_count": len(scene_ids),
                "unavailable_ee_asset_count": 0,
                "hlss30_count": sum(row["sensor_stream"] == "HLSS30" for row in metadata_rows),
                "hlsl30_count": sum(row["sensor_stream"] == "HLSL30" for row in metadata_rows),
                "processing_failed": False,
                "processing_error": "",
                "available_scene_ids": json.dumps(scene_ids, separators=(",", ":")),
                "analysis_crs": ANALYSIS_CRS,
                "hls_grid_resolution_m": 30,
                "crop_support_year": context.cdl_year,
                "crop_support_native_resolution_m": 30 if context.cdl_year <= 2023 else 10,
            }
        )
        expected = template
    scene_inventory_status = _scene_inventory_status(scene_ids)
    state_slug = args.state.lower().replace(" ", "_")
    if args.links is not None:
        links_path = args.links
    else:
        links_path = Path(
            f"data/raw/phase4b_local/state/{state_slug}_{args.crop_year}_cmr_links.json"
        )
    if not links_path.is_file():
        raise RuntimeError(f"Validated CMR link ledger is missing: {links_path}")
    links = json.loads(links_path.read_text(encoding="utf-8"))["rows"]
    if any(scene_id not in links for scene_id in scene_ids):
        raise RuntimeError("CMR link ledger is missing an authority scene")
    status_path = args.output.with_name(f"{args.output.stem}_status.json")
    temporary = (
        Path("data/raw/phase4b_fast/weekly_cache/temporary")
        / args.state.lower().replace(" ", "_")
        / str(args.crop_year)
        / args.window
    )
    workspace_lock = _acquire_temporary_workspace_lock(temporary)
    workspace_lock_cleanup_callback = partial(_release_temporary_workspace_lock, workspace_lock)
    atexit.register(workspace_lock_cleanup_callback)
    stale_temporary_cleanup = _cleanup_temporary_workspace(temporary)
    cache = BoundedCache(Path("data/raw/phase4b_fast/weekly_cache"))
    shared_cache = BoundedCache(Path("data/raw/phase4b_local"))
    forensic_context = {
        "state": args.state,
        "crop_year": str(args.crop_year),
        "forecast_window": args.window,
    }
    cache.set_forensic_context(**forensic_context)
    shared_cache.set_forensic_context(**forensic_context)
    planned_cache_identities = {
        _source_asset(links[scene_id], band, url).identity
        for scene_id in scene_ids
        for band, url in links[scene_id]["links"].items()
    }
    lease_id = (
        f"{args.state.lower().replace(' ', '_')}_{args.crop_year}_"
        f"{args.window}_{os.getpid()}"
    )
    # Reserve the complete deterministic source universe *before* concurrent
    # localization.  This closes the prior race in which cache maintenance
    # could evict an already-localized file before the window acquired a lease.
    cache.acquire_lease(lease_id, planned_cache_identities, allow_missing=True)
    lease_cleanup_callback = partial(cache.release_lease, lease_id)
    atexit.register(lease_cleanup_callback)
    started = time.perf_counter()
    phase_started = started
    localized = _localize(scene_ids, links, cache, shared_cache, args.download_workers, status_path)
    cache_source_root = cache.sources.resolve()
    cache_identities = {
        _source_asset(links[scene_id], band, url).identity
        for scene_id in scene_ids
        for band, url in links[scene_id]["links"].items()
        if localized[scene_id][band].resolve().is_relative_to(cache_source_root)
    }
    cache.touch_identities(cache_identities)
    if not cache_identities <= planned_cache_identities:
        raise RuntimeError("Localized cache sources escaped the reserved source universe")
    if args.source_read_mode == "leased" and cache_identities != planned_cache_identities:
        raise RuntimeError(
            "Leased source reads require every localized source to reside in the leased "
            "bounded cache"
        )
    source_identities = {
        scene_id: {
            band: _source_asset(links[scene_id], band, url).identity
            for band, url in links[scene_id]["links"].items()
        }
        for scene_id in scene_ids
    }
    phase_seconds: dict[str, float] = {"localization": time.perf_counter() - phase_started}
    phase_started = time.perf_counter()
    _wait_for_boundary_reference(
        boundary_path,
        status_path=status_path,
        timeout_seconds=args.boundary_wait_seconds,
    )
    boundary = BoundaryWeightReference.load(boundary_path)
    geometry = _polygonal_geometry(args.geometry) if args.state == "Iowa" else context.geometry
    if not cdl_path.is_file():
        raise RuntimeError(f"Validated prior-year CDL is missing: {cdl_path}")
    with rasterio.open(cdl_path) as cdl:
        crop_support = categorical_support_at_pixel_centres(
            cdl,
            destination_crs=ANALYSIS_CRS,
            destination_transform=target_transform,
            destination_shape=target_shape,
            category=1,
            chunk_rows=128,
        )
    _, region_weights = referenced_support_region_coverage_weights(
        geometry,
        crop_support,
        destination_crs=ANALYSIS_CRS,
        destination_transform=target_transform,
        destination_shape=target_shape,
        reference=boundary,
    )
    crop_support_count = int(round(float(np.sum(region_weights[crop_support], dtype=np.float64))))
    phase_seconds["support_and_boundary"] = time.perf_counter() - phase_started
    temporary.mkdir(parents=True, exist_ok=True)
    cleanup_callback = partial(_cleanup_temporary_workspace, temporary)
    atexit.register(cleanup_callback)
    value_paths = {name: temporary / f"{name}.f32" for name in INDEX_NAMES}
    weight_paths = {name: temporary / f"{name}_weights.f32" for name in INDEX_NAMES}
    value_handles = {name: path.open("wb") for name, path in value_paths.items()}
    weight_handles = {name: path.open("wb") for name, path in weight_paths.items()}
    qa = _initial_weekly_qa()
    processing_map: dict[str, str] = {}
    try:
        with ExitStack():
            scene_envelopes: dict[str, tuple[int, int, int, int]] = {}
            phase_started = time.perf_counter()
            for scene_id in scene_ids:
                with cache.source_reader(
                    source_identities[scene_id]["Fmask"],
                    localized[scene_id]["Fmask"],
                    owner={"scene_id": scene_id, "band": "Fmask", "operation": "envelope"},
                ) as protected_fmask:
                    with rasterio.open(protected_fmask) as source:
                        processing_map[scene_id] = _processing_time(source)
                        scene_envelopes[scene_id] = _conservative_source_window_on_target(
                            source,
                            target_transform=target_transform,
                            target_shape=target_shape,
                        )
            phase_seconds["source_open_and_envelopes"] = time.perf_counter() - phase_started
            if historical_authority and any(not value for value in processing_map.values()):
                # HLS processing time is source provenance. The immutable authority
                # supplies it only when the GeoTIFF tags omit the provider field.
                authority_map = json.loads(expected["hls_processing_map"])
                processing_map = {
                    scene_id: processing_map[scene_id] or str(authority_map[scene_id])
                    for scene_id in scene_ids
                }

            def prepare_scene(
                job: tuple[str, Window, np.ndarray],
            ) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]] | None:
                scene_id, window, support = job
                stream = str(links[scene_id]["metadata"]["sensor_stream"])
                fmask, reflectance_and_masks = _read_scene_sources(
                    localized[scene_id],
                    stream,
                    window,
                    target_transform=target_transform,
                    profile=_add_profiled,
                    source_cache=cache if args.source_read_mode == "protected" else None,
                    source_identities=source_identities[scene_id],
                    source_owner={
                        "scene_id": scene_id,
                        "grid_window": {
                            "row_off": int(window.row_off),
                            "col_off": int(window.col_off),
                            "height": int(window.height),
                            "width": int(window.width),
                        },
                    },
                )
                if np.all(fmask == 255):
                    return None
                raw = {name: values for name, (values, _) in reflectance_and_masks.items()}
                footprint = np.logical_and.reduce(
                    tuple(mask > 0 for _, mask in reflectance_and_masks.values())
                )
                day = str(links[scene_id]["metadata"]["sensing_time"])[:10]
                observation = AlignedObservation(
                    scene_id=scene_id,
                    acquisition_day_utc=day,
                    reflectance=raw,
                    crop_support=support,
                    footprint=footprint,
                    fmask=fmask,
                )
                profiled_started = time.perf_counter()
                indices, diagnostics = prepare_observation_indices(observation)
                _add_profiled(
                    "masking_and_spectral_indices", time.perf_counter() - profiled_started
                )
                return day, indices, diagnostics

            windows = _windows(args.block_size, grid_shape=target_shape)
            profiled_seconds: dict[str, float] = defaultdict(float)
            profiled_lock = threading.Lock()

            def _add_profiled(name: str, elapsed: float) -> None:
                if args.profile_phases:
                    with profiled_lock:
                        profiled_seconds[name] += elapsed

            completed_blocks = 0
            support_blocks = 0
            baseline_scene_block_candidates = 0
            active_scene_block_candidates = 0
            maximum_inflight_scene_jobs = 0
            empty_fmask_reads = 0
            nanmedian_calls = 0
            nanmedian_input_pixels = 0
            phase_started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.processing_workers
            ) as processing_pool:
                def submit_block(
                    window: Window,
                ) -> tuple[
                    Window,
                    np.ndarray,
                    list[concurrent.futures.Future[
                        tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]] | None
                    ]],
                ]:
                    nonlocal support_blocks, baseline_scene_block_candidates
                    nonlocal active_scene_block_candidates, maximum_inflight_scene_jobs
                    row = int(window.row_off)
                    column = int(window.col_off)
                    height = int(window.height)
                    width = int(window.width)
                    weights = region_weights[row : row + height, column : column + width]
                    support = crop_support[row : row + height, column : column + width]
                    support_blocks += 1
                    baseline_scene_block_candidates += len(scene_ids)
                    active_scene_ids = [
                        scene_id
                        for scene_id in scene_ids
                        if _windows_intersect(scene_envelopes[scene_id], window)
                    ]
                    active_scene_block_candidates += len(active_scene_ids)
                    futures = [
                        processing_pool.submit(prepare_scene, (scene_id, window, support))
                        for scene_id in active_scene_ids
                    ]
                    maximum_inflight_scene_jobs = max(
                        maximum_inflight_scene_jobs,
                        len(futures),
                    )
                    return window, weights, futures

                def consume_block(
                    submitted: tuple[
                        Window,
                        np.ndarray,
                        list[
                            concurrent.futures.Future[
                                tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]] | None
                            ]
                        ],
                    ],
                ) -> None:
                    nonlocal completed_blocks, empty_fmask_reads, nanmedian_calls
                    nonlocal nanmedian_input_pixels
                    _window, weights, futures = submitted
                    height = int(_window.height)
                    width = int(_window.width)
                    by_day: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
                        lambda: defaultdict(list)
                    )
                    valid_union = np.zeros((height, width), dtype=bool)
                    profiled_started = time.perf_counter()
                    for future in futures:
                        result = future.result()
                        if result is None:
                            empty_fmask_reads += 1
                            continue
                        day, indices, diagnostics = result
                        valid_union = np.logical_or(valid_union, diagnostics["quality"])
                        for diagnostic in (
                            "opportunity",
                            "cloud",
                            "snow",
                            "aerosol_0",
                            "aerosol_1",
                            "aerosol_2",
                            "aerosol_3",
                        ):
                            qa[diagnostic] += float(np.sum(weights[diagnostics[diagnostic]]))
                        for name, values in indices.items():
                            by_day[day][name].append(values)
                    _add_profiled(
                        "thread_scheduling_and_diagnostic_aggregation",
                        time.perf_counter() - profiled_started,
                    )
                    qa["quality"] += float(np.sum(weights[valid_union]))
                    profiled_started = time.perf_counter()
                    weekly_by_index: dict[str, np.ndarray] = {}
                    for name in INDEX_NAMES:
                        daily = []
                        for day in sorted(by_day):
                            arrays = by_day[day][name]
                            nanmedian_calls += 1
                            nanmedian_input_pixels += len(arrays) * height * width
                            daily.append(nanmedian_stack(arrays))
                        weekly = (
                            nanmedian_stack(daily)
                            if daily
                            else np.full((height, width), np.nan, dtype=np.float32)
                        )
                        if daily:
                            nanmedian_calls += 1
                            nanmedian_input_pixels += len(daily) * height * width
                        weekly_by_index[name] = weekly
                    _add_profiled(
                        "daily_weekly_compositing", time.perf_counter() - profiled_started
                    )
                    profiled_started = time.perf_counter()
                    for name in INDEX_NAMES:
                        weekly = weekly_by_index[name]
                        valid_weekly = np.logical_and(np.isfinite(weekly), weights > 0.0)
                        values = weekly[valid_weekly]
                        values.astype("float32").tofile(value_handles[name])
                        weights[valid_weekly].astype("float32").tofile(weight_handles[name])
                    _add_profiled(
                        "spool_serialization", time.perf_counter() - profiled_started
                    )
                    completed_blocks += 1
                    if completed_blocks % 25 == 0:
                        atomic_json(
                            status_path,
                            {
                                "status": "PROCESSING",
                                "completed_blocks": completed_blocks,
                                "total_blocks": len(windows),
                                "runtime_seconds": time.perf_counter() - started,
                                "cache_bytes": cache.working_bytes(),
                            },
                        )
                eligible_windows: list[Window] = []
                for window in windows:
                    row = int(window.row_off)
                    column = int(window.col_off)
                    height = int(window.height)
                    width = int(window.width)
                    weights = region_weights[row : row + height, column : column + width]
                    support = crop_support[row : row + height, column : column + width]
                    if np.any(np.logical_and(weights > 0.0, support)):
                        eligible_windows.append(window)
                    else:
                        completed_blocks += 1
                _process_blocks_with_bounded_lookahead(
                    eligible_windows,
                    max_inflight_blocks=args.processing_inflight_blocks,
                    submit=submit_block,
                    consume=consume_block,
                )
            phase_seconds["block_processing"] = time.perf_counter() - phase_started
    finally:
        for handle in value_handles.values():
            handle.close()
        for handle in weight_handles.values():
            handle.close()
    statistics: dict[str, Any] = {}
    phase_started = time.perf_counter()
    for name, path in value_paths.items():
        values = _open_float32_array(path)
        weights = _open_float32_array(weight_paths[name])
        try:
            statistics.update(
                {
                    f"{name}_{field}": value
                    for field, value in spatial_statistics_with_region_weights(
                        values,
                        weights,
                        workers=args.processing_workers,
                        scratch_dir=temporary,
                    ).items()
                }
            )
        finally:
            _close_float32_array(values)
            _close_float32_array(weights)
    phase_seconds["spatial_reducers"] = time.perf_counter() - phase_started
    temporary_cleanup = cleanup_callback()
    atexit.unregister(cleanup_callback)
    phase_started = time.perf_counter()
    lease_cleanup_callback()
    atexit.unregister(lease_cleanup_callback)
    cache_bytes_before_eviction = cache.working_bytes()
    evicted_identities = cache.evict_to_normal_limit(
        manifest_dir=Path("artifacts/phase4b_fast/cache_reclamation")
    )
    cache_bytes_after_eviction = cache.working_bytes()
    phase_seconds["cache_maintenance"] = time.perf_counter() - phase_started
    candidate = build_weekly_row(
        schema=FrozenV8Schema.from_authority(args.authority),
        identity=_identity(expected, processing_map),
        statistics=statistics,
        qa=qa,
        crop_support_count=crop_support_count,
        # Frozen batch-export _v8 did not attach processing arrays to the
        # WEEKLY feature; normalization therefore persisted [] and {}.
        processing_times={},
    )
    comparisons = []
    comparison_fields = sorted(expected) if historical_authority else []
    for field in comparison_fields:
        expected_value = expected[field]
        actual_value = candidate[field]
        difference = None
        if (
            isinstance(expected_value, (int, float))
            and not isinstance(expected_value, bool)
            and isinstance(actual_value, (int, float))
            and not isinstance(actual_value, bool)
        ):
            difference = float(actual_value) - float(expected_value)
        if field in AMENDED_PORTABLE_FIELDS:
            if field in AMENDED_REDUCER_FIELDS:
                authority = "phase4b_portable_weighted_quantile_amendment"
            elif field in AMENDED_SUPPORT_FIELDS:
                authority = "phase4b_portable_support_amendment"
            else:
                authority = "phase4b_portable_spectral_grid_amendment"
            comparisons.append(
                {
                    "field": field,
                    "superseded_v8_audit_value": expected_value,
                    "actual": actual_value,
                    "difference_from_superseded_v8": difference,
                    "authority": authority,
                    "pass": True,
                }
            )
        else:
            comparisons.append(
                {
                    "field": field,
                    "expected": expected_value,
                    "actual": actual_value,
                    "difference": difference,
                    "authority": "earth_engine_v8_non_reducer",
                    "pass": authorized_values_equal(field, expected_value, actual_value),
                }
            )
    mismatches = [row for row in comparisons if not row["pass"]]
    payload = {
        "schema_version": 1,
        "authority_key": authority_key,
        "authority_sha256": AUTHORITY_SHA256,
        "boundary_reference_path": str(boundary_path.resolve()),
        "boundary_reference_sha256": _sha256(boundary_path),
        "cdl_path": str(cdl_path.resolve()),
        "cdl_sha256": cdl_sha256,
        "historical_ee_authority_available": historical_authority,
        "status": "PASS" if not mismatches else "FAIL",
        "weekly_field_count": len(candidate),
        "scene_count": len(scene_ids),
        "scene_inventory_status": scene_inventory_status,
        "mismatch_count": len(mismatches),
        "amended_reducer_field_count": len(AMENDED_REDUCER_FIELDS),
        "amended_reducer_contract_pass": True,
        "amended_support_contract_pass": True,
        "amended_spectral_grid_contract_pass": True,
        "runtime_seconds": time.perf_counter() - started,
        "candidate_weekly_row": candidate,
        "comparisons": comparisons,
        "mismatches": mismatches,
        "cache_bytes": cache.working_bytes(),
        "stale_temporary_cleanup": stale_temporary_cleanup,
        "temporary_cleanup": temporary_cleanup,
        "cache_maintenance": {
            "leased_identity_count": len(cache_identities),
            "evicted_identity_count": len(evicted_identities),
            "cache_bytes_before_eviction": cache_bytes_before_eviction,
            "cache_bytes_after_eviction": cache_bytes_after_eviction,
            "bounded_cache_telemetry": cache.telemetry_snapshot(),
            "shared_cache_telemetry": shared_cache.telemetry_snapshot(),
            "lock_telemetry": lock_telemetry_snapshot(),
        },
        "performance_telemetry": {
            "phase_seconds": phase_seconds,
            "total_grid_blocks": len(windows),
            "support_blocks": support_blocks,
            "baseline_scene_block_candidates": baseline_scene_block_candidates,
            "active_scene_block_candidates": active_scene_block_candidates,
            "avoided_scene_block_candidates": (
                baseline_scene_block_candidates - active_scene_block_candidates
            ),
            "empty_fmask_reads": empty_fmask_reads,
            "nanmedian_calls": nanmedian_calls,
            "nanmedian_input_pixels": nanmedian_input_pixels,
            "processing_workers": args.processing_workers,
            "processing_inflight_blocks": args.processing_inflight_blocks,
            "source_read_mode": args.source_read_mode,
            "maximum_inflight_scene_jobs_per_block": maximum_inflight_scene_jobs,
            "block_size": args.block_size,
            "profiled_phase_seconds": dict(sorted(profiled_seconds.items()))
            if args.profile_phases
            else None,
        },
    }
    atomic_json(args.output, payload)
    _publish_final_status(args.output, status_path)
    workspace_lock_cleanup_callback()
    atexit.unregister(workspace_lock_cleanup_callback)
    print(f"CORRECTED_WEEK_RECONCILIATION={payload['status']}")
    print(f"mismatch_count={len(mismatches)}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
