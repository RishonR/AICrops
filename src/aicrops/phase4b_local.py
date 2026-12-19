"""Local, bounded, target-blind raster-processing contracts for Phase 4B.

This module contains no Earth Engine calls.  It provides deterministic source-file
selection, atomic caching, disk guards, frozen raster mathematics, and resumability
primitives used by the local production runner.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import time
import traceback
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import requests

from aicrops.hls_phase4b import hls_band_map

NORMAL_CACHE_LIMIT_BYTES = 100 * 1024**3
HARD_WORKING_LIMIT_BYTES = 120 * 1024**3
EMERGENCY_FREE_BYTES = 50 * 1024**3
HLS_SCALE = 0.0001
HLS_FILL = -9999
ANALYSIS_CRS = "EPSG:5070"
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024
_CACHE_INDEX_LOCK = threading.Lock()
_LOCK_TELEMETRY_GUARD = threading.Lock()
_LOCK_TELEMETRY: dict[str, float | int] = {
    "acquisitions": 0,
    "contentions": 0,
    "wait_seconds": 0.0,
    "maximum_wait_seconds": 0.0,
}
ANALYSIS_RESOLUTION_METRES = 30


class LocalBackendError(RuntimeError):
    """Raised when a local-backend safety or scientific contract is violated."""


class DiskBudgetError(LocalBackendError):
    """Raised before an operation would violate a frozen disk limit."""


class ProtectedSourceAuthorizationError(LocalBackendError):
    """Raised after bounded fresh-session retries cannot authorize an HLS object."""


def lock_telemetry_snapshot() -> dict[str, float | int]:
    """Return process-local synchronization telemetry for operational benchmarks."""
    with _LOCK_TELEMETRY_GUARD:
        return dict(_LOCK_TELEMETRY)


@dataclass(frozen=True)
class SourceAsset:
    """One authoritative HLS source-band object discovered through NASA CMR."""

    producer_granule_id: str
    cmr_concept_id: str
    sensor_stream: str
    band: str
    url: str
    sensing_time: str
    processing_time: str | None = None
    catalogue_timestamp: str | None = None
    size_bytes: int | None = None
    checksum: str | None = None

    @property
    def identity(self) -> str:
        """Return a stable cache identity independent of URL query parameters."""
        return f"{self.producer_granule_id}|{self.band}"


@dataclass(frozen=True)
class FrozenGrid:
    """One north-up, snapped EPSG:5070 grid with fixed 30 metre cells."""

    crs: str
    transform: Any
    width: int
    height: int


def target_grid(bounds_5070: tuple[float, float, float, float]) -> FrozenGrid:
    """Snap projected bounds outward to the immutable 30 m analysis lattice."""
    from rasterio.transform import from_origin  # type: ignore[import-untyped]

    left, bottom, right, top = bounds_5070
    resolution = float(ANALYSIS_RESOLUTION_METRES)
    snapped_left = math.floor(left / resolution) * resolution
    snapped_bottom = math.floor(bottom / resolution) * resolution
    snapped_right = math.ceil(right / resolution) * resolution
    snapped_top = math.ceil(top / resolution) * resolution
    return FrozenGrid(
        crs=ANALYSIS_CRS,
        transform=from_origin(snapped_left, snapped_top, resolution, resolution),
        width=int(round((snapped_right - snapped_left) / resolution)),
        height=int(round((snapped_top - snapped_bottom) / resolution)),
    )


@dataclass(frozen=True)
class DiskBudget:
    """Frozen local working-data limits."""

    normal_cache_bytes: int = NORMAL_CACHE_LIMIT_BYTES
    hard_working_bytes: int = HARD_WORKING_LIMIT_BYTES
    emergency_free_bytes: int = EMERGENCY_FREE_BYTES

    def validate(self) -> None:
        """Reject inconsistent or non-positive limits."""
        if min(self.normal_cache_bytes, self.hard_working_bytes, self.emergency_free_bytes) <= 0:
            raise ValueError("Disk limits must be positive")
        if self.normal_cache_bytes > self.hard_working_bytes:
            raise ValueError("Normal cache limit cannot exceed hard working limit")


@dataclass(frozen=True)
class CacheRecord:
    """Validated local source-file record persisted in the cache index."""

    identity: str
    url: str
    local_path: str
    size_bytes: int
    sha256: str
    completed_at: str
    download_status: str = "complete"
    validation_status: str = "validated"


def _pid_is_alive(pid: int) -> bool:
    """Check PID liveness without unsupported Windows ``os.kill(pid, 0)``."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        try:
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            # OpenProcess also succeeds for a terminated process while a
            # launcher retains its process handle.  Windows reports 259 only
            # for a still-running process; treating every open handle as live
            # permanently leaked crashed-worker source leases.
            return exit_code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@contextmanager
def _exclusive_process_lock(
    path: Path,
    *,
    timeout_seconds: float = 120.0,
    owner: Mapping[str, Any] | None = None,
) -> Iterator[None]:
    """Serialize cache-index mutations across Windows and POSIX processes."""
    started = time.monotonic()
    descriptor: int | None = None
    token = f"{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"
    contended = False
    path.parent.mkdir(parents=True, exist_ok=True)
    while descriptor is None:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as error:
            contended = True
            try:
                lock_age = time.time() - path.stat().st_mtime
            except (FileNotFoundError, PermissionError):
                if time.monotonic() - started >= timeout_seconds:
                    raise LocalBackendError(
                        f"Timed out waiting for cache-index lock: {path}"
                    ) from error
                time.sleep(0.05)
                continue
            maximum_age = 300.0 if path.name == "source_index.lock" else 3600.0
            stale = lock_age > maximum_age
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                stale = stale or not _pid_is_alive(int(payload["pid"]))
            except (PermissionError, ValueError, KeyError, json.JSONDecodeError):
                # The winning process may have created the file but not yet
                # written its PID. Never unlink a fresh, potentially live lock.
                try:
                    stale = time.time() - path.stat().st_mtime > timeout_seconds
                except FileNotFoundError:
                    continue
            except OSError:
                stale = True
            if stale:
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    if time.monotonic() - started >= timeout_seconds:
                        raise LocalBackendError(
                            f"Timed out reclaiming cache-index lock: {path}"
                        ) from error
                    time.sleep(0.05)
                continue
            if time.monotonic() - started >= timeout_seconds:
                raise LocalBackendError(
                    f"Timed out waiting for cache-index lock: {path}"
                ) from error
            time.sleep(0.05)
    waited = time.monotonic() - started
    with _LOCK_TELEMETRY_GUARD:
        _LOCK_TELEMETRY["acquisitions"] = int(_LOCK_TELEMETRY["acquisitions"]) + 1
        _LOCK_TELEMETRY["contentions"] = int(_LOCK_TELEMETRY["contentions"]) + int(
            contended
        )
        _LOCK_TELEMETRY["wait_seconds"] = float(_LOCK_TELEMETRY["wait_seconds"]) + waited
        _LOCK_TELEMETRY["maximum_wait_seconds"] = max(
            float(_LOCK_TELEMETRY["maximum_wait_seconds"]), waited
        )
    try:
        os.write(
            descriptor,
            json.dumps(
                {
                    "pid": os.getpid(),
                    "token": token,
                    "created_at": datetime.now(UTC).isoformat(),
                    "owner": dict(owner or {}),
                }
            ).encode(),
        )
        os.close(descriptor)
        descriptor = None
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
        for attempt in range(200):
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                break
            except (OSError, json.JSONDecodeError):
                current = {}
            if current.get("token") != token:
                break
            try:
                path.unlink(missing_ok=True)
                break
            except PermissionError as error:
                if attempt == 199:
                    raise LocalBackendError(
                        f"Timed out releasing cache lock: {path}"
                    ) from error
                time.sleep(0.05)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of exact persisted bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Persist JSON by same-directory atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                # Windows can briefly deny replacement while antivirus/indexing
                # releases a handle. Bounded retry preserves atomic publication.
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def required_hls_assets(stream: str) -> tuple[str, ...]:
    """Return only the frozen six reflectance bands plus Fmask."""
    packaged = tuple(
        f"B{int(band[1:]):02d}" if band[1:].isdigit() else band
        for band in hls_band_map(stream).values()
    )
    return (*packaged, "Fmask")


def select_cmr_band_links(entry: Mapping[str, Any], stream: str) -> dict[str, str]:
    """Select exact first-party HTTPS objects for required HLS bands.

    CMR may include S3, browse, metadata, and inherited links. Only non-inherited
    LP DAAC HTTPS data links matching required filenames are accepted.
    """
    producer = str(entry.get("producer_granule_id", ""))
    if not producer:
        raise LocalBackendError("CMR entry has no producer_granule_id")
    selected: dict[str, str] = {}
    for link in entry.get("links", []):
        if link.get("inherited"):
            continue
        url = str(link.get("href", ""))
        if not url.startswith("https://data.lpdaac.earthdatacloud.nasa.gov/"):
            continue
        for band in required_hls_assets(stream):
            if url.split("?", 1)[0].endswith(f".{band}.tif"):
                if band in selected and selected[band] != url:
                    raise LocalBackendError(f"Ambiguous CMR links for {producer}/{band}")
                selected[band] = url
    missing = set(required_hls_assets(stream)).difference(selected)
    if missing:
        raise LocalBackendError(f"CMR entry {producer} lacks required assets: {sorted(missing)}")
    return selected


def scale_reflectance_array(raw: np.ndarray) -> np.ndarray:
    """Scale one raw HLS integer array once while preserving nodata as NaN."""
    values = np.asarray(raw)
    result = values.astype(np.float32) * np.float32(HLS_SCALE)
    result[values == HLS_FILL] = np.nan
    return result


def fmask_flags(values: np.ndarray) -> dict[str, np.ndarray]:
    """Decode frozen HLS Fmask flags for an array."""
    raw = np.asarray(values)
    if not np.issubdtype(raw.dtype, np.integer) or np.any((raw < 0) | (raw > 255)):
        raise ValueError("Fmask array must contain integers in 0..255")
    encoded = raw.astype(np.uint8)
    fill = encoded == 255
    aerosol = (encoded >> 6) & 3
    result = {
        "fill": fill,
        "cloud": (encoded & (1 << 1)) != 0,
        "adjacent": (encoded & (1 << 2)) != 0,
        "shadow": (encoded & (1 << 3)) != 0,
        "snow": (encoded & (1 << 4)) != 0,
        "water": (encoded & (1 << 5)) != 0,
        "aerosol": aerosol,
    }
    result["quality"] = ~(
        fill
        | result["cloud"]
        | result["adjacent"]
        | result["shadow"]
        | result["snow"]
        | result["water"]
        | (aerosol == 3)
    )
    return result


def compute_index_arrays(bands: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute the four frozen indices with zero denominators mapped to NaN."""
    required = {"blue", "red", "nir", "swir1", "swir2"}
    if missing := required.difference(bands):
        raise ValueError(f"Missing index bands: {sorted(missing)}")

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        output = np.full(numerator.shape, np.nan, dtype=np.float32)
        np.divide(numerator, denominator, out=output, where=denominator != 0)
        return output

    blue = bands["blue"]
    red = bands["red"]
    nir = bands["nir"]
    swir1 = bands["swir1"]
    swir2 = bands["swir2"]
    return {
        "ndvi": ratio(nir - red, nir + red),
        "evi": np.float32(2.5) * ratio(nir - red, nir + 6 * red - 7.5 * blue + 1),
        "ndmi": ratio(nir - swir1, nir + swir1),
        "nbr2": ratio(swir1 - swir2, swir1 + swir2),
    }


def nanmedian_stack(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Return a pixelwise median with no future fill or interpolation."""
    if not arrays:
        raise ValueError("At least one array is required")
    shape = arrays[0].shape
    if any(array.shape != shape for array in arrays):
        raise ValueError("Composite arrays must have identical grid shapes")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        stacked = np.stack(arrays)
        if (
            stacked.dtype.kind == "f"
            and stacked.ndim > 1
            and stacked.shape[0] < 600
            and stacked.size
        ):
            # NumPy's small-axis nanmedian uses this exact masked median, then
            # calls warnings.warn once per all-NaN pixel. Suppressing the
            # warnings still pays for that Python loop, often tens of thousands
            # of calls per crop block. Fill its masked result directly instead;
            # retain the same sorting, arithmetic, dtype and missing pixels.
            masked = np.ma.masked_array(stacked, np.isnan(stacked))
            result = np.asarray(
                np.ma.filled(np.ma.median(masked, axis=0), np.nan), dtype=np.float32
            )
        else:
            result = np.nanmedian(stacked, axis=0).astype(np.float32)
    return cast(np.ndarray, result)


def daily_then_weekly_median(
    observations: Iterable[tuple[str, np.ndarray]],
) -> np.ndarray:
    """Apply exact UTC-day median followed by weekly median."""
    grouped: dict[str, list[np.ndarray]] = {}
    for sensing_time, array in observations:
        grouped.setdefault(sensing_time[:10], []).append(array)
    if not grouped:
        raise ValueError("At least one observation is required")
    daily = [nanmedian_stack(grouped[day]) for day in sorted(grouped)]
    return nanmedian_stack(daily)


def spatial_statistics(values: np.ndarray) -> dict[str, float | int | None]:
    """Calculate frozen unweighted spatial reducers over finite pixels."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        empty = ("mean", "median", "p10", "p25", "p75", "p90", "stdDev", "iqr")
        return {key: None for key in empty} | {"count": 0}
    percentiles = np.percentile(finite, [10, 25, 75, 90], method="linear")
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p10": float(percentiles[0]),
        "p25": float(percentiles[1]),
        "p75": float(percentiles[2]),
        "p90": float(percentiles[3]),
        "stdDev": float(np.std(finite, ddof=0)),
        "count": int(finite.size),
        "iqr": float(percentiles[2] - percentiles[1]),
    }


class BoundedCache:
    """Deterministic atomic source cache with LRU eviction and disk guards."""

    def __init__(self, root: Path, budget: DiskBudget | None = None) -> None:
        self.root = root
        self.sources = root / "sources"
        self.partials = root / "partials"
        self.state = root / "state"
        self.outputs = root / "outputs"
        self.temporary = root / "temporary"
        self.index_path = self.state / "source_index.json"
        self.index_lock_path = self.state / "source_index.lock"
        self.budget = budget or DiskBudget()
        self._telemetry_lock = threading.Lock()
        self._telemetry = {
            "get_requests": 0,
            "validated_hits": 0,
            "misses": 0,
            "integrity_failures": 0,
        }
        self._forensic_context: dict[str, str] = {}
        self.budget.validate()
        for directory in (self.sources, self.partials, self.state, self.outputs, self.temporary):
            directory.mkdir(parents=True, exist_ok=True)

    def telemetry_snapshot(self) -> dict[str, int]:
        """Return process-local cache hit/miss telemetry."""
        with self._telemetry_lock:
            return dict(self._telemetry)

    def _record_telemetry(self, key: str) -> None:
        with self._telemetry_lock:
            self._telemetry[key] += 1

    def set_forensic_context(self, **context: str) -> None:
        """Attach non-secret state/window context to optional lifecycle records."""
        self._forensic_context = {key: value for key, value in context.items() if value}

    def _source_lock_path(self, identity: str) -> Path:
        return self.state / "source_locks" / f"{hashlib.sha256(identity.encode()).hexdigest()}.lock"

    def _forensic_enabled_for(self, identity: str, operation: str) -> bool:
        if os.getenv("AICROPS_PHASE4B_SOURCE_FORENSICS") != "1":
            return False
        if not operation.startswith("reader"):
            return True
        requested = {
            value.strip()
            for value in os.getenv("AICROPS_PHASE4B_FORENSIC_SOURCE_IDENTITIES", "").split(",")
            if value.strip()
        }
        return not requested or identity in requested

    def _record_source_lifecycle(
        self,
        *,
        identity: str,
        path: Path,
        operation: str,
        lifecycle_state: str,
        owner: Mapping[str, Any] | None = None,
        exception: BaseException | None = None,
    ) -> None:
        """Persist optional, bounded source-lifecycle forensics outside scientific output."""
        if not self._forensic_enabled_for(identity, operation):
            return
        event_path = self.state / "lifecycle" / f"source_lifecycle_{os.getpid()}.jsonl"
        lock_path = event_path.with_suffix(".lock")
        event: dict[str, Any] = {
            "utc": datetime.now(UTC).isoformat(),
            "monotonic_seconds": time.monotonic(),
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "cache_root": str(self.root.resolve()),
            "identity": identity,
            "path": str(path.resolve()),
            "operation": operation,
            "lifecycle_state": lifecycle_state,
            "file_existed_before": path.exists(),
            "source_lock": str(self._source_lock_path(identity).resolve()),
            "owner": dict(owner or {}),
            "context": dict(self._forensic_context),
        }
        if exception is not None:
            event["exception_type"] = type(exception).__name__
            event["exception_message"] = str(exception)
            event["winerror"] = getattr(exception, "winerror", None)
            event["traceback"] = "".join(
                traceback.format_exception(type(exception), exception, exception.__traceback__)
            )
        with _exclusive_process_lock(lock_path, timeout_seconds=30.0):
            event_path.parent.mkdir(parents=True, exist_ok=True)
            with event_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    @contextmanager
    def source_reader(
        self,
        identity: str,
        expected_path: Path,
        *,
        owner: Mapping[str, Any] | None = None,
    ) -> Iterator[Path]:
        """Protect one validated source through the complete consumer read lifetime."""
        lock_path = self._source_lock_path(identity)
        lock_owner = {"identity": identity, "operation": "reader", **dict(owner or {})}
        with _exclusive_process_lock(lock_path, timeout_seconds=120.0, owner=lock_owner):
            validated = self.get(identity)
            if validated is None or validated.resolve() != expected_path.resolve():
                error = LocalBackendError(
                    f"Published source changed before reader acquisition: {identity}"
                )
                self._record_source_lifecycle(
                    identity=identity,
                    path=expected_path,
                    operation="reader_rejected",
                    lifecycle_state="ABSENT_OR_REPLACED",
                    owner=lock_owner,
                    exception=error,
                )
                raise error
            self._record_source_lifecycle(
                identity=identity,
                path=validated,
                operation="reader_acquired",
                lifecycle_state="LEASED_READING",
                owner=lock_owner,
            )
            try:
                yield validated
            except BaseException as error:
                self._record_source_lifecycle(
                    identity=identity,
                    path=validated,
                    operation="reader_exception",
                    lifecycle_state="LEASED_READING",
                    owner=lock_owner,
                    exception=error,
                )
                raise
            finally:
                self._record_source_lifecycle(
                    identity=identity,
                    path=validated,
                    operation="reader_released",
                    lifecycle_state="RELEASED",
                    owner=lock_owner,
                )

    @contextmanager
    def source_mutation(
        self,
        identity: str,
        path: Path,
        *,
        operation: str,
        lifecycle_state: str,
        owner: Mapping[str, Any] | None = None,
    ) -> Iterator[None]:
        """Serialize all source publication, adoption, cleanup, and eviction transitions."""
        lock_owner = {"identity": identity, "operation": operation, **dict(owner or {})}
        with _exclusive_process_lock(
            self._source_lock_path(identity), timeout_seconds=120.0, owner=lock_owner
        ):
            self._record_source_lifecycle(
                identity=identity,
                path=path,
                operation=f"{operation}_acquired",
                lifecycle_state=lifecycle_state,
                owner=lock_owner,
            )
            try:
                yield
            except BaseException as error:
                self._record_source_lifecycle(
                    identity=identity,
                    path=path,
                    operation=f"{operation}_exception",
                    lifecycle_state=lifecycle_state,
                    owner=lock_owner,
                    exception=error,
                )
                raise
            finally:
                self._record_source_lifecycle(
                    identity=identity,
                    path=path,
                    operation=f"{operation}_released",
                    lifecycle_state="RELEASED",
                    owner=lock_owner,
                )

    def working_bytes(self) -> int:
        """Measure all cache working bytes, excluding finalized outputs."""
        last_error: FileNotFoundError | None = None
        for _attempt in range(5):
            total = 0
            try:
                # Windows directory entries can retain a zero/old size until an
                # open writer closes. Published sources are immutable; partials
                # and reducer scratch require a fresh file-handle stat instead.
                pending = [(self.sources, False), (self.partials, True), (self.temporary, True)]
                while pending:
                    directory, mutable = pending.pop()
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    pending.append((Path(entry.path), mutable))
                                elif entry.is_file(follow_symlinks=False):
                                    total += (
                                        os.stat(entry.path, follow_symlinks=False).st_size
                                        if mutable
                                        else entry.stat(follow_symlinks=False).st_size
                                    )
                            except FileNotFoundError:
                                # A concurrent atomic rename can remove one file
                                # between enumeration and stat without invalidating
                                # the rest of the inventory.
                                continue
                return total
            except FileNotFoundError as error:
                # Corrected-week cleanup can remove an entire temporary subtree
                # while rglob is traversing it. Restart the full inventory so the
                # disk guard never accepts a partial, undercounted scan.
                last_error = error
        raise LocalBackendError("Cache inventory remained unstable after 5 scans") from last_error

    def assert_capacity(self, incoming_bytes: int = 0) -> None:
        """Reclaim recoverable sources before enforcing frozen disk limits.

        A successful corrected window normally performs LRU maintenance at its
        end.  That is too late when an interrupted or slow window leaves the
        cache above its normal target: the next localization would otherwise
        keep downloading until the hard ceiling trips.  Active and reserved
        window leases remain protected by the same eviction path.
        """
        if incoming_bytes < 0:
            raise ValueError("Incoming cache bytes cannot be negative")
        working = self.working_bytes()
        if working + incoming_bytes > self.budget.normal_cache_bytes:
            # Reserve space for the complete next write.  A download is staged
            # in ``partials`` before atomic publication, so evicting merely to
            # the nominal limit would still permit a transient overshoot.
            target = max(0, self.budget.normal_cache_bytes - incoming_bytes)
            self.evict_to_limit(target)
        free = shutil.disk_usage(self.root).free
        if free - incoming_bytes < self.budget.emergency_free_bytes:
            raise DiskBudgetError("Emergency free-disk threshold would be crossed")
        if self.working_bytes() + incoming_bytes > self.budget.hard_working_bytes:
            raise DiskBudgetError("Hard Phase 4B working-data ceiling would be crossed")

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        payload: Any = None
        last_error: PermissionError | None = None
        for attempt in range(20):
            try:
                payload = json.loads(self.index_path.read_text(encoding="utf-8"))
                break
            except PermissionError as error:
                last_error = error
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None and payload is None:
            raise LocalBackendError(
                f"Timed out reading Windows cache index: {self.index_path}"
            ) from last_error
        if not isinstance(payload, dict):
            raise LocalBackendError("Cache index must be a JSON object")
        return payload

    def get(self, identity: str) -> Path | None:
        """Return a checksum-validated cache hit; partials can never be hits."""
        self._record_telemetry("get_requests")
        with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
            row = self._load_index().get(identity)
        if not row:
            self._record_telemetry("misses")
            return None
        path = self.root / str(row["local_path"])
        if not path.is_file() or path.suffix == ".part":
            self._record_telemetry("misses")
            return None
        if path.stat().st_size != int(row["size_bytes"]) or sha256_file(path) != row["sha256"]:
            self._record_telemetry("integrity_failures")
            raise LocalBackendError(f"Cache integrity failure for {identity}")
        self._record_telemetry("validated_hits")
        return path

    def import_validated(self, source_cache: BoundedCache, identity: str) -> Path | None:
        """Hard-link one checksum-validated record from a compatible local cache."""
        source_path = source_cache.get(identity)
        if source_path is None:
            return None
        destination = self.sources / "federated" / source_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source_cache.source_reader(
            identity, source_path, owner={"operation": "federated_import_source"}
        ) as protected_source:
            with _CACHE_INDEX_LOCK, _exclusive_process_lock(source_cache.index_lock_path):
                source_row = dict(source_cache._load_index()[identity])
            with self.source_mutation(
                identity,
                destination,
                operation="federated_adopt",
                lifecycle_state="PUBLISHING",
            ):
                if not destination.exists():
                    try:
                        os.link(protected_source, destination)
                    except OSError:
                        return None
                if (
                    destination.stat().st_size != int(source_row["size_bytes"])
                    or sha256_file(destination) != source_row["sha256"]
                ):
                    destination.unlink(missing_ok=True)
                    raise LocalBackendError(f"Federated cache integrity failure for {identity}")
                record = dict(source_row)
                record["local_path"] = destination.relative_to(self.root).as_posix()
                with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                    index = self._load_index()
                    index[identity] = record
                    atomic_json(self.index_path, index)
        return destination

    def adopt_existing(self, asset: SourceAsset, path: Path) -> Path:
        """Checksum and index complete source bytes orphaned by an interrupted writer."""
        resolved = path.resolve()
        if not resolved.is_relative_to(self.sources.resolve()):
            raise LocalBackendError("Recovered source must be a file inside cache sources")
        with self.source_mutation(
            asset.identity,
            resolved,
            operation="adopt",
            lifecycle_state="PUBLISHING",
        ):
            if not resolved.is_file():
                raise LocalBackendError("Recovered source must be a file inside cache sources")
            size = resolved.stat().st_size
            if asset.size_bytes is not None and size != asset.size_bytes:
                raise LocalBackendError(
                    f"Size mismatch for recovered {asset.identity}: {size} != {asset.size_bytes}"
                )
            checksum = sha256_file(resolved)
            if asset.checksum is not None and checksum.lower() != asset.checksum.lower():
                raise LocalBackendError(f"Checksum mismatch for recovered {asset.identity}")
            record = asdict(
                CacheRecord(
                    identity=asset.identity,
                    url=asset.url,
                    local_path=resolved.relative_to(self.root.resolve()).as_posix(),
                    size_bytes=size,
                    sha256=checksum,
                    completed_at=datetime.now(UTC).isoformat(),
                    validation_status="validated_recovered_existing_bytes",
                )
            )
            with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                index = self._load_index()
                existing = index.get(asset.identity)
                if existing is not None and existing != record:
                    existing_path = self.root / str(existing.get("local_path", ""))
                    if existing_path.resolve() != resolved:
                        raise LocalBackendError(
                            f"Conflicting cache record already exists for {asset.identity}"
                        )
                index[asset.identity] = record
                atomic_json(self.index_path, index)
        return resolved

    def publish_bytes(self, asset: SourceAsset, chunks: Iterable[bytes]) -> Path:
        """Atomically publish downloaded bytes and persist a validated record."""
        name = Path(asset.url.split("?", 1)[0]).name
        key = hashlib.sha256(asset.identity.encode()).hexdigest()
        # A directory per granule survives eviction and makes every per-chunk
        # disk guard traverse an ever-growing tree of empty directories. Keep
        # new immutable objects in one bounded namespace. Existing indexed
        # paths remain valid; source identity and checksum validation are intact.
        destination = self.sources / "objects" / f"{key}{Path(name).suffix}"
        legacy = self.sources / asset.producer_granule_id / name
        if legacy.resolve().is_relative_to(self.sources.resolve()) and legacy.is_file():
            # Direct publication must still detect conflicting bytes at a
            # pre-upgrade path, rather than silently replacing its index entry.
            destination = legacy
        partial = self.partials / f"{key}.part"
        self.assert_capacity(asset.size_bytes or 0)
        digest = hashlib.sha256()
        size = 0
        try:
            with partial.open("wb") as handle:
                for chunk in chunks:
                    if not chunk:
                        continue
                    size += len(chunk)
                    self.assert_capacity(len(chunk))
                    handle.write(chunk)
                    digest.update(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if asset.size_bytes is not None and size != asset.size_bytes:
                raise LocalBackendError(
                    f"Size mismatch for {asset.identity}: {size} != {asset.size_bytes}"
                )
            checksum = digest.hexdigest()
            if asset.checksum is not None and checksum.lower() != asset.checksum.lower():
                raise LocalBackendError(f"Checksum mismatch for {asset.identity}")
            with self.source_mutation(
                asset.identity,
                destination,
                operation="publish",
                lifecycle_state="PUBLISHING",
            ):
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    existing_size = destination.stat().st_size
                    existing_checksum = sha256_file(destination)
                    if existing_size != size or existing_checksum != checksum:
                        raise LocalBackendError(
                            f"Conflicting published cache object for {asset.identity}"
                        )
                    partial.unlink(missing_ok=True)
                else:
                    os.replace(partial, destination)
                record = CacheRecord(
                    identity=asset.identity,
                    url=asset.url,
                    local_path=destination.relative_to(self.root).as_posix(),
                    size_bytes=size,
                    sha256=checksum,
                    completed_at=datetime.now(UTC).isoformat(),
                )
                with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                    index = self._load_index()
                    index[asset.identity] = asdict(record)
                    atomic_json(self.index_path, index)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def touch_identities(
        self, identities: Iterable[str], *, accessed_at: str | None = None
    ) -> None:
        """Record one batched access epoch without rewriting the index per cache hit."""
        timestamp = accessed_at or datetime.now(UTC).isoformat()
        requested = sorted(set(identities))
        with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
            index = self._load_index()
            missing = [identity for identity in requested if identity not in index]
            if missing:
                raise LocalBackendError(
                    f"Cannot touch unindexed cache identities: {missing[:5]}"
                )
            for identity in requested:
                index[identity]["last_accessed_at"] = timestamp
            atomic_json(self.index_path, index)

    def acquire_lease(
        self,
        lease_id: str,
        identities: Iterable[str],
        *,
        allow_missing: bool = False,
    ) -> Path:
        """Protect one active or pre-localization window source set from eviction."""
        allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        if not lease_id or any(character not in allowed for character in lease_id):
            raise ValueError("Cache lease id contains unsupported characters")
        requested = sorted(set(identities))
        path = self.state / "leases" / f"{lease_id}.json"
        with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
            index = self._load_index()
            missing = [identity for identity in requested if identity not in index]
            if missing and not allow_missing:
                raise LocalBackendError(
                    f"Cannot lease unindexed cache identities: {missing[:5]}"
                )
            # Validation and durable publication are one index transaction.
            # Eviction's final lease check and deletion use this same lock.
            atomic_json(
                path,
                {
                    "schema_version": 1,
                    "lease_id": lease_id,
                    "pid": os.getpid(),
                    "created_utc": datetime.now(UTC).isoformat(),
                    "identities": requested,
                },
            )
        return path

    def release_lease(self, lease_id: str) -> None:
        """Release one active-window source lease."""
        (self.state / "leases" / f"{lease_id}.json").unlink(missing_ok=True)

    def active_lease_identities(self) -> set[str]:
        """Return live leased identities and reclaim demonstrably stale leases."""
        active: set[str] = set()
        for path in sorted((self.state / "leases").glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, PermissionError, SystemError):
                # Atomic publication/release and Windows sharing deferrals are
                # not evidence that an active lease is stale.  Conservatively
                # preserve the identity until the next cache-maintenance pass.
                continue
            except (OSError, json.JSONDecodeError):
                try:
                    malformed_age = time.time() - path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if malformed_age <= 300.0:
                    continue
                path.unlink(missing_ok=True)
                continue
            try:
                pid = int(payload["pid"])
                if not _pid_is_alive(pid):
                    raise ProcessLookupError(pid)
                identities = payload["identities"]
                if not isinstance(identities, list):
                    raise ValueError("invalid lease identities")
                validated_identities: list[str] = []
                for identity in identities:
                    if not isinstance(identity, str):
                        raise ValueError("invalid lease identity")
                    validated_identities.append(identity)
            except ProcessLookupError:
                path.unlink(missing_ok=True)
                continue
            except (SystemError, ValueError, KeyError):
                # A live lease is never deleted because its metadata could not
                # be interpreted.  This fail-closed branch can temporarily
                # reduce eviction capacity but cannot expose a reader.
                continue
            active.update(validated_identities)
        return active

    def evict_to_normal_limit(
        self,
        protected: set[str] | None = None,
        *,
        manifest_dir: Path | None = None,
    ) -> list[str]:
        """Evict recoverable least-recent records with a durable deletion manifest."""
        return self.evict_to_limit(
            self.budget.normal_cache_bytes,
            protected,
            manifest_dir=manifest_dir,
        )

    def evict_to_limit(
        self,
        target_bytes: int,
        protected: set[str] | None = None,
        *,
        manifest_dir: Path | None = None,
    ) -> list[str]:
        """Evict checksum-validated, unleased sources down to an explicit target."""
        if target_bytes < 0 or target_bytes > self.budget.normal_cache_bytes:
            raise ValueError("Eviction target must be within the normal cache budget")
        protected_identities = set(protected or ()) | self.active_lease_identities()

        manifest_dir = manifest_dir or self.state / "reclamation"
        with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
            snapshot = self._load_index()
        ordered = sorted(
            snapshot.items(),
            key=lambda item: (
                str(item[1].get("last_accessed_at") or item[1]["completed_at"]),
                item[0],
            ),
        )
        projected_bytes = self.working_bytes()
        candidates: list[tuple[str, dict[str, Any], Path]] = []
        for identity, row in ordered:
            if projected_bytes <= target_bytes:
                break
            if identity in protected_identities:
                continue
            path = self.root / str(row["local_path"])
            if (
                row.get("download_status") != "complete"
                or not str(row.get("validation_status", "")).startswith("validated")
                or len(str(row.get("sha256", ""))) != 64
                or int(row.get("size_bytes", -1)) < 0
                or not str(row.get("url", ""))
                or not path.is_file()
                or path.stat().st_size != int(row["size_bytes"])
            ):
                continue
            if sha256_file(path) != str(row["sha256"]):
                continue
            candidates.append((identity, row, path))
            projected_bytes -= path.stat().st_size
        if projected_bytes > target_bytes:
            raise DiskBudgetError("Protected cache content exceeds normal cache target")

        planned_records = [
            {
                "identity": identity,
                "path": path.relative_to(self.root).as_posix(),
                "bytes": int(row["size_bytes"]),
                "sha256": str(row["sha256"]),
                "source_url_without_query": str(row["url"]).split("?", 1)[0],
                "validation_status": str(row["validation_status"]),
                "last_accessed_at": row.get("last_accessed_at"),
            }
            for identity, row, path in candidates
        ]
        manifest_path = manifest_dir / (
            f"cache_eviction_{time.time_ns()}_{os.getpid()}.json"
        )
        planned_total_bytes = sum(
            int(row["size_bytes"]) for _, row, _ in candidates
        )
        manifest = {
            "schema_version": 1,
            "status": "PLANNED",
            "created_utc": datetime.now(UTC).isoformat(),
            "cache_root": str(self.root.resolve()),
            "normal_cache_bytes": self.budget.normal_cache_bytes,
            "target_bytes": target_bytes,
            "total_bytes": planned_total_bytes,
            "record_count": len(planned_records),
            "records": planned_records,
        }
        atomic_json(manifest_path, manifest)

        evicted: list[str] = []
        actual_records: list[dict[str, Any]] = []
        actual_total_bytes = 0
        for (identity, snapshot_row, path), record in zip(
            candidates, planned_records, strict=True
        ):
            # The source lock, rather than a process-local lease alone, spans
            # the OS deletion syscall.  Readers acquire this same lock before
            # rasterio.open and retain it until the DatasetReader is closed.
            with self.source_mutation(
                identity,
                path,
                operation="evict",
                lifecycle_state="EVICTING",
            ):
                with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                    current_protected = protected_identities | self.active_lease_identities()
                    if identity in current_protected:
                        continue
                    index = self._load_index()
                    if index.get(identity) != snapshot_row:
                        continue
                    if not path.is_file() or path.stat().st_size != int(snapshot_row["size_bytes"]):
                        continue
                    try:
                        path.unlink()
                    except PermissionError as error:
                        # A sharing violation is deferred only for cache
                        # reclamation; scientific reads remain fail-closed.
                        self._record_source_lifecycle(
                            identity=identity,
                            path=path,
                            operation="evict_deferred_sharing_violation",
                            lifecycle_state="EVICTING",
                            exception=error,
                        )
                        continue
                    index.pop(identity)
                    atomic_json(self.index_path, index)
                    evicted.append(identity)
                    actual_records.append(record)
                    actual_total_bytes += int(snapshot_row["size_bytes"])
        atomic_json(
            manifest_path,
            manifest
            | {
                "status": "COMPLETED",
                "completed_utc": datetime.now(UTC).isoformat(),
                "total_bytes": actual_total_bytes,
                "record_count": len(actual_records),
                "records": actual_records,
                "skipped_after_plan_count": len(planned_records) - len(actual_records),
            },
        )
        return evicted

    def evict_identities(self, identities: Iterable[str]) -> list[str]:
        """Evict selected validated source objects without touching final outputs."""
        evicted: list[str] = []
        protected_identities = self.active_lease_identities()
        for identity in sorted(set(identities)):
            if identity in protected_identities:
                continue
            with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                row = self._load_index().get(identity)
            if row is None:
                continue
            path = self.root / str(row["local_path"])
            with self.source_mutation(
                identity,
                path,
                operation="evict_selected",
                lifecycle_state="EVICTING",
            ):
                with _CACHE_INDEX_LOCK, _exclusive_process_lock(self.index_lock_path):
                    if identity in self.active_lease_identities():
                        continue
                    index = self._load_index()
                    if index.get(identity) != row:
                        continue
                    try:
                        path.unlink(missing_ok=True)
                    except PermissionError as error:
                        self._record_source_lifecycle(
                            identity=identity,
                            path=path,
                            operation="evict_selected_deferred_sharing_violation",
                            lifecycle_state="EVICTING",
                            exception=error,
                        )
                        continue
                    index.pop(identity)
                    atomic_json(self.index_path, index)
                    evicted.append(identity)
        return evicted


class _BearerTokenAuth(requests.auth.AuthBase):
    """Apply one in-memory bearer token after Requests considers netrc auth."""

    def __init__(self, token: str) -> None:
        self._token = token

    def __call__(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {self._token}"
        return request


def authenticated_session() -> requests.Session:
    """Build a NASA session without reading or logging secret values.

    Requests uses a local ``~/.netrc`` automatically when no bearer token is
    configured. When ``EARTHDATA_TOKEN`` is present, session auth deliberately
    takes precedence over netrc credentials. The token is never persisted.
    """
    session = requests.Session()
    token = os.getenv("EARTHDATA_TOKEN")
    if token:
        session.auth = _BearerTokenAuth(token)
    session.headers["User-Agent"] = "AICrops-Phase4B-local/1.0"
    return session


def probe_protected_asset(url: str, *, timeout: float = 30.0) -> tuple[bool, int]:
    """Perform a one-byte authenticated range probe of a protected LP DAAC object."""
    session = authenticated_session()
    response: requests.Response | None = None
    try:
        response = session.get(
            url,
            headers={"Range": "bytes=0-0"},
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        )
        return response.status_code in {200, 206}, response.status_code
    finally:
        if response is not None:
            response.close()
        session.close()


def retry_delays(attempts: int, base_seconds: float = 1.0) -> tuple[float, ...]:
    """Return deterministic bounded exponential-backoff delays."""
    if attempts < 1 or base_seconds <= 0:
        raise ValueError("Attempts and base delay must be positive")
    return tuple(min(base_seconds * (2**attempt), 60.0) for attempt in range(attempts))


def wait_with_backoff(attempt: int, base_seconds: float = 1.0) -> None:
    """Sleep for one bounded retry interval."""
    time.sleep(min(base_seconds * (2**attempt), 60.0))


def _download_asset_locked(
    asset: SourceAsset,
    cache: BoundedCache,
    *,
    timeout: float = 120.0,
    attempts: int = 5,
) -> Path:
    """Download after the caller owns the identity-specific single-flight lock."""
    if attempts < 1:
        raise ValueError("Retrieval attempts must be positive")
    attempt = 0
    authorization_attempt = 0
    authorization_attempts = 3
    while attempt < attempts:
        session = authenticated_session()
        response: requests.Response | None = None
        try:
            response = session.get(asset.url, timeout=timeout, stream=True)
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            discovered = int(length) if length else asset.size_bytes
            concrete = SourceAsset(**(asdict(asset) | {"size_bytes": discovered}))
            return cache.publish_bytes(
                concrete, response.iter_content(DOWNLOAD_CHUNK_BYTES)
            )
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status == 401:
                authorization_attempt += 1
                if authorization_attempt < authorization_attempts:
                    wait_with_backoff(authorization_attempt - 1)
                    continue
                raise ProtectedSourceAuthorizationError(
                    f"Protected-object authorization failed after "
                    f"{authorization_attempts} fresh-session attempts for {asset.identity}"
                ) from error
            # Authentication, authorization, and missing-object responses are
            # deterministic source failures. Retrying them indefinitely would hide
            # a credential or provenance problem. Rate limits and provider 5xx
            # responses are transient and remain in-process so a network outage does
            # not discard the current scientific window.
            if status not in {408, 425, 429} and (status is None or status < 500):
                raise LocalBackendError(
                    f"Protected-object retrieval failed for {asset.identity}"
                ) from error
            if attempt + 1 >= attempts:
                raise LocalBackendError(
                    f"Protected-object retrieval failed for {asset.identity}"
                ) from error
            wait_with_backoff(attempt)
            attempt += 1
        except requests.RequestException as error:
            # DNS, connection, TLS, and timeout failures are operationally transient.
            # Keep the same worker/window alive rather than forcing the supervisor to
            # replay localization and inflate its attempt counter.
            if attempt + 1 >= attempts:
                raise LocalBackendError(
                    f"Protected-object retrieval failed for {asset.identity}"
                ) from error
            wait_with_backoff(attempt)
            attempt += 1
        except LocalBackendError:
            # Size/checksum/cache failures are not network outages and must fail closed.
            raise
        finally:
            if response is not None:
                response.close()
            session.close()
    raise AssertionError("unreachable")


def download_asset(
    asset: SourceAsset,
    cache: BoundedCache,
    *,
    timeout: float = 120.0,
    attempts: int = 5,
) -> Path:
    """Fetch once across workers with bounded retries and atomic publication.

    Neither exceptions nor cache metadata contain authorization headers or token values.
    """
    if hit := cache.get(asset.identity):
        return hit
    lock_name = hashlib.sha256(asset.identity.encode()).hexdigest() + ".lock"
    lock_path = cache.state / "asset_locks" / lock_name
    with _exclusive_process_lock(lock_path, timeout_seconds=max(timeout, 120.0)):
        if hit := cache.get(asset.identity):
            return hit
        return _download_asset_locked(
            asset,
            cache,
            timeout=timeout,
            attempts=attempts,
        )


def validate_benchmark_result(
    weekly_rows: Sequence[Mapping[str, Any]],
    scene_rows: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Any],
) -> None:
    """Fail closed unless local Iowa key universes exactly match schema-v8 authority."""
    expected_weekly = {
        key for key in cast(Mapping[str, Any], reference["rows"]) if key.startswith("Iowa|2020_")
    }
    actual_weekly = {f"{row['state']}|{row['window_key']}" for row in weekly_rows}
    if actual_weekly != expected_weekly:
        raise LocalBackendError(
            f"Local weekly key universe differs from _v8 reference: "
            f"missing={sorted(expected_weekly - actual_weekly)} "
            f"extra={sorted(actual_weekly - expected_weekly)}"
        )
    expected_scenes = {
        key
        for key in cast(Mapping[str, Any], reference["scene_rows"])
        if key.startswith("Iowa|2020_")
    }
    actual_scenes = {
        f"{row['state']}|{row['window_key']}|{row['producer_granule_id']}"
        for row in scene_rows
    }
    if actual_scenes != expected_scenes:
        raise LocalBackendError(
            f"Local scene key universe differs from _v8 reference: "
            f"missing_count={len(expected_scenes - actual_scenes)} "
            f"extra_count={len(actual_scenes - expected_scenes)}"
        )


def iter_grid_windows(grid: FrozenGrid, block_size: int = 512) -> Iterable[Any]:
    """Yield bounded rasterio windows; whole-state arrays are never constructed."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    from rasterio.windows import Window  # type: ignore[import-untyped]

    for row in range(0, grid.height, block_size):
        for col in range(0, grid.width, block_size):
            yield Window(
                col,
                row,
                min(block_size, grid.width - col),
                min(block_size, grid.height - row),
            )


def official_cdl_download_url(year: int, fips: str = "19") -> str:
    """Resolve the official USDA NASS CDL service response to its GeoTIFF URL."""
    if year != 2019 or fips != "19":
        raise LocalBackendError("Iowa 2020 benchmark requires exactly 2019 CDL for FIPS 19")
    endpoint = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
    response = requests.get(endpoint, params={"year": str(year), "fips": fips}, timeout=60)
    response.raise_for_status()
    import re

    match = re.search(r"<returnURL>(https?://[^<]+)</returnURL>", response.text)
    if not match:
        raise LocalBackendError("Official CDL service returned no download URL")
    return match.group(1)


def compose_analysis_window(
    observations: Sequence[tuple[str, Mapping[str, np.ndarray]]],
    cdl: np.ndarray,
    state_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    """Apply frozen masks and daily/weekly compositing to one bounded grid window.

    This is the scientific core used by the rasterio runner. Inputs are already warped
    onto the same EPSG:5070/30 m window (continuous bands bilinear, Fmask/CDL nearest).
    No array outside the current raster window is retained.
    """
    if cdl.shape != state_mask.shape or any(
        any(array.shape != cdl.shape for array in bands.values()) for _, bands in observations
    ):
        raise ValueError("All window arrays must share the frozen target grid")
    support = (cdl == 1) & state_mask.astype(bool)
    index_observations: dict[str, list[tuple[str, np.ndarray]]] = {
        name: [] for name in ("ndvi", "evi", "ndmi", "nbr2")
    }
    opportunity = cloud = snow = water = high_aerosol = quality = 0
    for sensing_time, raw in observations:
        required = {"blue", "green", "red", "nir", "swir1", "swir2", "Fmask"}
        if missing := required.difference(raw):
            raise ValueError(f"Missing scene window bands: {sorted(missing)}")
        scaled = {name: scale_reflectance_array(raw[name]) for name in required - {"Fmask"}}
        flags = fmask_flags(raw["Fmask"])
        finite = np.logical_and.reduce([np.isfinite(value) for value in scaled.values()])
        scene_quality = support & finite & flags["quality"]
        indices = compute_index_arrays(scaled)
        for name, values in indices.items():
            index_observations[name].append(
                (sensing_time, np.where(scene_quality, values, np.nan).astype(np.float32))
            )
        opportunity += int(np.count_nonzero(support))
        rejected_cloud = flags["cloud"] | flags["adjacent"] | flags["shadow"]
        cloud += int(np.count_nonzero(support & rejected_cloud))
        snow += int(np.count_nonzero(support & flags["snow"]))
        water += int(np.count_nonzero(support & flags["water"]))
        high_aerosol += int(np.count_nonzero(support & (flags["aerosol"] == 3)))
        quality += int(np.count_nonzero(scene_quality))
    composites = {
        name: daily_then_weekly_median(values) if values else np.full(cdl.shape, np.nan)
        for name, values in index_observations.items()
    }
    return composites, {
        "opportunity": opportunity,
        "cloud": cloud,
        "snow": snow,
        "water": water,
        "aerosol_3": high_aerosol,
        "quality": quality,
        "crop_support_pixel_count": int(np.count_nonzero(support)),
    }
