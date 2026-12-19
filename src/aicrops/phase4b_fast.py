"""Corrected scientific and data-access primitives for Phase 4B.

The module is target-blind.  It preserves the accepted Earth Engine ``_v8``
semantics while providing a secret-safe authenticated HTTP range reader for NASA
HLS Cloud-Optimized GeoTIFFs.  It does not initialize Earth Engine or mutate any
provider task.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import requests
from aiohttp import ClientError as AiohttpClientError
from aiohttp import ClientResponseError, ClientTimeout
from fsspec.implementations.http import HTTPFileSystem  # type: ignore[import-untyped]

from aicrops.phase4b_local import atomic_json, fmask_flags

AUTHORIZED_TOLERANCES: dict[str, float] = {
    "default_absolute": 1e-9,
    "default_relative": 1e-12,
    "qa_sum_absolute": 10.0,
    "qa_fraction_absolute": 1e-7,
}
QA_SUM_FIELDS = frozenset(
    {"opportunity", "cloud", "snow", "aerosol_0", "aerosol_1", "aerosol_2", "aerosol_3", "quality"}
)
QA_FRACTION_FIELDS = frozenset(
    {
        "quality_pass_share",
        "cloud_fraction",
        "snow_fraction",
        "aerosol_level_0_fraction",
        "aerosol_level_1_fraction",
        "aerosol_level_2_fraction",
        "aerosol_level_3_fraction",
    }
)
WEEKLY_NULL_BY_DEFINITION = frozenset(
    {
        "sensor_stream",
        "source_identity",
        "source_doi",
        "scene_granule_identity",
        "ee_system_index",
        "cmr_concept_id",
        "sensing_time",
        "processing_time",
        "catalogue_timestamp",
        "catalog_cloud_coverage_percent",
        "adjacent_pixel_count",
        "cloud_pixel_count",
        "shadow_pixel_count",
        "snow_pixel_count",
        "water_pixel_count",
        "moderate_aerosol_pixel_count",
        "high_aerosol_pixel_count",
        "quality_pass_pixel_count",
        "reject_any_pixel_count",
        "hls_native_resolution_m",
    }
)
SCENE_NULL_BY_DEFINITION = frozenset(
    {
        "analysis_crs",
        "available_scene_ids",
        "cmr_catalogue_observation_count",
        "hls_grid_resolution_m",
        "hlsl30_count",
        "hlss30_count",
        "processing_error",
        "processing_failed",
        "source_observation_count",
        "unavailable_ee_asset_count",
        "aerosol_0",
        "aerosol_1",
        "aerosol_2",
        "aerosol_3",
        "cloud",
        "opportunity",
        "snow",
        "crop_support",
        "quality",
        *{
            f"{index}_{statistic}"
            for index in ("ndvi", "evi", "ndmi", "nbr2")
            for statistic in (
                "mean",
                "median",
                "p10",
                "p25",
                "p75",
                "p90",
                "stdDev",
                "count",
            )
        },
    }
)
_TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429, *range(500, 600)})
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


class FastPathError(RuntimeError):
    """Base exception for corrected Phase 4B fast-path failures."""


class DeterministicSourceError(FastPathError):
    """A non-retryable authentication, object, or integrity failure."""


class TransientSourceError(FastPathError):
    """A transient source failure after the bounded retry budget is exhausted."""


@dataclass
class RangeTelemetry:
    """Persistent, non-secret telemetry for one protected COG object."""

    object_identity: str
    range_requests: int = 0
    bytes_requested: int = 0
    bytes_transferred: int = 0
    transfer_seconds: float = 0.0
    retries: int = 0
    transient_failures: int = 0
    deterministic_failures: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    repeated_range_reuse: int = 0
    object_size_bytes: int | None = None
    source_open_attempts: int = 0
    source_open_seconds: float = 0.0


class AuthenticatedRangeReader(io.RawIOBase):
    """Seekable, block-cached NASA HTTPS range reader with bounded retries.

    The caller supplies an authenticated ``requests.Session``.  Authorization
    headers and URLs are held only in memory and are excluded from telemetry and
    all raised error messages.  Every successful response must be a valid HTTP
    206 response with a matching ``Content-Range``; redirects and authentication
    are delegated to the session.
    """

    def __init__(
        self,
        url: str,
        *,
        object_identity: str,
        session: requests.Session,
        telemetry_path: Path,
        block_size: int = 4 * 1024 * 1024,
        max_cache_blocks: int = 32,
        timeout_seconds: float = 60.0,
        retry_delays_seconds: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
    ) -> None:
        super().__init__()
        if not object_identity.strip():
            raise ValueError("object_identity must be non-empty")
        if block_size < 1 or max_cache_blocks < 1 or timeout_seconds <= 0:
            raise ValueError("range-reader sizes and timeout must be positive")
        if any(delay < 0 for delay in retry_delays_seconds):
            raise ValueError("retry delays must be non-negative")
        self._url = url
        self._identity = object_identity
        self._session = session
        self._telemetry_path = telemetry_path
        self._block_size = block_size
        self._max_cache_blocks = max_cache_blocks
        self._timeout_seconds = timeout_seconds
        self._retry_delays = tuple(float(value) for value in retry_delays_seconds)
        self._position = 0
        self._size: int | None = None
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self._lock = threading.RLock()
        self.telemetry = RangeTelemetry(object_identity=object_identity)

    def readable(self) -> bool:
        """Return true because the object implements binary reads."""
        return True

    def seekable(self) -> bool:
        """Return true because HTTP byte ranges provide random access."""
        return True

    def tell(self) -> int:
        """Return the current byte offset."""
        self._checkClosed()
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the current byte offset without performing network I/O."""
        self._checkClosed()
        with self._lock:
            if whence == io.SEEK_SET:
                position = offset
            elif whence == io.SEEK_CUR:
                position = self._position + offset
            elif whence == io.SEEK_END:
                position = self._object_size() + offset
            else:
                raise ValueError(f"unsupported whence: {whence}")
            if position < 0:
                raise ValueError("negative seek position")
            self._position = position
            return position

    def read(self, size: int = -1) -> bytes:
        """Read bytes while reusing cached COG ranges across repeated seeks."""
        self._checkClosed()
        with self._lock:
            total_size = self._object_size()
            if self._position >= total_size or size == 0:
                return b""
            end = total_size if size < 0 else min(total_size, self._position + size)
            pieces: list[bytes] = []
            while self._position < end:
                block_index = self._position // self._block_size
                block = self._block(block_index)
                block_start = block_index * self._block_size
                offset = self._position - block_start
                count = min(len(block) - offset, end - self._position)
                if count <= 0:
                    raise DeterministicSourceError(
                        f"Range integrity failure for {self._identity}"
                    )
                pieces.append(block[offset : offset + count])
                self._position += count
            return b"".join(pieces)

    def readinto(self, buffer: Any) -> int:
        """Read into a writable bytes-like object for buffered consumers."""
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def _object_size(self) -> int:
        if self._size is None:
            self._block(0)
        if self._size is None:
            raise DeterministicSourceError(f"Missing object size for {self._identity}")
        return self._size

    def _block(self, block_index: int) -> bytes:
        cached = self._blocks.get(block_index)
        if cached is not None:
            self._blocks.move_to_end(block_index)
            self.telemetry.cache_hits += 1
            self.telemetry.repeated_range_reuse += 1
            return cached
        self.telemetry.cache_misses += 1
        data = self._fetch_block(block_index)
        self._blocks[block_index] = data
        self._blocks.move_to_end(block_index)
        while len(self._blocks) > self._max_cache_blocks:
            self._blocks.popitem(last=False)
        return data

    def _fetch_block(self, block_index: int) -> bytes:
        start = block_index * self._block_size
        requested_end = start + self._block_size - 1
        if self._size is not None:
            requested_end = min(requested_end, self._size - 1)
        if requested_end < start:
            return b""
        for attempt in range(len(self._retry_delays) + 1):
            response: Any | None = None
            started = time.perf_counter()
            self.telemetry.range_requests += 1
            self.telemetry.bytes_requested += requested_end - start + 1
            try:
                response = self._session.get(
                    self._url,
                    headers={"Range": f"bytes={start}-{requested_end}"},
                    timeout=self._timeout_seconds,
                    allow_redirects=True,
                )
                self.telemetry.transfer_seconds += time.perf_counter() - started
                status = int(response.status_code)
                if status in _TRANSIENT_HTTP_STATUSES:
                    raise _RetryableStatus(status)
                if status != 206:
                    self.telemetry.deterministic_failures += 1
                    raise DeterministicSourceError(
                        f"Protected range retrieval failed for {self._identity}"
                    )
                content = bytes(response.content)
                self.telemetry.bytes_transferred += len(content)
                encoded_range = str(response.headers.get("Content-Range", ""))
                match = _CONTENT_RANGE.fullmatch(encoded_range)
                if match is None:
                    self.telemetry.deterministic_failures += 1
                    raise DeterministicSourceError(
                        f"Invalid Content-Range for {self._identity}"
                    )
                actual_start, actual_end, object_size = map(int, match.groups())
                expected_end = min(requested_end, object_size - 1)
                if (
                    actual_start != start
                    or actual_end != expected_end
                    or len(content) != actual_end - actual_start + 1
                    or object_size < 1
                ):
                    self.telemetry.deterministic_failures += 1
                    raise DeterministicSourceError(
                        f"Range integrity failure for {self._identity}"
                    )
                if self._size is not None and self._size != object_size:
                    self.telemetry.deterministic_failures += 1
                    raise DeterministicSourceError(
                        f"Object size changed for {self._identity}"
                    )
                self._size = object_size
                self.telemetry.object_size_bytes = object_size
                return content
            except DeterministicSourceError:
                self._persist()
                raise
            except (_RetryableStatus, requests.RequestException) as error:
                self.telemetry.transfer_seconds += max(
                    0.0, time.perf_counter() - started
                ) if response is None else 0.0
                self.telemetry.transient_failures += 1
                if attempt >= len(self._retry_delays):
                    self._persist()
                    raise TransientSourceError(
                        f"Transient range retries exhausted for {self._identity}"
                    ) from error
                self.telemetry.retries += 1
                time.sleep(self._retry_delays[attempt])
            finally:
                if response is not None:
                    response.close()
        raise AssertionError("unreachable")

    def _persist(self) -> None:
        atomic_json(self._telemetry_path, asdict(self.telemetry))

    def close(self) -> None:
        """Persist final telemetry and release in-memory cached ranges."""
        if not self.closed:
            self._persist()
            self._blocks.clear()
        super().close()


class _RetryableStatus(Exception):
    """Internal marker for retryable HTTP statuses without URL disclosure."""


class AuthenticatedCOGFileSystem(HTTPFileSystem):  # type: ignore[misc]
    """Rasterio-compatible authenticated COG filesystem with strict telemetry.

    Rasterio should receive this object through its ``opener=`` argument.  URLs
    contain no credentials; the bearer token exists only in the in-memory
    filesystem headers.  Fsspec supplies COG-aware block caching, while this
    subclass adds in-process retries, strict range-length validation, sanitized
    failures, and persistent request/cache counters.
    """

    def __init__(
        self,
        *,
        token: str,
        identities: Mapping[str, str],
        telemetry_root: Path,
        block_size: int = 1024 * 1024,
        max_cache_blocks: int = 64,
        timeout_seconds: float = 60.0,
        retry_delays_seconds: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
    ) -> None:
        if not token:
            raise ValueError("Earthdata token must be non-empty")
        if not identities or any(not key or not value for key, value in identities.items()):
            raise ValueError("COG URL identities must be non-empty")
        if block_size < 1 or max_cache_blocks < 1 or timeout_seconds <= 0:
            raise ValueError("COG filesystem limits must be positive")
        if any(delay < 0 for delay in retry_delays_seconds):
            raise ValueError("retry delays must be non-negative")
        super().__init__(
            headers={"Authorization": f"Bearer {token}"},
            block_size=block_size,
            cache_type="blockcache",
            cache_options={"maxblocks": max_cache_blocks},
            client_kwargs={"timeout": ClientTimeout(total=timeout_seconds)},
        )
        self._identities = dict(identities)
        self._telemetry_root = telemetry_root
        self._retry_delays = tuple(float(value) for value in retry_delays_seconds)
        self._telemetry = {
            url: RangeTelemetry(object_identity=identity)
            for url, identity in self._identities.items()
        }
        self._opened_files: dict[str, list[Any]] = {url: [] for url in identities}
        self._telemetry_lock = threading.RLock()

    def _identity(self, path: str) -> str:
        try:
            return self._identities[path]
        except KeyError as error:
            raise DeterministicSourceError("Unregistered protected COG object") from error

    async def _info(self, path: str, **kwargs: Any) -> dict[str, Any]:
        identity = self._identity(path)
        telemetry = self._telemetry[path]
        for attempt in range(len(self._retry_delays) + 1):
            started = time.perf_counter()
            telemetry.source_open_attempts += 1
            try:
                result = await super()._info(path, **kwargs)
                telemetry.source_open_seconds += time.perf_counter() - started
                return cast(dict[str, Any], result)
            except Exception as error:
                telemetry.source_open_seconds += time.perf_counter() - started
                if not self._retryable_exception(error):
                    telemetry.deterministic_failures += 1
                    self._persist_cog(path)
                    raise DeterministicSourceError(
                        f"Protected COG metadata failed for {identity}"
                    ) from error
                telemetry.transient_failures += 1
                if attempt >= len(self._retry_delays):
                    self._persist_cog(path)
                    raise TransientSourceError(
                        f"Protected COG metadata retries exhausted for {identity}"
                    ) from error
                telemetry.retries += 1
                await asyncio.sleep(self._retry_delays[attempt])
        raise AssertionError("unreachable")

    def _telemetry_path(self, path: str) -> Path:
        digest = __import__("hashlib").sha256(self._identity(path).encode()).hexdigest()
        return self._telemetry_root / f"{digest}.json"

    def _open(self, path: str, mode: str = "rb", **kwargs: Any) -> Any:
        identity = self._identity(path)
        telemetry = self._telemetry[path]
        opened: Any | None = None
        for attempt in range(len(self._retry_delays) + 1):
            started = time.perf_counter()
            telemetry.source_open_attempts += 1
            try:
                opened = super()._open(path, mode=mode, **kwargs)
                telemetry.source_open_seconds += time.perf_counter() - started
                break
            except Exception as error:
                telemetry.source_open_seconds += time.perf_counter() - started
                if not self._retryable_exception(error):
                    telemetry.deterministic_failures += 1
                    self._persist_cog(path)
                    raise DeterministicSourceError(
                        f"Protected COG open failed for {identity}"
                    ) from error
                telemetry.transient_failures += 1
                if attempt >= len(self._retry_delays):
                    self._persist_cog(path)
                    raise TransientSourceError(
                        f"Protected COG open retries exhausted for {identity}"
                    ) from error
                telemetry.retries += 1
                time.sleep(self._retry_delays[attempt])
        if opened is None:
            raise AssertionError("unreachable")

        original_fetch = opened.cache.fetcher

        def fetch_with_retries(start: int, end: int) -> bytes:
            for attempt in range(len(self._retry_delays) + 1):
                started = time.perf_counter()
                telemetry.range_requests += 1
                telemetry.bytes_requested += end - start
                try:
                    data = bytes(original_fetch(start, end))
                    telemetry.transfer_seconds += time.perf_counter() - started
                    telemetry.bytes_transferred += len(data)
                    expected_length = max(0, min(end, int(opened.size)) - start)
                    if len(data) != expected_length:
                        telemetry.deterministic_failures += 1
                        self._persist_cog(path)
                        raise DeterministicSourceError(
                            f"COG range integrity failure for {identity}"
                        )
                    self._persist_cog(path)
                    return data
                except DeterministicSourceError:
                    raise
                except Exception as error:
                    telemetry.transfer_seconds += time.perf_counter() - started
                    if not self._retryable_exception(error):
                        telemetry.deterministic_failures += 1
                        self._persist_cog(path)
                        raise DeterministicSourceError(
                            f"Protected COG range failed for {identity}"
                        ) from error
                    telemetry.transient_failures += 1
                    if attempt >= len(self._retry_delays):
                        self._persist_cog(path)
                        raise TransientSourceError(
                            f"Protected COG range retries exhausted for {identity}"
                        ) from error
                    telemetry.retries += 1
                    time.sleep(self._retry_delays[attempt])
            raise AssertionError("unreachable")

        opened.cache.fetcher = fetch_with_retries
        telemetry.object_size_bytes = int(opened.size)
        self._opened_files[path].append(opened)
        self._persist_cog(path)
        return opened

    @staticmethod
    def _retryable_exception(error: Exception) -> bool:
        if isinstance(error, ClientResponseError):
            return int(error.status) in _TRANSIENT_HTTP_STATUSES
        return isinstance(error, (AiohttpClientError, TimeoutError, ConnectionError))

    def _persist_cog(self, path: str) -> None:
        with self._telemetry_lock:
            telemetry = self._telemetry[path]
            caches = [
                file.cache
                for file in self._opened_files[path]
                if file.cache is not None
            ]
            if caches:
                telemetry.cache_hits = max(
                    telemetry.cache_hits,
                    sum(int(cache.hit_count) for cache in caches),
                )
                telemetry.cache_misses = max(
                    telemetry.cache_misses,
                    sum(int(cache.miss_count) for cache in caches),
                )
            telemetry.repeated_range_reuse = telemetry.cache_hits
            atomic_json(self._telemetry_path(path), asdict(telemetry))

    def flush_telemetry(self) -> dict[str, dict[str, Any]]:
        """Persist and return non-secret telemetry keyed by source identity."""
        result: dict[str, dict[str, Any]] = {}
        for path, identity in self._identities.items():
            self._persist_cog(path)
            result[identity] = asdict(self._telemetry[path])
        return result


def native_scene_diagnostics(
    *,
    fmask: np.ndarray,
    crop_support: np.ndarray,
    state_mask: np.ndarray,
    scene_footprint: np.ndarray,
    spectral_present: np.ndarray,
    pixel_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Reduce frozen scene QA on the native Fmask grid.

    ``pixel_weights`` represents exact geometry/pixel overlap fractions when a
    boundary-aware reducer is used.  Omitting it gives unit weights for interior
    native-grid tests.  Opportunity is always
    ``crop_support & state & scene_footprint``; no statewide denominator is used.
    """
    arrays = (fmask, crop_support, state_mask, scene_footprint, spectral_present)
    shape = np.asarray(fmask).shape
    if any(np.asarray(value).shape != shape for value in arrays):
        raise ValueError("native scene QA arrays must have identical shapes")
    weights = np.ones(shape, dtype=np.float64) if pixel_weights is None else np.asarray(
        pixel_weights, dtype=np.float64
    )
    if weights.shape != shape or not np.isfinite(weights).all():
        raise ValueError("pixel weights must be finite and match the native grid")
    if np.any((weights < 0.0) | (weights > 1.0)):
        raise ValueError("pixel weights must lie in 0..1")

    flags = fmask_flags(np.asarray(fmask))
    nonfill = ~flags["fill"]
    opportunity = (
        np.asarray(crop_support, dtype=bool)
        & np.asarray(state_mask, dtype=bool)
        & np.asarray(scene_footprint, dtype=bool)
    )
    spectral = np.asarray(spectral_present, dtype=bool)
    reject_any = opportunity & (~flags["quality"] | ~spectral)
    quality = opportunity & ~reject_any

    def weighted_count(mask: np.ndarray) -> float:
        return float(np.sum(weights[np.asarray(mask, dtype=bool)], dtype=np.float64))

    support_count = weighted_count(opportunity)
    quality_count = weighted_count(quality)
    result = {
        "crop_support_pixel_count": support_count,
        "quality_pass_pixel_count": quality_count,
        "valid_pixel_count": quality_count,
        "cloud_pixel_count": weighted_count(opportunity & nonfill & flags["cloud"]),
        "adjacent_pixel_count": weighted_count(opportunity & nonfill & flags["adjacent"]),
        "shadow_pixel_count": weighted_count(opportunity & nonfill & flags["shadow"]),
        "snow_pixel_count": weighted_count(opportunity & nonfill & flags["snow"]),
        "water_pixel_count": weighted_count(opportunity & nonfill & flags["water"]),
        "moderate_aerosol_pixel_count": weighted_count(
            opportunity & (flags["aerosol"] == 2)
        ),
        "high_aerosol_pixel_count": weighted_count(
            opportunity & (flags["aerosol"] == 3)
        ),
        "reject_any_pixel_count": weighted_count(reject_any),
    }
    result.update(
        {
            "valid_pixel_count": quality_count,
            "crop_support_area_m2": support_count * 900.0,
            "represented_valid_area_m2": quality_count * 900.0,
            "quality_pass_share": quality_count / support_count if support_count else 0.0,
            "cloud_fraction": result["cloud_pixel_count"] / support_count
            if support_count
            else 0.0,
            "snow_fraction": result["snow_pixel_count"] / support_count
            if support_count
            else 0.0,
        }
    )
    return result


def reference_schema(authority_path: Path) -> tuple[set[str], set[str]]:
    """Load and validate the complete accepted ``_v8`` field universes."""
    payload = json.loads(authority_path.read_text(encoding="utf-8"))
    weekly_rows = payload.get("rows", {})
    scene_rows = payload.get("scene_rows", {})
    if not isinstance(weekly_rows, Mapping) or not isinstance(scene_rows, Mapping):
        raise FastPathError("_v8 authority is missing weekly or scene mappings")
    if not weekly_rows or not scene_rows:
        raise FastPathError("_v8 authority has an empty field universe")
    weekly = {key for row in weekly_rows.values() for key in row}
    scene = {key for row in scene_rows.values() for key in row}
    if len(weekly) != 93 or len(scene) != 85:
        raise FastPathError(
            f"Unexpected _v8 schema cardinality: weekly={len(weekly)} scene={len(scene)}"
        )
    return weekly, scene


@dataclass(frozen=True)
class FrozenV8Schema:
    """Complete accepted mixed-export schemas and semantic null contracts."""

    weekly_fields: frozenset[str]
    scene_fields: frozenset[str]

    @classmethod
    def from_authority(cls, authority_path: Path) -> FrozenV8Schema:
        """Load schema identities from the immutable accepted ``_v8`` output."""
        weekly, scene = reference_schema(authority_path)
        if not WEEKLY_NULL_BY_DEFINITION.issubset(weekly):
            raise FastPathError("_v8 weekly schema lost semantic scene placeholders")
        if not SCENE_NULL_BY_DEFINITION.issubset(scene):
            raise FastPathError("_v8 scene schema lost semantic weekly placeholders")
        return cls(frozenset(weekly), frozenset(scene))

    def normalize_weekly(self, substantive: Mapping[str, Any]) -> dict[str, Any]:
        """Build one 93-field weekly row without arbitrary null padding."""
        return self._normalize(
            substantive,
            fields=self.weekly_fields,
            null_fields=WEEKLY_NULL_BY_DEFINITION,
            record_type="WEEKLY",
        )

    def normalize_scene(self, substantive: Mapping[str, Any]) -> dict[str, Any]:
        """Build one 85-field scene row without arbitrary null padding."""
        return self._normalize(
            substantive,
            fields=self.scene_fields,
            null_fields=SCENE_NULL_BY_DEFINITION,
            record_type="SCENE",
        )

    @staticmethod
    def _normalize(
        substantive: Mapping[str, Any],
        *,
        fields: frozenset[str],
        null_fields: frozenset[str],
        record_type: str,
    ) -> dict[str, Any]:
        unexpected = set(substantive) - fields
        if unexpected:
            raise FastPathError(f"Unexpected {record_type} fields: {sorted(unexpected)}")
        forbidden = set(substantive).intersection(null_fields)
        if forbidden:
            raise FastPathError(
                f"Semantically null {record_type} fields were populated: {sorted(forbidden)}"
            )
        required = fields - null_fields
        missing = required - set(substantive)
        if missing:
            raise FastPathError(f"Missing {record_type} fields: {sorted(missing)}")
        if substantive.get("record_type") != record_type:
            raise FastPathError(f"record_type must be {record_type}")
        row = dict(substantive)
        row.update(dict.fromkeys(null_fields))
        if set(row) != fields:
            raise AssertionError("normalized schema cardinality mismatch")
        return row


@dataclass(frozen=True)
class SceneProvenance:
    """Immutable source and crop-support provenance for one scene assignment."""

    state: str
    crop_year: int
    window_key: str
    sensor_stream: str
    source_identity: str
    source_doi: str
    scene_granule_identity: str
    ee_system_index: str
    cmr_concept_id: str
    sensing_time: str
    processing_time: str
    catalogue_timestamp: str
    catalog_cloud_coverage_percent: float | str | None
    crop_support_year: int
    crop_support_native_resolution_m: int = 30
    hls_native_resolution_m: int = 30

    def __post_init__(self) -> None:
        if self.crop_support_year != self.crop_year - 1:
            raise FastPathError("scene provenance requires prior-year crop support")
        if self.crop_support_native_resolution_m != 30:
            raise FastPathError("frozen CDL support resolution is 30 metres")
        if self.hls_native_resolution_m != 30:
            raise FastPathError("frozen HLS native resolution is 30 metres")


def build_scene_row(
    schema: FrozenV8Schema,
    provenance: SceneProvenance,
    diagnostics: Mapping[str, float],
) -> dict[str, Any]:
    """Construct one complete 85-field scene row from local native-grid results."""
    diagnostic_fields = {
        "crop_support_pixel_count",
        "valid_pixel_count",
        "adjacent_pixel_count",
        "cloud_pixel_count",
        "shadow_pixel_count",
        "snow_pixel_count",
        "water_pixel_count",
        "moderate_aerosol_pixel_count",
        "high_aerosol_pixel_count",
        "quality_pass_pixel_count",
        "reject_any_pixel_count",
        "crop_support_area_m2",
        "represented_valid_area_m2",
        "quality_pass_share",
        "cloud_fraction",
        "snow_fraction",
    }
    missing = diagnostic_fields - set(diagnostics)
    if missing:
        raise FastPathError(f"Missing native scene diagnostics: {sorted(missing)}")
    substantive: dict[str, Any] = {
        "record_type": "SCENE",
        **asdict(provenance),
        **{field: diagnostics[field] for field in diagnostic_fields},
        "aerosol_summary": json.dumps(
            {
                "moderate_pixel_count": int(
                    round(diagnostics["moderate_aerosol_pixel_count"])
                ),
                "high_pixel_count": int(
                    round(diagnostics["high_aerosol_pixel_count"])
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    }
    return schema.normalize_scene(substantive)


def authorized_values_equal(field: str, expected: Any, actual: Any) -> bool:
    """Compare values using only the pre-existing Earth Engine batching policy."""
    if expected is None or actual is None:
        return expected is None and actual is None
    numeric = (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    )
    if not numeric:
        return cast(bool, expected == actual)
    absolute = AUTHORIZED_TOLERANCES["default_absolute"]
    if field in QA_SUM_FIELDS:
        absolute = AUTHORIZED_TOLERANCES["qa_sum_absolute"]
    elif field in QA_FRACTION_FIELDS:
        absolute = AUTHORIZED_TOLERANCES["qa_fraction_absolute"]
    relative = AUTHORIZED_TOLERANCES["default_relative"]
    if field in QA_SUM_FIELDS or field in QA_FRACTION_FIELDS:
        relative = 0.0
    return math.isclose(
        float(expected),
        float(actual),
        rel_tol=relative,
        abs_tol=absolute,
    )
