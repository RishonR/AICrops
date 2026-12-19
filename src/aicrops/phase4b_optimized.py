"""Optimized, target-blind Phase 4B local-production orchestration primitives.

The module does not alter the frozen raster science. It deduplicates shared HLS source
identities, coordinates cross-process downloads, persists checksum-validated compact
scene products, and executes independent production units in a bounded process pool.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from aicrops.phase4b_local import BoundedCache, LocalBackendError, SourceAsset, download_asset

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class ProductionResourcePlan:
    """Bounded machine-specific resources for the i7-14700K/32-GB workstation."""

    process_workers: int = 6
    download_workers: int = 8
    ram_ceiling_bytes: int = 24 * 1024**3
    block_size: int = 512
    normal_working_bytes: int = 100 * 1024**3
    hard_working_bytes: int = 120 * 1024**3
    emergency_free_bytes: int = 50 * 1024**3

    def validate(self) -> None:
        """Reject unsafe or unbenchmarked resource requests."""
        if self.process_workers not in {1, 2, 4, 6, 8, 12, 16}:
            raise ValueError("Process workers must be one of the controlled benchmark levels")
        if not 1 <= self.download_workers <= 16:
            raise ValueError("Download workers must be in 1..16")
        if not 256 <= self.block_size <= 2048:
            raise ValueError("Block size must remain bounded in 256..2048")
        if self.ram_ceiling_bytes > 24 * 1024**3:
            raise ValueError("Production RAM ceiling must leave at least 8 GiB for Windows")
        if self.normal_working_bytes > self.hard_working_bytes:
            raise ValueError("Normal working target exceeds hard ceiling")


@dataclass(frozen=True)
class SceneAssignment:
    """One use of an immutable HLS scene in a state/year/window aggregation."""

    producer_granule_id: str
    cmr_concept_id: str
    state: str
    crop_year: int
    window_key: str
    sensor_stream: str
    sensing_time: str


@dataclass(frozen=True)
class SharedScenePlan:
    """A unique source scene and every frozen aggregation assignment using it."""

    producer_granule_id: str
    cmr_concept_id: str
    sensor_stream: str
    sensing_time: str
    assignments: tuple[SceneAssignment, ...]


@dataclass(frozen=True)
class SparseSceneProduct:
    """Compact aligned scene values at static crop-support pixel positions.

    Products remain state/year specific because prior-year CDL support differs by
    state and crop year. Pixel positions preserve the frozen target-grid ordering;
    no reduction or temporal aggregation is performed here.
    """

    pixel_indices: np.ndarray
    ndvi: np.ndarray
    evi: np.ndarray
    ndmi: np.ndarray
    nbr2: np.ndarray
    quality: np.ndarray

    def validate(self) -> None:
        """Require aligned one-dimensional arrays and immutable scientific dtypes."""
        arrays = (self.pixel_indices, self.ndvi, self.evi, self.ndmi, self.nbr2, self.quality)
        lengths = {array.size for array in arrays}
        if len(lengths) != 1 or any(array.ndim != 1 for array in arrays):
            raise ValueError("Sparse scene-product arrays must be aligned and one-dimensional")
        if self.pixel_indices.dtype != np.int64:
            raise ValueError("Pixel indices must use int64 target-grid offsets")
        if any(array.dtype != np.float32 for array in (self.ndvi, self.evi, self.ndmi, self.nbr2)):
            raise ValueError("Index arrays must preserve float32 local-backend values")
        if self.quality.dtype != np.bool_:
            raise ValueError("Quality mask must be boolean")


def build_shared_scene_plan(rows: Sequence[Mapping[str, Any]]) -> tuple[SharedScenePlan, ...]:
    """Deduplicate immutable HLS sources while preserving every frozen assignment."""
    grouped: dict[str, list[SceneAssignment]] = defaultdict(list)
    identities: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        assignment = SceneAssignment(
            producer_granule_id=str(row["producer_granule_id"]),
            cmr_concept_id=str(row["cmr_concept_id"]),
            state=str(row["state"]),
            crop_year=int(row["crop_year"]),
            window_key=str(row["window_key"]),
            sensor_stream=str(row["sensor_stream"]),
            sensing_time=str(row["sensing_time"]),
        )
        identity = assignment.producer_granule_id
        fixed = (assignment.cmr_concept_id, assignment.sensor_stream, assignment.sensing_time)
        if identity in identities and identities[identity] != fixed:
            raise LocalBackendError(f"Conflicting immutable metadata for {identity}")
        identities[identity] = fixed
        grouped[identity].append(assignment)
    return tuple(
        SharedScenePlan(
            producer_granule_id=identity,
            cmr_concept_id=identities[identity][0],
            sensor_stream=identities[identity][1],
            sensing_time=identities[identity][2],
            assignments=tuple(
                sorted(grouped[identity], key=lambda x: (x.crop_year, x.state, x.window_key))
            ),
        )
        for identity in sorted(grouped)
    )


@contextmanager
def identity_file_lock(lock_root: Path, identity: str) -> Iterator[None]:
    """Serialize one cache identity across Windows production processes."""
    lock_root.mkdir(parents=True, exist_ok=True)
    path = lock_root / f"{hashlib.sha256(identity.encode()).hexdigest()}.lock"
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if handle.tell() == handle.seek(0, os.SEEK_END):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl: Any = __import__("fcntl")

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl = __import__("fcntl")

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def download_asset_once(asset: SourceAsset, cache: BoundedCache) -> Path:
    """Download a shared source exactly once across concurrent production workers."""
    with identity_file_lock(cache.state / "locks", asset.identity):
        hit = cache.get(asset.identity)
        return hit if hit is not None else download_asset(asset, cache)


def persist_sparse_product(path: Path, product: SparseSceneProduct) -> str:
    """Atomically persist a compact product and return its exact SHA-256."""
    product.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as output:
            np.savez_compressed(output, **asdict(product))
            output.flush()
            os.fsync(output.fileno())
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, path)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def load_sparse_product(path: Path, expected_sha256: str) -> SparseSceneProduct:
    """Load a checksum-validated compact product without allowing pickled data."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise LocalBackendError(f"Sparse product integrity failure: {path.name}")
    with np.load(path, allow_pickle=False) as payload:
        product = SparseSceneProduct(**{name: payload[name] for name in payload.files})
    product.validate()
    return product


def map_process_units(
    function: Callable[[T], R], units: Sequence[T], resource_plan: ProductionResourcePlan
) -> list[R]:
    """Execute independent scientific units in deterministic input order."""
    import concurrent.futures

    resource_plan.validate()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=resource_plan.process_workers
    ) as executor:
        return list(executor.map(function, units))


def architecture_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Quantify source deduplication without claiming compute equivalence."""
    plans = build_shared_scene_plan(rows)
    assignments = sum(len(plan.assignments) for plan in plans)
    return {
        "assignment_rows": assignments,
        "unique_source_scenes": len(plans),
        "duplicate_source_assignments_eliminable": assignments - len(plans),
        "source_assignment_reduction_fraction": (
            (assignments - len(plans)) / assignments if assignments else 0.0
        ),
        "maximum_state_year_reuse": max((len(plan.assignments) for plan in plans), default=0),
        "frozen_daily_then_weekly_aggregation_deferred": True,
        "target_blind": True,
    }


def write_architecture_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a deterministic non-secret architecture manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)
