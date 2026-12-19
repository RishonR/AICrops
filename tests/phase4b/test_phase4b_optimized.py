"""Tests for isolated optimized Phase 4B production primitives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aicrops.phase4b_local import LocalBackendError
from aicrops.phase4b_optimized import (
    ProductionResourcePlan,
    SparseSceneProduct,
    architecture_summary,
    build_shared_scene_plan,
    identity_file_lock,
    load_sparse_product,
    persist_sparse_product,
)


def _row(state: str, window: str = "2020_20200601") -> dict[str, object]:
    return {
        "producer_granule_id": "HLS.S30.shared.v2.0",
        "cmr_concept_id": "G1-LPCLOUD",
        "state": state,
        "crop_year": 2020,
        "window_key": window,
        "sensor_stream": "HLSS30",
        "sensing_time": "2020-05-30T17:00:00Z",
    }


def test_shared_plan_deduplicates_source_not_scientific_assignments() -> None:
    rows = [_row("Iowa"), _row("Illinois")]
    plans = build_shared_scene_plan(rows)
    assert len(plans) == 1
    assert [assignment.state for assignment in plans[0].assignments] == ["Illinois", "Iowa"]
    assert architecture_summary(rows) == {
        "assignment_rows": 2,
        "unique_source_scenes": 1,
        "duplicate_source_assignments_eliminable": 1,
        "source_assignment_reduction_fraction": 0.5,
        "maximum_state_year_reuse": 2,
        "frozen_daily_then_weekly_aggregation_deferred": True,
        "target_blind": True,
    }


def test_shared_plan_fails_on_conflicting_source_identity() -> None:
    rows = [_row("Iowa"), _row("Illinois")]
    rows[1]["sensing_time"] = "2020-05-31T17:00:00Z"
    with pytest.raises(LocalBackendError, match="Conflicting immutable metadata"):
        build_shared_scene_plan(rows)


def test_sparse_product_round_trip_and_integrity(tmp_path: Path) -> None:
    product = SparseSceneProduct(
        pixel_indices=np.array([1, 8], dtype=np.int64),
        ndvi=np.array([0.2, np.nan], dtype=np.float32),
        evi=np.array([0.3, np.nan], dtype=np.float32),
        ndmi=np.array([0.4, np.nan], dtype=np.float32),
        nbr2=np.array([0.5, np.nan], dtype=np.float32),
        quality=np.array([True, False], dtype=np.bool_),
    )
    path = tmp_path / "scene.npz"
    digest = persist_sparse_product(path, product)
    restored = load_sparse_product(path, digest)
    assert np.array_equal(restored.pixel_indices, product.pixel_indices)
    assert np.array_equal(restored.ndvi, product.ndvi, equal_nan=True)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(LocalBackendError, match="integrity"):
        load_sparse_product(path, digest)


def test_resource_plan_enforces_windows_headroom() -> None:
    ProductionResourcePlan(process_workers=6).validate()
    with pytest.raises(ValueError, match="RAM ceiling"):
        ProductionResourcePlan(ram_ceiling_bytes=25 * 1024**3).validate()


def test_identity_file_lock_operates_on_current_platform(tmp_path: Path) -> None:
    with identity_file_lock(tmp_path, "scene|B02"):
        assert len(list(tmp_path.glob("*.lock"))) == 1
