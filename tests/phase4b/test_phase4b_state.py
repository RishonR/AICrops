from __future__ import annotations

import json
import os
from pathlib import Path

from scripts.run_phase4b_corrected_week import GRID_SHAPE, GRID_TRANSFORM

from aicrops.phase4b_state import (
    cdl_year_for_crop_year,
    scenes_for_window,
    state_year_context,
)

RUNTIME_ROOT = Path(
    os.environ.get("AICROPS_PHASE4B_RUNTIME_ROOT", ".")
)
METADATA = RUNTIME_ROOT / "data/raw/phase4b/cmr_us_scene_metadata.json"
AUTHORITY = RUNTIME_ROOT / "data/raw/phase4b/weekly_state_window_metrics.json"


def test_prior_year_cdl_mapping_is_exact_for_full_scope() -> None:
    assert [cdl_year_for_crop_year(year) for year in range(2017, 2026)] == list(
        range(2016, 2025)
    )


def test_iowa_context_preserves_adopted_grid_and_boundary() -> None:
    context = state_year_context("Iowa", 2020)
    assert context.cdl_year == 2019
    assert context.grid.transform == GRID_TRANSFORM
    assert (context.grid.height, context.grid.width) == GRID_SHAPE
    assert context.boundary_reference.name == "iowa_epsg5070_boundary_weights.json"


def test_generalized_scene_selection_preserves_iowa_authority_identity() -> None:
    selected = scenes_for_window(METADATA, "Iowa", 2020, "2020_20200413")
    actual = [str(row["ee_system_index"]) for row in selected]
    authority = json.loads(AUTHORITY.read_text())
    expected = json.loads(authority["rows"]["Iowa|2020_20200413"]["available_scene_ids"])
    assert actual == sorted(expected)
    assert len(actual) == 76


def test_non_iowa_context_has_distinct_parameterized_grid() -> None:
    context = state_year_context("Illinois", 2020)
    assert context.state == "Illinois"
    assert context.fips == "17"
    assert context.cdl_year == 2019
    assert context.grid.transform != GRID_TRANSFORM
    assert context.boundary_reference.name == "illinois_epsg5070_portable_weights.json"
