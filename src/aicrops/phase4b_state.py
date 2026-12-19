"""State/year configuration and discovery for portable Phase 4B execution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyogrio  # type: ignore[import-untyped]
from pyproj import Transformer
from shapely.geometry.base import BaseGeometry  # type: ignore[import-untyped]
from shapely.ops import transform as transform_geometry  # type: ignore[import-untyped]

from aicrops.phase4b_local import ANALYSIS_CRS, FrozenGrid, target_grid
from aicrops.phase4b_production import SUPPORTED_STATES, SUPPORTED_YEARS, boundary_reference_path

STATE_FIPS = {
    "Iowa": "19",
    "Illinois": "17",
    "Nebraska": "31",
    "Minnesota": "27",
    "Indiana": "18",
    "South Dakota": "46",
    "Kansas": "20",
    "Ohio": "39",
    "Wisconsin": "55",
    "Missouri": "29",
}
SOURCE_ROOT = Path(os.environ.get("AICROPS_PHASE4B_SOURCE_ROOT", "data/raw/phase4b_local/sources"))
TIGER_SHP = SOURCE_ROOT / "tiger2018/extracted/tl_2018_us_state.shp"
SHARED_CDL_ROOT = SOURCE_ROOT / "cdl"


@dataclass(frozen=True)
class StateYearContext:
    """Frozen spatial and temporal identities for one production unit."""

    state: str
    fips: str
    crop_year: int
    cdl_year: int
    geometry: BaseGeometry
    grid: FrozenGrid
    boundary_reference: Path
    cdl_path: Path


def cdl_year_for_crop_year(crop_year: int) -> int:
    """Return the preregistered timing-safe prior-year CDL identity."""
    if crop_year not in SUPPORTED_YEARS:
        raise ValueError(f"Unsupported crop year: {crop_year}")
    return crop_year - 1


def state_geometry(state: str) -> BaseGeometry:
    """Load one frozen TIGER 2018 state and project it exactly to EPSG:5070."""
    if state not in SUPPORTED_STATES:
        raise ValueError(f"Unsupported state: {state}")
    frame = pyogrio.read_dataframe(TIGER_SHP, where=f"STATEFP='{STATE_FIPS[state]}'")
    if len(frame) != 1 or frame.crs is None:
        raise RuntimeError(f"Frozen state geometry is not unique for {state}")
    transformer = Transformer.from_crs(frame.crs, ANALYSIS_CRS, always_xy=True)
    geometry = transform_geometry(transformer.transform, frame.geometry.iloc[0])
    if geometry.is_empty or not geometry.is_valid:
        raise RuntimeError(f"Frozen projected geometry is invalid for {state}")
    return geometry


def state_year_context(state: str, crop_year: int) -> StateYearContext:
    """Resolve deterministic state/year geometry, grid, support, and CDL identities."""
    geometry = state_geometry(state)
    cdl_year = cdl_year_for_crop_year(crop_year)
    return StateYearContext(
        state=state,
        fips=STATE_FIPS[state],
        crop_year=crop_year,
        cdl_year=cdl_year,
        geometry=geometry,
        grid=target_grid(tuple(geometry.bounds)),
        boundary_reference=boundary_reference_path(state),
        cdl_path=(
            SHARED_CDL_ROOT
            / "state"
            / STATE_FIPS[state]
            / f"CDL_{cdl_year}_{STATE_FIPS[state]}.tif"
        ),
    )


def window_bounds(window_key: str, crop_year: int) -> tuple[datetime, datetime]:
    """Decode one frozen complete-week key as an inclusive/exclusive UTC interval."""
    prefix, encoded = window_key.split("_", 1)
    if int(prefix) != crop_year or len(encoded) != 8:
        raise ValueError(f"Window key does not match crop year: {window_key}")
    start = datetime.strptime(encoded, "%Y%m%d").replace(tzinfo=UTC)
    return start, start + timedelta(days=7)


def scenes_for_window(
    metadata_path: Path, state: str, crop_year: int, window_key: str
) -> list[dict[str, Any]]:
    """Select exact frozen CMR metadata rows for one state/week in canonical order."""
    start, end = window_bounds(window_key, crop_year)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected = []
    for row in payload["rows"]:
        if row["state"] != state or int(row["crop_year"]) != crop_year:
            continue
        sensing = datetime.fromisoformat(str(row["sensing_time"]).replace("Z", "+00:00"))
        if start <= sensing < end:
            selected.append(dict(row))
    return sorted(selected, key=lambda row: str(row["ee_system_index"]))
