"""Native-grid geospatial primitives for corrected Phase 4B scene diagnostics.

These routines deliberately avoid GDAL's approximate WarpedVRT transformer for
categorical CDL support.  Earth Engine evaluates prior-year CDL at HLS pixel
centres using nearest-neighbour semantics; an exact coordinate transform is
needed because the default GDAL warp approximation changed thousands of class
assignments in the Iowa authority probe.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely  # type: ignore[import-untyped]
from affine import Affine  # type: ignore[import-untyped]
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask  # type: ignore[import-untyped]
from rasterio.io import DatasetReader  # type: ignore[import-untyped]
from rasterio.windows import Window  # type: ignore[import-untyped]
from scipy.ndimage import binary_erosion  # type: ignore[import-untyped]
from shapely.geometry.base import BaseGeometry  # type: ignore[import-untyped]


class NativeGridError(RuntimeError):
    """Raised when native-grid inputs cannot preserve frozen semantics."""


@dataclass(frozen=True)
class BoundaryWeightReference:
    """Immutable sparse 8-bit Earth Engine region-coverage weights."""

    target_crs: str
    transform: Affine
    shape: tuple[int, int]
    denominator: int
    weights: Mapping[tuple[int, int], int]
    authority_v8_sha256: str
    geometry_sha256: str
    method: str = "earth_engine_a8_reference"

    @classmethod
    def load(cls, path: Path) -> BoundaryWeightReference:
        """Load and structurally validate a persisted boundary reference."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("schema_version", -1)) not in {1, 2}:
            raise NativeGridError("Unsupported boundary-weight reference schema")
        denominator = int(payload.get("denominator", 0))
        if denominator != 255:
            raise NativeGridError("Earth Engine boundary weights must use denominator 255")
        encoded_transform = payload.get("transform")
        encoded_shape = payload.get("shape")
        if not isinstance(encoded_transform, list) or len(encoded_transform) != 6:
            raise NativeGridError("Boundary reference has an invalid transform")
        if not isinstance(encoded_shape, list) or len(encoded_shape) != 2:
            raise NativeGridError("Boundary reference has an invalid shape")
        weights: dict[tuple[int, int], int] = {}
        for row in payload.get("weights", []):
            key = (int(row["row"]), int(row["column"]))
            numerator = int(row["weight_numerator_255"])
            if key in weights or not 0 <= numerator <= denominator:
                raise NativeGridError("Boundary reference has duplicate or invalid weights")
            weights[key] = numerator
        if len(weights) != int(payload.get("partial_pixel_count", -1)):
            raise NativeGridError("Boundary reference cardinality does not match its manifest")
        return cls(
            target_crs=str(payload["target_crs"]),
            transform=Affine(*[float(value) for value in encoded_transform]),
            shape=(int(encoded_shape[0]), int(encoded_shape[1])),
            denominator=denominator,
            weights=weights,
            authority_v8_sha256=str(payload["authority_v8_sha256"]),
            geometry_sha256=str(payload["geometry_sha256"]),
            method=str(payload.get("method", "earth_engine_a8_reference")),
        )


def categorical_support_at_pixel_centres(
    source: DatasetReader,
    *,
    destination_crs: CRS | str,
    destination_transform: Affine,
    destination_shape: tuple[int, int],
    category: int,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Sample a categorical raster at exact destination pixel centres.

    The calculation transforms every destination centre into the source CRS and
    directly indexes the containing source pixel.  It therefore avoids the
    default 0.125-source-pixel GDAL warp approximation, while retaining nearest
    categorical semantics and source nodata handling.
    """
    height, width = destination_shape
    if height < 1 or width < 1 or chunk_rows < 1:
        raise ValueError("destination dimensions and chunk_rows must be positive")
    if source.crs is None:
        raise NativeGridError("categorical source has no CRS")
    source_transform = source.transform
    if source_transform.b != 0 or source_transform.d != 0:
        raise NativeGridError("rotated categorical sources are not supported")
    if source_transform.a == 0 or source_transform.e == 0:
        raise NativeGridError("categorical source has a singular transform")

    transformer = Transformer.from_crs(destination_crs, source.crs, always_xy=True)
    output = np.zeros((height, width), dtype=bool)
    columns = np.arange(width, dtype=np.float64)
    x_coordinates = (
        destination_transform.c
        + (columns + 0.5) * destination_transform.a
        + 0.5 * destination_transform.b
    )

    for row_start in range(0, height, chunk_rows):
        row_stop = min(height, row_start + chunk_rows)
        rows = np.arange(row_start, row_stop, dtype=np.float64)
        y_coordinates = (
            destination_transform.f
            + (rows + 0.5) * destination_transform.e
            + 0.5 * destination_transform.d
        )
        destination_x, destination_y = np.meshgrid(x_coordinates, y_coordinates)
        source_x, source_y = transformer.transform(destination_x, destination_y)
        source_columns = np.floor(
            (source_x - source_transform.c) / source_transform.a
        ).astype(np.int64)
        source_rows = np.floor(
            (source_y - source_transform.f) / source_transform.e
        ).astype(np.int64)
        in_bounds = (
            (source_columns >= 0)
            & (source_columns < source.width)
            & (source_rows >= 0)
            & (source_rows < source.height)
        )
        if not np.any(in_bounds):
            continue

        minimum_column = int(source_columns[in_bounds].min())
        maximum_column = int(source_columns[in_bounds].max())
        minimum_row = int(source_rows[in_bounds].min())
        maximum_row = int(source_rows[in_bounds].max())
        window = Window(
            minimum_column,
            minimum_row,
            maximum_column - minimum_column + 1,
            maximum_row - minimum_row + 1,
        )
        values = source.read(1, window=window)
        chunk = np.zeros(source_rows.shape, dtype=bool)
        local_rows = source_rows[in_bounds] - minimum_row
        local_columns = source_columns[in_bounds] - minimum_column
        selected = values[local_rows, local_columns]
        valid = np.ones(selected.shape, dtype=bool)
        if source.nodata is not None:
            valid = selected != source.nodata
        chunk[in_bounds] = valid & (selected == category)
        output[row_start:row_stop] = chunk
    return output


def a8_region_coverage_weights(
    geometry: BaseGeometry,
    *,
    destination_transform: Affine,
    destination_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize area coverage to Earth Engine's observed 8-bit weight lattice.

    Returns a boolean intersection mask and weights on the ``0..255 / 255``
    lattice observed in accepted ``_v8`` scene sums.  Interior pixels are one;
    only boundary pixels require polygon intersections.  This is an explicit
    local approximation to Earth Engine's region rasterizer and must pass the
    authority reconciliation before production use.
    """
    if geometry.is_empty or not geometry.is_valid:
        raise NativeGridError("region geometry must be non-empty and valid")
    height, width = destination_shape
    if height < 1 or width < 1:
        raise ValueError("destination dimensions must be positive")
    pixel_area = abs(destination_transform.a * destination_transform.e)
    if pixel_area <= 0 or destination_transform.b != 0 or destination_transform.d != 0:
        raise NativeGridError("coverage requires a north-up, non-singular grid")

    region_mask = geometry_mask(
        [geometry],
        out_shape=destination_shape,
        transform=destination_transform,
        invert=True,
        all_touched=True,
    )
    boundary = region_mask & ~binary_erosion(
        region_mask,
        structure=np.ones((3, 3), dtype=bool),
        border_value=0,
    )
    rows, columns = np.nonzero(boundary)
    weights = region_mask.astype(np.float64)
    if rows.size == 0:
        return region_mask, weights

    x0 = (
        destination_transform.c
        + columns * destination_transform.a
        + rows * destination_transform.b
    )
    y0 = (
        destination_transform.f
        + columns * destination_transform.d
        + rows * destination_transform.e
    )
    x1 = x0 + destination_transform.a
    y1 = y0 + destination_transform.e
    cells = shapely.box(
        np.minimum(x0, x1),
        np.minimum(y0, y1),
        np.maximum(x0, x1),
        np.maximum(y0, y1),
    )
    fractions = shapely.area(shapely.intersection(cells, geometry)) / pixel_area
    if np.any(~np.isfinite(fractions)) or np.any((fractions < 0) | (fractions > 1)):
        raise NativeGridError("invalid geometry coverage fraction")
    weights[rows, columns] = np.floor(fractions * 255.0) / 255.0
    return region_mask, weights


def portable_boundary_weight_reference(
    geometry: BaseGeometry,
    *,
    target_crs: str,
    destination_transform: Affine,
    destination_shape: tuple[int, int],
    amendment_sha256: str,
    geometry_sha256: str,
) -> BoundaryWeightReference:
    """Build the authorized deterministic local overlap-weight reference."""
    if len(amendment_sha256) != 64 or len(geometry_sha256) != 64:
        raise NativeGridError("Portable boundary identities must be SHA-256 digests")
    _, weights = a8_region_coverage_weights(
        geometry,
        destination_transform=destination_transform,
        destination_shape=destination_shape,
    )
    rows, columns = np.nonzero((weights > 0.0) & (weights < 1.0))
    numerators = np.rint(weights[rows, columns] * 255.0).astype(np.uint8)
    sparse = {
        (int(row), int(column)): int(numerator)
        for row, column, numerator in zip(rows, columns, numerators, strict=True)
    }
    return BoundaryWeightReference(
        target_crs=target_crs,
        transform=destination_transform,
        shape=destination_shape,
        denominator=255,
        weights=sparse,
        authority_v8_sha256=amendment_sha256,
        geometry_sha256=geometry_sha256,
        method="portable_local_floor_overlap_fraction_x255",
    )


def referenced_region_coverage_weights(
    geometry: BaseGeometry,
    *,
    destination_crs: str,
    destination_transform: Affine,
    destination_shape: tuple[int, int],
    reference: BoundaryWeightReference,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact persisted Earth Engine weights to a frozen native grid.

    Exact polygon area does not fully reproduce Earth Engine's 8-bit region
    rasterizer.  The sparse reference supplies every partial cell.  Any geometry
    or grid drift fails closed rather than silently using approximate weights.
    """
    if destination_shape != reference.shape:
        raise NativeGridError("Boundary reference shape does not match destination grid")
    if CRS.from_user_input(destination_crs) != CRS.from_user_input(reference.target_crs):
        raise NativeGridError("Boundary reference CRS does not match destination grid")
    if tuple(destination_transform)[:6] != tuple(reference.transform)[:6]:
        raise NativeGridError("Boundary reference transform does not match destination grid")
    region_mask, local_weights = a8_region_coverage_weights(
        geometry,
        destination_transform=destination_transform,
        destination_shape=destination_shape,
    )
    partial_rows, partial_columns = np.nonzero(
        np.logical_and(region_mask, local_weights < 1.0)
    )
    local_keys = set(zip(partial_rows.tolist(), partial_columns.tolist(), strict=True))
    reference_keys = set(reference.weights)
    if local_keys != reference_keys:
        missing = sorted(local_keys - reference_keys)[:5]
        extra = sorted(reference_keys - local_keys)[:5]
        raise NativeGridError(
            "Boundary reference does not cover the current geometry/grid: "
            f"missing={missing}, extra={extra}"
        )
    weights = region_mask.astype(np.float64)
    for (row, column), numerator in reference.weights.items():
        weights[row, column] = numerator / reference.denominator
    return region_mask, weights


def referenced_support_region_coverage_weights(
    geometry: BaseGeometry,
    support: np.ndarray,
    *,
    destination_crs: str,
    destination_transform: Affine,
    destination_shape: tuple[int, int],
    reference: BoundaryWeightReference,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a sparse exact reference only where crop support can contribute."""
    if support.shape != destination_shape:
        raise NativeGridError("Crop support shape does not match destination grid")
    if destination_shape != reference.shape:
        raise NativeGridError("Boundary reference shape does not match destination grid")
    if CRS.from_user_input(destination_crs) != CRS.from_user_input(reference.target_crs):
        raise NativeGridError("Boundary reference CRS does not match destination grid")
    if tuple(destination_transform)[:6] != tuple(reference.transform)[:6]:
        raise NativeGridError("Boundary reference transform does not match destination grid")
    region_mask, local_weights = a8_region_coverage_weights(
        geometry,
        destination_transform=destination_transform,
        destination_shape=destination_shape,
    )
    if reference.method == "portable_local_floor_overlap_fraction_x255":
        return region_mask, local_weights
    partial_rows, partial_columns = np.nonzero(
        np.logical_and.reduce((region_mask, local_weights < 1.0, support))
    )
    required_keys = set(
        zip(partial_rows.tolist(), partial_columns.tolist(), strict=True)
    )
    reference_keys = set(reference.weights)
    if required_keys != reference_keys:
        missing = sorted(required_keys - reference_keys)[:5]
        extra = sorted(reference_keys - required_keys)[:5]
        raise NativeGridError(
            "Support boundary reference does not cover the current geometry/grid: "
            f"missing={missing}, extra={extra}"
        )
    weights = region_mask.astype(np.float64)
    for (row, column), numerator in reference.weights.items():
        weights[row, column] = numerator / reference.denominator
    return region_mask, weights


def dataset_projection(dataset: Any) -> tuple[CRS, Affine, tuple[int, int]]:
    """Return a validated dataset grid tuple for reusable scene preparation."""
    if dataset.crs is None:
        raise NativeGridError("dataset has no CRS")
    return CRS.from_user_input(dataset.crs), dataset.transform, (dataset.height, dataset.width)


def summarize_support_boundary_disagreements(
    *,
    local_support: Mapping[tuple[int, int], bool],
    authority_support: Mapping[tuple[int, int], bool],
    weight_numerators: Mapping[tuple[int, int], int],
) -> dict[str, Any]:
    """Summarize signed crop-support drift on weighted state-boundary cells."""
    keys = set(local_support)
    if keys != set(authority_support) or keys != set(weight_numerators):
        raise NativeGridError("Support diagnostic key universes must match exactly")
    if any(not 0 <= int(value) <= 255 for value in weight_numerators.values()):
        raise NativeGridError("Support diagnostic weights must use numerators in 0..255")
    local_only = sorted(
        key for key in keys if local_support[key] and not authority_support[key]
    )
    authority_only = sorted(
        key for key in keys if authority_support[key] and not local_support[key]
    )
    signed_numerator = sum(int(weight_numerators[key]) for key in local_only) - sum(
        int(weight_numerators[key]) for key in authority_only
    )
    return {
        "compared_key_count": len(keys),
        "local_only_keys": [list(key) for key in local_only],
        "authority_only_keys": [list(key) for key in authority_only],
        "local_minus_authority_numerator_255": signed_numerator,
        "local_minus_authority_weight": signed_numerator / 255.0,
    }
