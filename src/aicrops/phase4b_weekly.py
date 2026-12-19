"""Portable corrected Phase 4B weekly computation kernel.

The kernel contains no provider, filesystem, scheduler, or multiprocessing code.
Callers prepare aligned 30 m EPSG:5070 arrays locally or on a distributed backend,
then invoke these functions to preserve the frozen Earth Engine composition and QA
semantics.
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aicrops.hls_phase4b import classify_missingness
from aicrops.phase4b_fast import FrozenV8Schema
from aicrops.phase4b_local import compute_index_arrays, fmask_flags, nanmedian_stack

INDEX_NAMES = ("ndvi", "evi", "ndmi", "nbr2")
REFLECTANCE_NAMES = ("blue", "green", "red", "nir", "swir1", "swir2")
PORTABLE_SPECTRAL_GRID_CONTRACT: dict[str, str | int | bool] = {
    "target_crs": "EPSG:5070",
    "target_resolution_m": 30,
    "target_sampling": "pixel_centres",
    "reflectance_dtype": "float32",
    "reduction_dtype": "float64",
    "reflectance_resampling": "bilinear_nodata_normalized",
    "categorical_resampling": "nearest_pixel_centre",
    "mask_order": "source_nodata_then_fmask_then_index_finite",
    "composition_order": "scene_index_then_utc_day_median_then_week_median",
    "scene_order": "canonical_scene_id",
    "outcome_inputs_permitted": False,
}


def weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: Sequence[float],
    *,
    chunk_size: int = 1_000_000,
    workers: int = 1,
    scratch_dir: str | Path | None = None,
) -> np.ndarray:
    """Return deterministic float64 inverse-CDF weighted quantiles.

    Non-finite values/weights and non-positive weights are excluded. Input is
    scanned in chunks, so memory-mapped arrays need not be copied wholesale.
    ``scratch_dir`` additionally stores the sortable valid pairs in a temporary
    memmap. ``workers`` is accepted as an execution-planning parameter; results
    deliberately do not depend on worker partitioning.
    """
    value_array = np.asanyarray(values)
    weight_array = np.asanyarray(weights)
    if value_array.shape != weight_array.shape:
        raise ValueError("Values and weights must have identical shape")
    if chunk_size < 1 or workers < 1:
        raise ValueError("chunk_size and workers must be positive")
    requested = np.asarray(quantiles, dtype=np.float64)
    if requested.ndim != 1 or not np.isfinite(requested).all():
        raise ValueError("Quantiles must be a finite one-dimensional sequence")
    if np.any((requested < 0.0) | (requested > 1.0)):
        raise ValueError("Quantiles must lie in 0..1")

    flat_values = value_array.reshape(-1)
    flat_weights = weight_array.reshape(-1)
    chunks: list[np.ndarray] = []
    valid_count = 0
    for start in range(0, flat_values.size, chunk_size):
        stop = min(start + chunk_size, flat_values.size)
        chunk_values = np.asarray(flat_values[start:stop], dtype=np.float64)
        chunk_weights = np.asarray(flat_weights[start:stop], dtype=np.float64)
        valid = (
            np.isfinite(chunk_values)
            & np.isfinite(chunk_weights)
            & (chunk_weights > 0.0)
        )
        if np.any(valid):
            pairs = np.empty(
                int(np.count_nonzero(valid)),
                dtype=[("value", "<f8"), ("weight", "<f8")],
            )
            pairs["value"] = chunk_values[valid]
            pairs["weight"] = chunk_weights[valid]
            if scratch_dir is None:
                chunks.append(pairs)
            valid_count += pairs.size
    if not valid_count:
        return np.full(requested.shape, np.nan, dtype=np.float64)

    temporary: Any = None
    if scratch_dir is None:
        pairs = np.concatenate(chunks)
    else:
        temporary = tempfile.NamedTemporaryFile(
            dir=Path(scratch_dir), suffix=".weighted-quantiles", delete=False
        )
        temporary.close()
        pair_dtype = np.dtype([("value", "<f8"), ("weight", "<f8")])
        pairs = np.memmap(temporary.name, mode="w+", dtype=pair_dtype, shape=(valid_count,))
        offset = 0
        for start in range(0, flat_values.size, chunk_size):
            stop = min(start + chunk_size, flat_values.size)
            chunk_values = np.asarray(flat_values[start:stop], dtype=np.float64)
            chunk_weights = np.asarray(flat_weights[start:stop], dtype=np.float64)
            valid = (
                np.isfinite(chunk_values)
                & np.isfinite(chunk_weights)
                & (chunk_weights > 0.0)
            )
            count = int(np.count_nonzero(valid))
            pairs["value"][offset : offset + count] = chunk_values[valid]
            pairs["weight"][offset : offset + count] = chunk_weights[valid]
            offset += count
    try:
        pairs.sort(order="value", kind="stable")
        cumulative = np.cumsum(pairs["weight"], dtype=np.float64)
        total = cumulative[-1]
        positions = np.searchsorted(cumulative, requested * total, side="left")
        positions = np.minimum(positions, valid_count - 1)
        return np.asarray(pairs["value"][positions], dtype=np.float64)
    finally:
        if isinstance(pairs, np.memmap):
            pairs.flush()
            del pairs
        if temporary is not None:
            Path(temporary.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class AlignedObservation:
    """One HLS scene prepared on the frozen EPSG:5070 analysis grid."""

    scene_id: str
    acquisition_day_utc: str
    reflectance: Mapping[str, np.ndarray]
    crop_support: np.ndarray
    footprint: np.ndarray
    fmask: np.ndarray

    def validate(self) -> tuple[int, int]:
        """Validate shared array shape, index names, and Fmask representation."""
        if set(self.reflectance) != set(REFLECTANCE_NAMES):
            raise ValueError("Aligned observation must contain all six frozen reflectance bands")
        arrays = [
            *self.reflectance.values(),
            self.crop_support,
            self.footprint,
            self.fmask,
        ]
        shape = np.asarray(arrays[0]).shape
        if len(shape) != 2 or any(np.asarray(array).shape != shape for array in arrays):
            raise ValueError("Aligned observation arrays must share one two-dimensional grid")
        fmask = np.asarray(self.fmask)
        if not np.issubdtype(fmask.dtype, np.integer):
            raise ValueError("Fmask must be an integer array")
        return int(shape[0]), int(shape[1])


def prepare_observation_indices(
    observation: AlignedObservation,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Apply frozen QA to indices and return per-scene weekly diagnostic masks."""
    observation.validate()
    support = np.asarray(observation.crop_support, dtype=bool)
    footprint = np.asarray(observation.footprint, dtype=bool)
    reflectance = {
        name: np.asarray(values, dtype=np.float32)
        for name, values in observation.reflectance.items()
    }
    valid_reflectance = np.logical_and.reduce(
        tuple(np.isfinite(values) for values in reflectance.values())
    )
    flags = fmask_flags(np.asarray(observation.fmask))
    opportunity = np.logical_and(support, footprint)
    fmask_valid = np.logical_not(flags["fill"])
    cloud = np.logical_or.reduce(
        (flags["cloud"], flags["adjacent"], flags["shadow"])
    )
    quality = np.logical_and.reduce(
        (
            opportunity,
            valid_reflectance,
            np.logical_not(cloud),
            np.logical_not(flags["snow"]),
            np.logical_not(flags["water"]),
            np.not_equal(flags["aerosol"], 3),
            np.logical_not(flags["fill"]),
        )
    )
    # Nonlinear indices are intentionally computed here, after callers have
    # aligned each reflectance band to the frozen analysis grid.
    computed_indices = compute_index_arrays(reflectance)
    indices = {
        name: np.where(quality, values, np.nan)
        for name, values in computed_indices.items()
    }
    diagnostics = {
        "opportunity": opportunity,
        "cloud": np.logical_and.reduce((opportunity, fmask_valid, cloud)),
        "snow": np.logical_and.reduce((opportunity, fmask_valid, flags["snow"])),
        **{
            f"aerosol_{level}": np.logical_and.reduce(
                (opportunity, fmask_valid, np.equal(flags["aerosol"], level))
            )
            for level in range(4)
        },
        "quality": quality,
    }
    return indices, diagnostics


def compose_weekly_indices(
    observations: Sequence[AlignedObservation],
) -> dict[str, np.ndarray]:
    """Apply pixelwise daily median followed by pixelwise weekly median."""
    if not observations:
        raise ValueError("At least one aligned observation is required")
    by_day: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    shape = observations[0].validate()
    for observation in sorted(observations, key=lambda item: item.scene_id):
        if observation.validate() != shape:
            raise ValueError("All observations must use the same analysis grid")
        indices, _ = prepare_observation_indices(observation)
        for name, values in indices.items():
            by_day[observation.acquisition_day_utc][name].append(values)
    result: dict[str, np.ndarray] = {}
    for name in INDEX_NAMES:
        daily = [
            nanmedian_stack(by_day[day][name])
            for day in sorted(by_day)
            if by_day[day][name]
        ]
        result[name] = nanmedian_stack(daily)
    return result


def reduce_weekly_qa(
    observations: Sequence[AlignedObservation],
    *,
    region_weights: np.ndarray,
) -> dict[str, float]:
    """Reduce frozen QA sums and valid union with weighted state-boundary cells."""
    if not observations:
        raise ValueError("At least one aligned observation is required")
    shape = observations[0].validate()
    weights = np.asarray(region_weights, dtype=np.float64)
    if weights.shape != shape or not np.isfinite(weights).all():
        raise ValueError("Region weights must be finite and match the analysis grid")
    if np.any(np.logical_or(weights < 0.0, weights > 1.0)):
        raise ValueError("Region weights must lie in 0..1")
    summed = {
        name: np.zeros(shape, dtype=np.uint32)
        for name in (
            "opportunity",
            "cloud",
            "snow",
            "aerosol_0",
            "aerosol_1",
            "aerosol_2",
            "aerosol_3",
        )
    }
    valid_union = np.zeros(shape, dtype=bool)
    for observation in sorted(observations, key=lambda item: item.scene_id):
        if observation.validate() != shape:
            raise ValueError("All observations must use the same analysis grid")
        _, diagnostics = prepare_observation_indices(observation)
        for name in summed:
            summed[name] += diagnostics[name]
        valid_union = np.logical_or(valid_union, diagnostics["quality"])
    result = {
        name: float(np.sum(values * weights, dtype=np.float64))
        for name, values in summed.items()
    }
    result["quality"] = float(np.sum(weights[valid_union], dtype=np.float64))
    return result


def spatial_statistics_with_region_weights(
    values: np.ndarray,
    region_weights: np.ndarray,
    *,
    chunk_size: int = 1_000_000,
    workers: int = 1,
    scratch_dir: str | Path | None = None,
) -> dict[str, float | int]:
    """Reduce weekly values with Earth Engine region-weight mean/std semantics.

    Count remains the number of unmasked intersecting pixels. Quantiles use the
    Phase 4B amendment's exact inverse-CDF region-weight definition.
    """
    array = np.asanyarray(values)
    weights = np.asanyarray(region_weights)
    if array.shape != weights.shape:
        raise ValueError("Weekly values and region weights must have identical shape")
    if chunk_size < 1 or workers < 1:
        raise ValueError("chunk_size and workers must be positive")
    flat_values = array.reshape(-1)
    flat_weights = weights.reshape(-1)
    count = 0
    total_weight = 0.0
    weighted_sum = 0.0
    weighted_square_sum = 0.0
    for start in range(0, flat_values.size, chunk_size):
        stop = min(start + chunk_size, flat_values.size)
        chunk_values = np.asarray(flat_values[start:stop], dtype=np.float64)
        chunk_weights = np.asarray(flat_weights[start:stop], dtype=np.float64)
        valid = (
            np.isfinite(chunk_values)
            & np.isfinite(chunk_weights)
            & (chunk_weights > 0.0)
        )
        if not np.any(valid):
            continue
        finite = chunk_values[valid]
        finite_weights = chunk_weights[valid]
        count += int(finite.size)
        total_weight += float(np.sum(finite_weights, dtype=np.float64))
        weighted_sum += float(np.sum(finite * finite_weights, dtype=np.float64))
        weighted_square_sum += float(
            np.sum(finite_weights * np.square(finite), dtype=np.float64)
        )
    if not count:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p10": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "stdDev": float("nan"),
            "count": 0,
        }
    mean = weighted_sum / total_weight
    variance = max(0.0, weighted_square_sum / total_weight - mean * mean)
    p10, p25, median, p75, p90 = weighted_quantiles(
        array,
        weights,
        (0.10, 0.25, 0.50, 0.75, 0.90),
        chunk_size=chunk_size,
        workers=workers,
        scratch_dir=scratch_dir,
    )
    return {
        "mean": mean,
        "median": float(median),
        "p10": float(p10),
        "p25": float(p25),
        "p75": float(p75),
        "p90": float(p90),
        "stdDev": float(np.sqrt(variance)),
        "count": count,
    }


def build_weekly_row(
    *,
    schema: FrozenV8Schema,
    identity: Mapping[str, Any],
    statistics: Mapping[str, Any],
    qa: Mapping[str, float],
    crop_support_count: int,
    processing_times: Mapping[str, str],
) -> dict[str, Any]:
    """Construct one complete 93-field weekly row from corrected reductions."""
    required_qa = {
        "opportunity",
        "cloud",
        "snow",
        "aerosol_0",
        "aerosol_1",
        "aerosol_2",
        "aerosol_3",
        "quality",
    }
    missing_qa = required_qa - set(qa)
    if missing_qa:
        raise ValueError(f"Missing weekly QA fields: {sorted(missing_qa)}")
    required_statistics = {
        f"{index}_{suffix}"
        for index in INDEX_NAMES
        for suffix in (
            "mean",
            "median",
            "p10",
            "p25",
            "p75",
            "p90",
            "stdDev",
            "count",
        )
    }
    missing_statistics = required_statistics - set(statistics)
    if missing_statistics:
        raise ValueError(f"Missing weekly statistics: {sorted(missing_statistics)}")
    opportunity = float(qa["opportunity"])
    quality = int(round(float(qa["quality"])))
    cloud_fraction = float(qa["cloud"]) / opportunity if opportunity else 0.0
    snow_fraction = float(qa["snow"]) / opportunity if opportunity else 0.0
    quality_pass_share = quality / crop_support_count if crop_support_count else 0.0
    missingness_category = classify_missingness(
        source_count=int(identity["source_observation_count"]),
        cloud_fraction=cloud_fraction,
        snow_fraction=snow_fraction,
        valid_pixel_count=quality,
        required_bands_present=not bool(identity.get("processing_failed", False)),
        processing_failed=bool(identity.get("processing_failed", False)),
        quality_pass_fraction=quality_pass_share,
    )
    normalized_statistics = dict(statistics)
    for index in INDEX_NAMES:
        p25 = statistics[f"{index}_p25"]
        p75 = statistics[f"{index}_p75"]
        normalized_statistics[f"{index}_iqr"] = (
            None if p25 is None or p75 is None else float(p75) - float(p25)
        )
    if missingness_category != "VALID":
        for field in required_statistics | {
            f"{index}_iqr" for index in INDEX_NAMES
        }:
            normalized_statistics[field] = None
    substantive: dict[str, Any] = {
        "record_type": "WEEKLY",
        **identity,
        **normalized_statistics,
        **{name: float(qa[name]) for name in required_qa - {"quality"}},
        "crop_support_pixel_count": crop_support_count,
        "crop_support_area_m2": crop_support_count * 900.0,
        "valid_pixel_count": quality,
        "represented_valid_area_m2": quality * 900.0,
        "quality_pass_share": quality_pass_share,
        "cloud_fraction": cloud_fraction,
        "snow_fraction": snow_fraction,
        "hls_processing_times": json.dumps(
            list(processing_times.values()), separators=(",", ":")
        ),
        "hls_processing_map": json.dumps(
            dict(processing_times), sort_keys=True, separators=(",", ":")
        ),
        "missingness_category": missingness_category,
    }
    for level in range(4):
        substantive[f"aerosol_level_{level}_fraction"] = (
            float(qa[f"aerosol_{level}"]) / opportunity if opportunity else 0.0
        )
    return schema.normalize_weekly(substantive)
