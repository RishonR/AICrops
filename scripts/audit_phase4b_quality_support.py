"""Independently reduce raw HLS QA into weighted support for two CDL inputs.

Shares only source localization, exact resampling, and frozen geometry primitives
with production. Does not call prepare_observation_indices, build_weekly_row,
classify_missingness, or any production QA/weekly aggregation routine.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import rasterio  # type: ignore[import-untyped]
from rasterio.windows import Window  # type: ignore[import-untyped]

from aicrops.phase4b_local import BoundedCache, atomic_json
from aicrops.phase4b_native import (
    BoundaryWeightReference,
    categorical_support_at_pixel_centres,
    referenced_support_region_coverage_weights,
)
from aicrops.phase4b_state import state_year_context
from scripts.run_phase4b_corrected_week import (
    _band_names,
    _conservative_source_window_on_target,
    _ExactGridReader,
    _localize,
    _polygonal_geometry,
    _sha256,
    _source_asset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-cdl", type=Path, required=True)
    parser.add_argument("--new-cdl", type=Path, required=True)
    parser.add_argument("--old-boundary", type=Path, required=True)
    parser.add_argument("--new-boundary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    authority_path = Path("data/raw/phase4b/weekly_state_window_metrics.json")
    expected = json.loads(authority_path.read_text())["rows"]["Iowa|2017_20170710"]
    scene_ids = json.loads(expected["available_scene_ids"])
    links_path = Path("data/raw/phase4b_local/state/iowa_2017_cmr_links.json")
    links = json.loads(links_path.read_text())["rows"]
    context = state_year_context("Iowa", 2017)
    shape = (context.grid.height, context.grid.width)
    transform = context.grid.transform
    geometry = _polygonal_geometry(Path("data/raw/phase4b_fast/ee_iowa_feature_raw.json"))
    support_weights: dict[str, np.ndarray] = {}
    for name, cdl, boundary in (
        ("old", args.old_cdl, args.old_boundary),
        ("new", args.new_cdl, args.new_boundary),
    ):
        with rasterio.open(cdl) as source:
            support = categorical_support_at_pixel_centres(
                source,
                destination_crs="EPSG:5070",
                destination_transform=transform,
                destination_shape=shape,
                category=1,
                chunk_rows=128,
            )
        _, weights = referenced_support_region_coverage_weights(
            geometry,
            support,
            destination_crs="EPSG:5070",
            destination_transform=transform,
            destination_shape=shape,
            reference=BoundaryWeightReference.load(boundary),
        )
        support_weights[name] = np.where(support, np.rint(weights * 255), 0).astype("uint16")
        del weights, support
    cache = BoundedCache(Path("data/raw/phase4b_fast/weekly_cache"))
    shared = BoundedCache(Path("data/raw/phase4b_local"))
    identities = {
        scene: {
            band: _source_asset(links[scene], band, url).identity
            for band, url in links[scene]["links"].items()
        }
        for scene in scene_ids
    }
    lease = f"independent_iowa_20170710_{os.getpid()}"
    cache.acquire_lease(
        lease, {v for bands in identities.values() for v in bands.values()}, allow_missing=True
    )
    status = args.output.with_suffix(".status.json")
    try:
        paths = _localize(scene_ids, links, cache, shared, 4, status)
        union = np.zeros(shape, dtype=bool)
        ledger: list[dict[str, Any]] = []

        def scene_quality(scene: str) -> tuple[tuple[int, int, int, int], np.ndarray, list[Any]]:
            block_rows: list[Any] = []
            with ExitStack() as stack:
                readers = {}
                for band, path in paths[scene].items():
                    protected = stack.enter_context(
                        cache.source_reader(
                            identities[scene][band], path, owner={"audit": lease, "scene": scene}
                        )
                    )
                    source = stack.enter_context(rasterio.open(protected))
                    readers[band] = _ExactGridReader(
                        source, categorical=band == "Fmask", target_transform=transform
                    )
                envelope = _conservative_source_window_on_target(
                    readers["Fmask"].source, target_transform=transform, target_shape=shape
                )
                r0, r1, c0, c1 = envelope
                passed = np.zeros((r1 - r0, c1 - c0), dtype=bool)
                for row in range(r0, r1, 256):
                    for col in range(c0, c1, 256):
                        height, width = min(256, r1 - row), min(256, c1 - col)
                        sl = np.s_[row : row + height, col : col + width]
                        if not any(np.any(w[sl]) for w in support_weights.values()):
                            continue
                        window = Window(col, row, width, height)
                        qa = readers["Fmask"].read(1, window=window, out_dtype="uint8")
                        footprint = np.ones(qa.shape, dtype=bool)
                        finite = np.ones(qa.shape, dtype=bool)
                        if np.any(qa != 255):
                            for band in _band_names(
                                links[scene]["metadata"]["sensor_stream"]
                            ).values():
                                values, mask = readers[band].read_reflectance_with_nearest_mask(
                                    window
                                )
                                footprint &= mask > 0
                                finite &= np.isfinite(values)
                        else:
                            footprint[:] = False
                        flags = {
                            "fill": qa == 255,
                            "cloud": (qa & 2) != 0,
                            "adjacent": (qa & 4) != 0,
                            "shadow": (qa & 8) != 0,
                            "snow": (qa & 16) != 0,
                            "water": (qa & 32) != 0,
                            "high_aerosol": (qa >> 6) == 3,
                            "no_footprint": ~footprint,
                            "nonfinite": ~finite,
                        }
                        good = ~np.logical_or.reduce(tuple(flags.values()))
                        passed[row - r0 : row - r0 + height, col - c0 : col - c0 + width] = good
                        for name, support_weight in support_weights.items():
                            w = support_weight[sl]
                            record = {
                                "scene": scene,
                                "sensor": links[scene]["metadata"]["sensor_stream"],
                                "support": name,
                                "row": row,
                                "column": col,
                                "support_n255": int(w.sum()),
                                "passing_n255": int(w[good].sum()),
                                **{
                                    flag + "_n255": int(w[mask].sum())
                                    for flag, mask in flags.items()
                                },
                            }
                            histogram = np.bincount(qa.ravel(), weights=w.ravel(), minlength=256)
                            record["qa_class_n255"] = {
                                str(i): int(v) for i, v in enumerate(histogram) if v
                            }
                            block_rows.append(record)
            return envelope, passed, block_rows

        with ThreadPoolExecutor(max_workers=2) as pool:
            for index, (scene, result) in enumerate(
                zip(scene_ids, pool.map(scene_quality, scene_ids), strict=True), 1
            ):
                (r0, r1, c0, c1), passed, block_rows = result
                target = union[r0:r1, c0:c1]
                added = passed & ~target
                added_counts = {
                    name: int(w[r0:r1, c0:c1][added].sum()) for name, w in support_weights.items()
                }
                target |= passed
                ledger.append(
                    {"scene": scene, "incremental_union_n255": added_counts, "blocks": block_rows}
                )
                atomic_json(
                    status,
                    {
                        "status": "AUDITING",
                        "completed_scenes": index,
                        "total_scenes": len(scene_ids),
                    },
                )
        summaries = {}
        for name, weight in support_weights.items():
            denominator_n255 = int(weight.sum())
            numerator_n255 = int(weight[union].sum())
            numerator, denominator = round(numerator_n255 / 255), round(denominator_n255 / 255)
            summaries[name] = {
                "numerator_n255": numerator_n255,
                "denominator_n255": denominator_n255,
                "numerator": numerator,
                "denominator": denominator,
                "quality_pass_share": numerator / denominator,
            }
        atomic_json(
            args.output,
            {
                "authority": "Iowa|2017_20170710",
                "summaries": summaries,
                "scene_ledger": ledger,
                "source_paths": {
                    s: {b: str(p) for b, p in bands.items()} for s, bands in paths.items()
                },
                "input_sha256": {
                    str(p): _sha256(p)
                    for p in (
                        args.old_cdl,
                        args.new_cdl,
                        args.old_boundary,
                        args.new_boundary,
                        authority_path,
                        links_path,
                    )
                },
            "semantics": (
                "QA flags overlap; weekly numerator is canonical scene union, not scene sum; "
                "integer weights /255; round final numerator and denominator independently"
            ),
            },
        )
        print(json.dumps(summaries, indent=2), flush=True)
    finally:
        cache.release_lease(lease)


if __name__ == "__main__":
    main()
