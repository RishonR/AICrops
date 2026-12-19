"""Build a sparse Earth Engine boundary-weight reference on a frozen native grid.

Earth Engine's weighted region reducers quantize polygon coverage to unsigned
8-bit weights.  Those weights are not recoverable from exact polygon area alone.
This bounded reference builder queries only partial boundary pixels and persists
numerators over 255.  It creates no batch tasks or assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import ee
import numpy as np
import rasterio  # type: ignore[import-untyped]
import shapely  # type: ignore[import-untyped]
from affine import Affine  # type: ignore[import-untyped]
from pyproj import Transformer
from rasterio.features import geometry_mask  # type: ignore[import-untyped]
from scipy.ndimage import binary_erosion  # type: ignore[import-untyped]
from shapely.geometry import shape  # type: ignore[import-untyped]
from shapely.ops import transform as transform_geometry  # type: ignore[import-untyped]
from shapely.ops import unary_union

from aicrops.phase4b_local import atomic_json
from aicrops.phase4b_native import categorical_support_at_pixel_centres

AUTHORITY_SHA256 = "2419da550b66cef6c82b858479a6c5a77030da9896249c46c0fcb2528168da8b"
DEFAULT_SCENE = "T14TPN_20200414T170851"
DEFAULT_EE_ASSET = f"NASA/HLS/HLSS30/v002/{DEFAULT_SCENE}"
DEFAULT_TRANSFORM = Affine(30.0, 0.0, 693210.0, 0.0, -30.0, 4800000.0)
DEFAULT_SHAPE = (3660, 553)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _polygonal_geometry(path: Path, target_crs: str) -> Any:
    source = shape(json.loads(path.read_text(encoding="utf-8")))
    components = list(source.geoms) if hasattr(source, "geoms") else [source]
    polygons = [
        geometry
        for geometry in components
        if geometry.geom_type in {"Polygon", "MultiPolygon"}
    ]
    if not polygons:
        raise ValueError(f"State geometry contains no polygonal component: {path}")
    polygon = unary_union(polygons)
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    return transform_geometry(transformer.transform, polygon)


def _partial_pixels(
    geometry: Any,
    *,
    transform: Affine,
    shape_: tuple[int, int],
) -> list[dict[str, float | int]]:
    touched = geometry_mask(
        [geometry],
        out_shape=shape_,
        transform=transform,
        invert=True,
        all_touched=True,
    )
    boundary = np.logical_and(
        touched,
        np.logical_not(
            binary_erosion(
                touched,
                structure=np.ones((3, 3), dtype=bool),
                border_value=0,
            )
        ),
    )
    rows, columns = np.nonzero(boundary)
    left = transform.c + columns * transform.a
    top = transform.f + rows * transform.e
    right = left + transform.a
    bottom = top + transform.e
    cells = shapely.box(left, bottom, right, top)
    fractions = shapely.area(shapely.intersection(cells, geometry)) / abs(
        transform.a * transform.e
    )
    partial = np.logical_and(fractions > 0.0, fractions < 1.0)
    return [
        {
            "row": int(row),
            "column": int(column),
            "left": float(x0),
            "bottom": float(y0),
            "right": float(x1),
            "top": float(y1),
            "local_exact_fraction": float(fraction),
        }
        for row, column, x0, y0, x1, y1, fraction in zip(
            rows[partial],
            columns[partial],
            left[partial],
            bottom[partial],
            right[partial],
            top[partial],
            fractions[partial],
            strict=True,
        )
    ]


def _batches(values: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


def _query_weights(
    pixels: Sequence[dict[str, float | int]],
    *,
    ee_asset: str,
    state_name: str,
    target_crs: str,
    batch_size: int,
    region_mode: str,
    workers: int,
) -> list[dict[str, float | int]]:
    ee.Initialize()
    image = ee.Image(ee_asset)
    state = (
        ee.FeatureCollection("TIGER/2018/States")
        .filter(ee.Filter.eq("NAME", state_name))
        .geometry()
    )
    if region_mode == "scene":
        region = state.intersection(image.geometry(), 1)
        reducer_projection = image.select("Fmask").projection()
    elif region_mode == "state":
        region = state
        reducer_projection = ee.Projection(target_crs).atScale(30)
    else:
        raise ValueError(f"Unsupported region mode: {region_mode}")
    def query_batch(
        batch: Sequence[dict[str, float | int]],
    ) -> list[dict[str, float | int]]:
        features = []
        for pixel in batch:
            rectangle = ee.Geometry.Rectangle(
                [
                    pixel["left"],
                    pixel["bottom"],
                    pixel["right"],
                    pixel["top"],
                ],
                proj=target_crs,
                geodesic=False,
            )
            features.append(
                ee.Feature(
                    region.intersection(rectangle, 1),
                    {
                        "row": pixel["row"],
                        "column": pixel["column"],
                    },
                )
            )
        for attempt in range(1, 4):
            try:
                result = (
                    ee.Image.constant(1)
                    .rename("coverage")
                    .reduceRegions(
                        collection=ee.FeatureCollection(features),
                        reducer=ee.Reducer.sum(),
                        crs=reducer_projection,
                        scale=30,
                        tileScale=1,
                    )
                    .getInfo()
                )
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(float(15 * (2**attempt)))
        else:  # pragma: no cover
            raise RuntimeError("Earth Engine boundary query exhausted retries")
        by_key = {
            (int(item["row"]), int(item["column"])): item for item in batch
        }
        batch_rows: list[dict[str, float | int]] = []
        for feature in result.get("features", []):
            properties = feature.get("properties", {})
            key = (int(properties["row"]), int(properties["column"]))
            source = by_key[key]
            weight = float(properties.get("sum", properties.get("coverage", 0.0)))
            numerator = int(round(weight * 255.0))
            if not np.isclose(weight, numerator / 255.0, atol=1e-12, rtol=0.0):
                raise RuntimeError(
                    f"Earth Engine returned a non-8-bit weight at row={key[0]}, "
                    f"column={key[1]}: {weight}"
                )
            batch_rows.append(
                {
                    "row": key[0],
                    "column": key[1],
                    "weight_numerator_255": numerator,
                    "local_exact_fraction": source["local_exact_fraction"],
                }
            )
        if len(batch_rows) != len(batch):
            raise RuntimeError(
                "Boundary-weight batch response cardinality mismatch: "
                f"{len(batch_rows)} != {len(batch)}"
            )
        return batch_rows

    batches = list(_batches(pixels, batch_size))
    rows: list[dict[str, float | int]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_number, batch_rows in enumerate(
            executor.map(query_batch, batches), start=1
        ):
            rows.extend(batch_rows)
            print(
                f"boundary_weight_batch={batch_number} "
                f"completed={len(rows)}/{len(pixels)}"
            )
    if len(rows) != len(pixels):
        raise RuntimeError(
            f"Boundary-weight response cardinality mismatch: {len(rows)} != {len(pixels)}"
        )
    return sorted(rows, key=lambda item: (item["row"], item["column"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("data/raw/phase4b_fast/ee_iowa_feature_raw.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/phase4b_fast/iowa_t14tpn_boundary_weights.json"),
    )
    parser.add_argument("--state", default="Iowa")
    parser.add_argument("--support-raster", type=Path)
    parser.add_argument("--support-class", type=int, default=1)
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--ee-asset", default=DEFAULT_EE_ASSET)
    parser.add_argument("--target-crs", default="EPSG:32614")
    parser.add_argument("--region-mode", choices=("scene", "state"), default="scene")
    parser.add_argument(
        "--transform",
        nargs=6,
        type=float,
        default=list(DEFAULT_TRANSFORM)[:6],
        metavar=("A", "B", "C", "D", "E", "F"),
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        default=list(DEFAULT_SHAPE),
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.batch_size > 1000:
        raise ValueError("batch-size must be between 1 and 1000")
    if args.workers < 1 or args.workers > 16:
        raise ValueError("workers must be between 1 and 16")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must lie in 0..shard-count-1")
    geometry = _polygonal_geometry(args.geometry, args.target_crs)
    transform = Affine(*args.transform)
    shape_ = (int(args.shape[0]), int(args.shape[1]))
    all_partial_pixels = _partial_pixels(
        geometry,
        transform=transform,
        shape_=shape_,
    )
    if args.support_raster is None:
        pixels = all_partial_pixels
        reference_scope = "all_region_boundary_pixels"
    else:
        with rasterio.open(args.support_raster) as support_source:
            support = categorical_support_at_pixel_centres(
                support_source,
                destination_crs=args.target_crs,
                destination_transform=transform,
                destination_shape=shape_,
                category=args.support_class,
            )
        pixels = [
            pixel
            for pixel in all_partial_pixels
            if support[int(pixel["row"]), int(pixel["column"])]
        ]
        reference_scope = "crop_support_region_boundary_pixels"
    shard_pixels = pixels[args.shard_index :: args.shard_count]
    weights = _query_weights(
        shard_pixels,
        ee_asset=args.ee_asset,
        state_name=args.state,
        target_crs=args.target_crs,
        batch_size=args.batch_size,
        region_mode=args.region_mode,
        workers=args.workers,
    )
    quantization_disagreements = sum(
        int(np.floor(float(row["local_exact_fraction"]) * 255.0))
        != int(row["weight_numerator_255"])
        for row in weights
    )
    quantization_256_disagreements = sum(
        min(255, int(np.floor(float(row["local_exact_fraction"]) * 256.0)))
        != int(row["weight_numerator_255"])
        for row in weights
    )
    payload = {
        "schema_version": 1,
        "authority": "Earth Engine _v8 native-grid weighted reduceRegion",
        "authority_v8_sha256": AUTHORITY_SHA256,
        "state": args.state,
        "reference_scene": args.scene,
        "ee_asset": args.ee_asset,
        "target_crs": args.target_crs,
        "transform": list(transform)[:6],
        "shape": list(shape_),
        "denominator": 255,
        "geometry_sha256": _sha256(args.geometry),
        "partial_pixel_count": len(weights),
        "full_partial_pixel_count": len(all_partial_pixels),
        "reference_scope": reference_scope,
        "support_class": args.support_class if args.support_raster else None,
        "support_raster_sha256": (
            _sha256(args.support_raster) if args.support_raster else None
        ),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "exact_area_floor_disagreement_count": quantization_disagreements,
        "exact_area_floor_256_disagreement_count": quantization_256_disagreements,
        "weights": weights,
    }
    atomic_json(args.output, payload)
    print(f"boundary_weight_reference={args.output}")
    print(f"partial_pixel_count={len(weights)}")
    print(f"exact_area_floor_disagreement_count={quantization_disagreements}")
    print(
        "exact_area_floor_256_disagreement_count="
        f"{quantization_256_disagreements}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
