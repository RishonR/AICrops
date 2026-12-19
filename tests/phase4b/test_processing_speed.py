"""Scientific equivalence and bounded source-layout regression checks."""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aicrops.phase4b_local import (
    BoundedCache,
    DiskBudget,
    LocalBackendError,
    SourceAsset,
    nanmedian_stack,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("count", [1, 2, 3, 7, 24, 599, 600])
def test_composite_matches_original_numpy_exactly(dtype, count):
    rng = np.random.default_rng(2718 + count)
    stacked = rng.normal(size=(count, 7, 9)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        stacked[rng.random(stacked.shape) < 0.7] = np.nan
        stacked[:, 0, :] = np.nan
        stacked[:, 1, 0] = np.inf
        stacked[:, 1, 1] = -np.inf
        stacked[:, 1, 2] = np.float32(-0.0)
        stacked[:, 1, 3] = np.finfo(dtype).max
        stacked[0, 1, 4] = -np.inf
        stacked[-1, 1, 4] = np.inf
    before = stacked.copy()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.nanmedian(stacked, axis=0).astype(np.float32)
    actual = nanmedian_stack(list(stacked))
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    np.testing.assert_array_equal(stacked, before)


def test_composite_does_not_warn_once_per_missing_pixel(monkeypatch):
    count = 0
    original = warnings.warn

    def track(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(warnings, "warn", track)
    result = nanmedian_stack([np.full((256, 256), np.nan, dtype=np.float32)] * 3)
    assert np.isnan(result).all()
    assert count == 0


@pytest.mark.parametrize("shape", [(0, 3), (), (1,), (2, 3, 4)])
def test_composite_retains_shape_and_float32(shape):
    value = np.ones(shape, dtype=np.float32)
    np.testing.assert_array_equal(nanmedian_stack([value, value]), value, strict=True)


def test_source_directories_do_not_grow_per_evicted_granule(tmp_path: Path):
    cache = BoundedCache(tmp_path / "cache", DiskBudget(10000, 20000, 1))
    for index in range(16):
        asset = SourceAsset(
            producer_granule_id=f"granule-{index}",
            cmr_concept_id="G1",
            sensor_stream="HLSL30",
            band="B2",
            url="https://example.test/shared.B2.tif",
            sensing_time="2020-05-01T00:00:00Z",
            size_bytes=3,
        )
        path = cache.publish_bytes(asset, [b"abc"])
        assert path.suffix == ".tif"
        assert cache.get(asset.identity) == path
        other = replace(asset, band="B3")
        other_path = cache.publish_bytes(other, [b"xyz"])
        assert other_path != path
        assert path.read_bytes() == b"abc"
        assert cache.evict_identities([asset.identity, other.identity])
    assert [path.name for path in cache.sources.iterdir()] == ["objects"]
    assert cache.working_bytes() == 0


def test_legacy_source_paths_remain_reusable(tmp_path: Path):
    cache = BoundedCache(tmp_path / "cache", DiskBudget(10000, 20000, 1))
    asset = SourceAsset(
        producer_granule_id="legacy",
        cmr_concept_id="G1",
        sensor_stream="HLSL30",
        band="B2",
        url="https://example.test/legacy.B2.tif",
        sensing_time="2020-05-01T00:00:00Z",
        size_bytes=3,
    )
    legacy = cache.sources / asset.producer_granule_id / "legacy.B2.tif"
    legacy.parent.mkdir()
    legacy.write_bytes(b"abc")
    cache.adopt_existing(asset, legacy)
    assert cache.get(asset.identity) == legacy
    assert cache.publish_bytes(asset, [b"abc"]) == legacy
    with pytest.raises(LocalBackendError, match="Conflicting published cache object"):
        cache.publish_bytes(asset, [b"xyz"])
    assert cache.get(asset.identity) == legacy
    assert legacy.read_bytes() == b"abc"
    assert cache.evict_identities([asset.identity]) == [asset.identity]
