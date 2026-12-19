"""Shared cache hits must remain admissible under the weekly source lease."""

import hashlib

from scripts import run_phase4b_corrected_week as corrected

from aicrops.phase4b_local import BoundedCache, DiskBudget, SourceAsset


def test_shared_hit_is_imported_into_leased_cache_without_redownload(tmp_path, monkeypatch):
    budget = DiskBudget(1024**2, 2 * 1024**2, 1)
    shared = BoundedCache(tmp_path / "shared", budget)
    weekly = BoundedCache(tmp_path / "weekly", budget)
    source = b"checksum-frozen test source fixture"
    scene = "HLS.L30.T15TVG.2020120T165900"
    url = f"https://data.lpdaac.earthdatacloud.nasa.gov/{scene}.B02.tif"
    asset = SourceAsset(
        scene,
        "G-TEST",
        "HLSL30",
        "B02",
        url,
        "2020-04-29T16:59:00+00:00",
        size_bytes=len(source),
        checksum=hashlib.sha256(source).hexdigest(),
    )
    original = shared.publish_bytes(asset, [source])
    links = {
        scene: {
            "metadata": {
                "producer_granule_id": scene,
                "cmr_concept_id": "G-TEST",
                "sensor_stream": "HLSL30",
                "sensing_time": asset.sensing_time,
                "catalogue_updated_time": "2021-01-01T00:00:00+00:00",
            },
            "links": {"B02": url},
        }
    }
    weekly.acquire_lease("test-window", {asset.identity}, allow_missing=True)
    monkeypatch.setattr(
        corrected,
        "download_asset",
        lambda *_: (_ for _ in ()).throw(AssertionError("unexpected network download")),
    )
    try:
        localized = corrected._localize([scene], links, weekly, shared, 1, tmp_path / "status.json")
        imported = localized[scene]["B02"]
        assert imported.resolve().is_relative_to(weekly.sources.resolve())
        assert imported.read_bytes() == original.read_bytes() == source
        assert weekly.get(asset.identity) == imported
        shared.evict_identities([asset.identity])
        assert not original.exists()
        assert imported.read_bytes() == source
        assert weekly.evict_identities([asset.identity]) == []
    finally:
        weekly.release_lease("test-window")


def test_missing_shared_source_downloads_to_owned_cache(tmp_path, monkeypatch):
    budget = DiskBudget(1024**2, 2 * 1024**2, 1)
    weekly = BoundedCache(tmp_path / "weekly", budget)
    shared = BoundedCache(tmp_path / "shared", budget)
    scene = "HLS.L30.T15TVG.2020120T165900"
    url = f"https://data.lpdaac.earthdatacloud.nasa.gov/{scene}.B02.tif"
    links = {
        scene: {
            "metadata": {
                "producer_granule_id": scene,
                "cmr_concept_id": "G-TEST",
                "sensor_stream": "HLSL30",
                "sensing_time": "2020-04-29T16:59:00+00:00",
                "catalogue_updated_time": "2021-01-01T00:00:00+00:00",
            },
            "links": {"B02": url},
        }
    }
    monkeypatch.setattr(
        corrected,
        "download_asset",
        lambda asset, cache: cache.publish_bytes(asset, [b"test source"]),
    )
    result = corrected._localize([scene], links, weekly, shared, 1, tmp_path / "status.json")
    assert result[scene]["B02"].resolve().is_relative_to(weekly.sources.resolve())
