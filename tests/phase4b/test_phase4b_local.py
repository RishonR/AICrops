"""Tests for the bounded Phase 4B local backend."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin

import aicrops.phase4b_local as local_backend
from aicrops.phase4b_local import (
    BoundedCache,
    DiskBudget,
    DiskBudgetError,
    FrozenGrid,
    LocalBackendError,
    SourceAsset,
    atomic_json,
    compose_analysis_window,
    compute_index_arrays,
    daily_then_weekly_median,
    fmask_flags,
    required_hls_assets,
    scale_reflectance_array,
    select_cmr_band_links,
    spatial_statistics,
    target_grid,
    validate_benchmark_result,
)


class _SlowLoadCache(BoundedCache):
    """Widen the inter-process index read/modify/write race."""

    def _load_index(self) -> dict[str, dict[str, object]]:
        payload = super()._load_index()
        time.sleep(0.25)
        return payload


def _concurrent_cache_publish(root: str, index: int, start: object) -> None:
    cache = _SlowLoadCache(Path(root), DiskBudget(10_000_000, 20_000_000, 1))
    asset = SourceAsset(
        producer_granule_id=f"HLS.S30.concurrent.{index}",
        cmr_concept_id=f"concept-{index}",
        sensor_stream="HLSS30",
        band="B02",
        url=f"https://example.invalid/concurrent-{index}.tif",
        sensing_time="2020-04-13T00:00:00Z",
    )
    start.wait()  # type: ignore[attr-defined]
    cache.publish_bytes(asset, [f"payload-{index}".encode()])


def _write_tiny_geotiff(path: Path) -> bytes:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="uint16",
        crs="EPSG:5070",
        transform=from_origin(0.0, 60.0, 30.0, 30.0),
    ) as dataset:
        dataset.write(np.array([[1, 2], [3, 4]], dtype=np.uint16), 1)
    return path.read_bytes()


def _raster_asset(identity: str, payload: bytes) -> SourceAsset:
    return SourceAsset(
        producer_granule_id=identity,
        cmr_concept_id="G1-LPCLOUD",
        sensor_stream="HLSS30",
        band="B11",
        url=(
            "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/"
            f"{identity}/{identity}.B11.tif"
        ),
        sensing_time="2020-05-01T00:00:00Z",
        size_bytes=len(payload),
    )


def _hold_rasterio_source_reader(
    root: str,
    identity: str,
    source_path: str,
    ready: object,
    release: object,
    result: object,
) -> None:
    cache = BoundedCache(Path(root), DiskBudget(10_000_000, 20_000_000, 1))
    try:
        with cache.source_reader(
            identity,
            Path(source_path),
            owner={"state": "Iowa", "forecast_window": "2017_20170710", "band": "B11"},
        ) as protected:
            with rasterio.open(protected) as dataset:
                assert dataset.read(1).tolist() == [[1, 2], [3, 4]]
                ready.set()  # type: ignore[attr-defined]
                assert release.wait(30)  # type: ignore[attr-defined]
        result.put({"status": "PASS"})  # type: ignore[attr-defined]
    except BaseException as error:
        result.put(  # type: ignore[attr-defined]
            {"status": "FAIL", "type": type(error).__name__, "message": str(error)}
        )


def _evict_source_in_process(root: str, target_bytes: int, started: object, result: object) -> None:
    cache = BoundedCache(Path(root), DiskBudget(10_000_000, 20_000_000, 1))
    started.set()  # type: ignore[attr-defined]
    try:
        result.put({"status": "PASS", "evicted": cache.evict_to_limit(target_bytes)})  # type: ignore[attr-defined]
    except BaseException as error:
        result.put(  # type: ignore[attr-defined]
            {"status": "FAIL", "type": type(error).__name__, "message": str(error)}
        )


def _republish_source_in_process(
    root: str,
    asset: SourceAsset,
    payload: bytes,
    started: object,
    result: object,
) -> None:
    cache = BoundedCache(Path(root), DiskBudget(10_000_000, 20_000_000, 1))
    started.set()  # type: ignore[attr-defined]
    try:
        result.put(  # type: ignore[attr-defined]
            {"status": "PASS", "path": str(cache.publish_bytes(asset, [payload]))}
        )
    except BaseException as error:
        result.put(  # type: ignore[attr-defined]
            {"status": "FAIL", "type": type(error).__name__, "message": str(error)}
        )


def _crash_after_lease(root: str, identity: str) -> None:
    cache = BoundedCache(Path(root), DiskBudget(10_000_000, 20_000_000, 1))
    cache.acquire_lease("crashed-worker", [identity])
    os._exit(17)


def test_required_assets_match_frozen_stream_band_mappings() -> None:
    assert required_hls_assets("HLSS30") == (
        "B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"
    )
    assert required_hls_assets("HLSL30") == (
        "B02", "B03", "B04", "B05", "B06", "B07", "Fmask"
    )


def test_cmr_link_selection_is_first_party_exact_and_complete() -> None:
    producer = "HLS.L30.T15TWJ.2020105T164615.v2.0"
    links = [
        {
            "href": f"https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/x/{producer}.{band}.tif",
            "type": "image/tiff",
        }
        for band in required_hls_assets("HLSL30")
    ]
    links.extend(
        [
            {"href": f"s3://lp-prod-protected/x/{producer}.B02.tif"},
            {"href": "https://example.invalid/fake.B02.tif", "type": "image/tiff"},
            {
                "href": f"https://data.lpdaac.earthdatacloud.nasa.gov/x/{producer}.B02.tif",
                "inherited": True,
                "type": "image/tiff",
            },
        ]
    )
    selected = select_cmr_band_links(
        {"producer_granule_id": producer, "links": links}, "HLSL30"
    )
    assert tuple(selected) == required_hls_assets("HLSL30")


def test_cmr_link_selection_fails_closed_on_missing_band() -> None:
    with pytest.raises(LocalBackendError, match="lacks required assets"):
        select_cmr_band_links(
            {
                "producer_granule_id": "HLS.S30.test",
                "links": [
                    {
                        "href": "https://data.lpdaac.earthdatacloud.nasa.gov/x/HLS.S30.test.B2.tif",
                        "type": "image/tiff",
                    }
                ],
            },
            "HLSS30",
        )


def test_scaling_nodata_fmask_and_indices_preserve_frozen_semantics() -> None:
    raw = np.array([[1000, -9999], [6000, 3000]], dtype=np.int16)
    scaled = scale_reflectance_array(raw)
    assert scaled[0, 0] == pytest.approx(0.1)
    assert np.isnan(scaled[0, 1])

    flags = fmask_flags(np.array([0, 2, 4, 8, 16, 32, 128, 192, 255], dtype=np.uint8))
    assert flags["quality"].tolist() == [
        True, False, False, False, False, False, True, False, False
    ]
    assert flags["aerosol"].tolist() == [0, 0, 0, 0, 0, 0, 2, 3, 3]

    arrays = {
        "blue": np.array([0.1, 0.0], dtype=np.float32),
        "red": np.array([0.2, 0.0], dtype=np.float32),
        "nir": np.array([0.6, 0.0], dtype=np.float32),
        "swir1": np.array([0.4, 0.0], dtype=np.float32),
        "swir2": np.array([0.3, 0.0], dtype=np.float32),
    }
    indices = compute_index_arrays(arrays)
    assert indices["ndvi"][0] == pytest.approx(0.5)
    assert indices["evi"][0] == pytest.approx(2.5 * 0.4 / (0.6 + 1.2 - 0.75 + 1))
    assert indices["ndmi"][0] == pytest.approx(0.2)
    assert indices["nbr2"][0] == pytest.approx(1 / 7)
    assert np.isnan(indices["ndvi"][1])


def test_daily_then_weekly_median_prevents_same_day_overweighting() -> None:
    observations = [
        ("2020-06-01T16:00:00Z", np.array([[0.0]], dtype=np.float32)),
        ("2020-06-01T17:00:00Z", np.array([[2.0]], dtype=np.float32)),
        ("2020-06-02T17:00:00Z", np.array([[5.0]], dtype=np.float32)),
    ]
    assert daily_then_weekly_median(observations)[0, 0] == pytest.approx(3.0)


def test_spatial_percentiles_stddev_count_and_iqr() -> None:
    result = spatial_statistics(np.array([1.0, 2.0, 3.0, np.nan]))
    assert result["count"] == 3
    assert result["mean"] == pytest.approx(2.0)
    assert result["median"] == pytest.approx(2.0)
    assert result["p25"] == pytest.approx(1.5)
    assert result["p75"] == pytest.approx(2.5)
    assert result["iqr"] == pytest.approx(1.0)
    assert result["stdDev"] == pytest.approx(np.std([1.0, 2.0, 3.0]))


def _asset(identity: str = "granule") -> SourceAsset:
    return SourceAsset(
        producer_granule_id=identity,
        cmr_concept_id="G1-LPCLOUD",
        sensor_stream="HLSL30",
        band="B2",
        url=f"https://data.lpdaac.earthdatacloud.nasa.gov/x/{identity}.B2.tif",
        sensing_time="2020-05-01T00:00:00Z",
        size_bytes=3,
    )


def test_cache_publish_reuse_integrity_and_partial_handling(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    asset = _asset()
    path = cache.publish_bytes(asset, [b"a", b"bc"])
    assert path.read_bytes() == b"abc"
    assert cache.get(asset.identity) == path

    partial = cache.partials / "orphan.part"
    partial.write_bytes(b"not-valid")
    assert cache.get("unknown") is None
    path.write_bytes(b"tampered")
    with pytest.raises(LocalBackendError, match="integrity"):
        cache.get(asset.identity)


def test_cache_reports_process_local_hit_miss_telemetry(tmp_path: Path) -> None:
    cache = BoundedCache(
        tmp_path / "cache", DiskBudget(10_000_000, 20_000_000, 1)
    )
    asset = _asset()
    assert cache.get(asset.identity) is None
    cache.publish_bytes(asset, [b"abc"])
    assert cache.get(asset.identity) is not None
    assert cache.telemetry_snapshot() == {
        "get_requests": 2,
        "validated_hits": 1,
        "misses": 1,
        "integrity_failures": 0,
    }


def test_cache_working_bytes_retries_concurrent_temporary_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(
        tmp_path / "cache", DiskBudget(10_000_000, 20_000_000, 1)
    )
    transient = cache.temporary / "state" / "week" / "values.bin"
    transient.parent.mkdir(parents=True)
    transient.write_bytes(b"abc")
    original_scandir = local_backend.os.scandir
    raised = False

    def disappearing_scandir(path: object):  # type: ignore[no-untyped-def]
        nonlocal raised
        if Path(path) == cache.temporary and not raised:
            raised = True
            raise FileNotFoundError("concurrent corrected-week cleanup")
        return original_scandir(path)

    monkeypatch.setattr(local_backend.os, "scandir", disappearing_scandir)
    assert cache.working_bytes() == 3
    assert raised


def test_cache_working_bytes_avoids_duplicate_pathlib_stat_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(
        tmp_path / "cache", DiskBudget(10_000_000, 20_000_000, 1)
    )
    source = cache.sources / "scene" / "band.tif"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    partial = cache.partials / "download.part"
    partial.write_bytes(b"partial")

    def forbidden_rglob(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("working_bytes must use one scandir/stat pass")

    monkeypatch.setattr(Path, "rglob", forbidden_rglob)
    assert cache.working_bytes() == len(b"sourcepartial")


def test_cache_import_reuses_validated_source_without_copying_bytes(tmp_path: Path) -> None:
    probe = tmp_path / "hardlink-probe"
    probe.write_bytes(b"probe")
    try:
        (tmp_path / "hardlink-probe-link").hardlink_to(probe)
    except OSError as error:
        if getattr(error, "winerror", None) == 5 or error.errno in (1, 13, 18, 38, 95):
            pytest.skip("Temporary filesystem does not permit hard links")
        raise
    budget = DiskBudget(1000, 2000, 1)
    source = BoundedCache(tmp_path / "source", budget)
    destination = BoundedCache(tmp_path / "destination", budget)
    asset = _asset()
    source_path = source.publish_bytes(asset, [b"abc"])
    imported = destination.import_validated(source, asset.identity)
    assert imported is not None
    assert imported.read_bytes() == b"abc"
    assert destination.get(asset.identity) == imported
    assert source_path.stat().st_ino == imported.stat().st_ino


def test_cache_adopts_checksum_validated_unindexed_source(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    asset = _asset("recovered")
    source = cache.sources / "recovered" / "recovered.B2.tif"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"abc")

    assert cache.adopt_existing(asset, source) == source
    assert cache.get(asset.identity) == source
    record = json.loads(cache.index_path.read_text(encoding="utf-8"))[asset.identity]
    assert record["validation_status"] == "validated_recovered_existing_bytes"


def test_cache_index_read_modify_write_is_safe_across_processes(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    processes = [
        context.Process(
            target=_concurrent_cache_publish,
            args=(str(tmp_path / "cache"), index, start),
        )
        for index in range(6)
    ]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0

    cache = BoundedCache(tmp_path / "cache", DiskBudget(10_000_000, 20_000_000, 1))
    index = json.loads(cache.index_path.read_text(encoding="utf-8"))
    assert len(index) == len(processes)
    assert all(cache.get(f"HLS.S30.concurrent.{number}|B02") for number in range(6))


def test_cache_index_lock_reclaims_windows_systemerror_stale_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "source_index.lock"
    lock.write_text(json.dumps({"pid": 999_999_999}), encoding="utf-8")

    monkeypatch.setattr(local_backend, "_pid_is_alive", lambda _pid: False)
    with local_backend._exclusive_process_lock(lock):
        payload = json.loads(lock.read_text(encoding="utf-8"))
        assert payload["pid"] == local_backend.os.getpid()
    assert not lock.exists()


def test_cache_index_lock_reclaims_expired_pid_reuse(tmp_path: Path) -> None:
    lock = tmp_path / "source_index.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "token": "reused-pid"}), encoding="utf-8"
    )
    expired = time.time() - 301
    os.utime(lock, (expired, expired))
    with local_backend._exclusive_process_lock(lock, timeout_seconds=0.2):
        payload = json.loads(lock.read_text(encoding="utf-8"))
        assert payload["token"] != "reused-pid"
    assert not lock.exists()


def test_cache_index_lock_retries_windows_permission_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "source_index.lock"
    original_open = local_backend.os.open
    calls = 0

    def flaky_open(path: object, *args: object, **kwargs: object) -> int:
        nonlocal calls
        if Path(path) == lock and calls == 0:
            calls += 1
            raise PermissionError("Windows transient sharing violation")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(local_backend.os, "open", flaky_open)
    with local_backend._exclusive_process_lock(lock, timeout_seconds=1):
        assert lock.is_file()
    assert calls == 1
    assert not lock.exists()


def test_cache_index_lock_release_retries_while_windows_reader_is_open(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "source_index.lock"
    with local_backend._exclusive_process_lock(lock):
        reader = lock.open("rb")
        close_reader = threading.Timer(0.2, reader.close)
        close_reader.start()
    close_reader.join(timeout=2)
    assert not lock.exists()


def test_cache_rejects_size_mismatch_and_removes_partial(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    with pytest.raises(LocalBackendError, match="Size mismatch"):
        cache.publish_bytes(_asset(), [b"ab"])
    assert list(cache.partials.glob("*.part")) == []


def test_download_asset_keeps_transient_network_retry_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    requested_chunk_sizes: list[int] = []

    class Response:
        headers = {"Content-Length": "3"}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, size: int) -> list[bytes]:
            requested_chunk_sizes.append(size)
            return [b"abc"]

        def close(self) -> None:
            return None

    class Session:
        calls = 0

        def get(self, *_args: object, **_kwargs: object) -> Response:
            self.calls += 1
            if self.calls < 3:
                raise requests.ConnectionError("temporary DNS failure")
            return Response()

        def close(self) -> None:
            return None

    session = Session()
    monkeypatch.setattr(local_backend, "authenticated_session", lambda: session)
    monkeypatch.setattr(local_backend, "wait_with_backoff", lambda _attempt: None)
    path = local_backend.download_asset(_asset(), cache, attempts=3)
    assert path.read_bytes() == b"abc"
    assert session.calls == 3
    assert requested_chunk_sizes == [16 * 1024 * 1024]


def test_download_asset_bounds_transient_network_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    session_count = 0

    class Session:
        def get(self, *_args: object, **_kwargs: object) -> None:
            raise requests.ConnectionError("temporary DNS failure")

        def close(self) -> None:
            return None

    def session_factory() -> Session:
        nonlocal session_count
        session_count += 1
        return Session()

    monkeypatch.setattr(local_backend, "authenticated_session", session_factory)
    monkeypatch.setattr(local_backend, "wait_with_backoff", lambda _attempt: None)
    with pytest.raises(LocalBackendError, match="Protected-object retrieval failed"):
        local_backend.download_asset(_asset(), cache, attempts=3)
    assert session_count == 3


def test_bearer_token_auth_takes_precedence_over_netrc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EARTHDATA_TOKEN", "test-token")
    monkeypatch.setattr(
        requests.sessions, "get_netrc_auth", lambda _url: ("legacy", "secret")
    )

    session = local_backend.authenticated_session()
    try:
        prepared = session.prepare_request(requests.Request("GET", _asset().url))
    finally:
        session.close()

    assert prepared.headers["Authorization"] == "Bearer test-token"


def test_download_asset_retries_401_with_fresh_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    sessions: list[object] = []

    class Response:
        headers = {"Content-Length": "3"}

        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code == 401:
                response = requests.Response()
                response.status_code = 401
                raise requests.HTTPError("unauthorized", response=response)

        def iter_content(self, _size: int) -> list[bytes]:
            return [b"abc"]

        def close(self) -> None:
            return None

    class Session:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            sessions.append(self)

        def get(self, *_args: object, **_kwargs: object) -> Response:
            return Response(self.status_code)

        def close(self) -> None:
            return None

    statuses = iter((401, 401, 200))
    monkeypatch.setattr(
        local_backend, "authenticated_session", lambda: Session(next(statuses))
    )
    monkeypatch.setattr(local_backend, "wait_with_backoff", lambda _attempt: None)
    path = local_backend.download_asset(_asset(), cache)
    assert path.read_bytes() == b"abc"
    assert len(sessions) == 3


def test_download_asset_fails_closed_after_three_fresh_401_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    session_count = 0

    class Response:
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            response = requests.Response()
            response.status_code = 401
            raise requests.HTTPError("unauthorized", response=response)

        def close(self) -> None:
            return None

    class Session:
        def get(self, *_args: object, **_kwargs: object) -> Response:
            return Response()

        def close(self) -> None:
            return None

    def session_factory() -> Session:
        nonlocal session_count
        session_count += 1
        return Session()

    monkeypatch.setattr(local_backend, "authenticated_session", session_factory)
    monkeypatch.setattr(local_backend, "wait_with_backoff", lambda _attempt: None)
    with pytest.raises(
        local_backend.ProtectedSourceAuthorizationError,
        match="after 3 fresh-session attempts",
    ):
        local_backend.download_asset(_asset(), cache)
    assert session_count == 3


def test_download_asset_single_flights_same_identity_across_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))

    class Response:
        headers = {"Content-Length": "3"}

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, _size: int) -> list[bytes]:
            time.sleep(0.2)
            return [b"abc"]

        def close(self) -> None:
            return None

    class Session:
        def __init__(self) -> None:
            self.calls = 0
            self.lock = threading.Lock()

        def get(self, *_args: object, **_kwargs: object) -> Response:
            with self.lock:
                self.calls += 1
            return Response()

        def close(self) -> None:
            return None

    session = Session()
    monkeypatch.setattr(local_backend, "authenticated_session", lambda: session)
    with ThreadPoolExecutor(max_workers=2) as executor:
        paths = list(
            executor.map(
                lambda _: local_backend.download_asset(_asset(), cache), range(2)
            )
        )
    assert paths[0] == paths[1]
    assert paths[0].read_bytes() == b"abc"
    assert session.calls == 1


def test_cache_eviction_is_deterministic_and_preserves_outputs(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    first = _asset("first")
    second = _asset("second")
    cache.publish_bytes(first, [b"abc"])
    cache.publish_bytes(second, [b"def"])
    output = cache.outputs / "final.json"
    output.write_text("science", encoding="utf-8")
    index = json.loads(cache.index_path.read_text(encoding="utf-8"))
    index[first.identity]["completed_at"] = "2020-01-01T00:00:00Z"
    index[second.identity]["completed_at"] = "2021-01-01T00:00:00Z"
    atomic_json(cache.index_path, index)

    assert cache.evict_to_limit(3) == [first.identity]
    assert output.read_text(encoding="utf-8") == "science"
    assert cache.get(second.identity) is not None


def test_cache_eviction_prefers_recent_access_and_writes_reclamation_manifest(
    tmp_path: Path,
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    first = _asset("first")
    second = _asset("second")
    first_path = cache.publish_bytes(first, [b"abc"])
    second_path = cache.publish_bytes(second, [b"def"])
    cache.touch_identities(
        [first.identity], accessed_at="2099-08-23T18:00:00+00:00"
    )

    manifest_dir = tmp_path / "reclamation"
    assert cache.evict_to_limit(3, manifest_dir=manifest_dir) == [second.identity]
    assert first_path.is_file()
    assert not second_path.exists()
    manifests = list(manifest_dir.glob("*.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    assert manifest["total_bytes"] == 3
    assert manifest["records"][0]["identity"] == second.identity
    assert manifest["records"][0]["sha256"]


def test_cache_eviction_preserves_active_process_leases(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    first = _asset("first")
    second = _asset("second")
    third = _asset("third")
    first_path = cache.publish_bytes(first, [b"abc"])
    cache.acquire_lease("active-window", [first.identity])
    second_path = cache.publish_bytes(second, [b"def"])
    cache.publish_bytes(third, [b"ghi"])

    # Automatic admission cleanup preserved the active lease and evicted the
    # unleased least-recent source before third staging began.
    assert first_path.is_file()
    assert not second_path.exists()
    assert cache.get(third.identity) is not None
    cache.release_lease("active-window")
    assert not (cache.state / "leases/active-window.json").exists()


def test_source_reader_releases_after_exception_and_allows_later_eviction(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    asset = _asset("reader-exception")
    path = cache.publish_bytes(asset, [b"abc"])

    with pytest.raises(RuntimeError, match="reader failure"):
        with cache.source_reader(asset.identity, path):
            raise RuntimeError("reader failure")

    assert not cache._source_lock_path(asset.identity).exists()
    assert cache.evict_to_limit(0) == [asset.identity]


def test_stale_worker_lease_is_reclaimed_without_permanent_accumulation(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(10_000_000, 20_000_000, 1))
    asset = _asset("crashed-worker")
    cache.publish_bytes(asset, [b"abc"])
    context = multiprocessing.get_context("spawn")
    crashed = context.Process(target=_crash_after_lease, args=(str(cache.root), asset.identity))
    crashed.start()
    crashed.join(timeout=20)
    assert crashed.exitcode == 17

    assert cache.active_lease_identities() == set()
    assert not (cache.state / "leases/crashed-worker.json").exists()
    cache.acquire_lease("retry-worker", [asset.identity])
    cache.release_lease("retry-worker")
    assert cache.active_lease_identities() == set()


def test_selected_eviction_preserves_active_process_leases(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    asset = _asset("leased-selected-eviction")
    path = cache.publish_bytes(asset, [b"abc"])
    cache.acquire_lease("active-window", [asset.identity])

    assert cache.evict_identities([asset.identity]) == []
    assert path.is_file()
    assert cache.get(asset.identity) == path

    cache.release_lease("active-window")
    assert cache.evict_identities([asset.identity]) == [asset.identity]
    assert not path.exists()


@pytest.mark.parametrize("iteration", range(5))
def test_windows_multiprocess_rasterio_reader_serializes_eviction(
    tmp_path: Path, iteration: int
) -> None:
    """Exercise the production source lifecycle with actual spawned GDAL readers."""
    root = tmp_path / f"iteration-{iteration}" / "cache"
    cache = BoundedCache(root, DiskBudget(10_000_000, 20_000_000, 1))
    payload = _write_tiny_geotiff(tmp_path / f"source-{iteration}.tif")
    asset = _raster_asset(f"HLS.S30.race.{iteration}", payload)
    source_path = cache.publish_bytes(asset, [payload])
    context = multiprocessing.get_context("spawn")
    reader_ready = context.Event()
    release_reader = context.Event()
    evict_started = context.Event()
    reader_result = context.Queue()
    evict_result = context.Queue()
    reader = context.Process(
        target=_hold_rasterio_source_reader,
        args=(
            str(root),
            asset.identity,
            str(source_path),
            reader_ready,
            release_reader,
            reader_result,
        ),
    )
    evictor = context.Process(
        target=_evict_source_in_process,
        args=(str(root), 0, evict_started, evict_result),
    )
    reader.start()
    assert reader_ready.wait(timeout=20)
    evictor.start()
    assert evict_started.wait(timeout=20)
    evictor.join(timeout=0.5)
    assert evictor.is_alive(), "eviction must wait for the Rasterio reader, not hit WinError 32"
    release_reader.set()
    reader.join(timeout=20)
    evictor.join(timeout=20)
    assert reader.exitcode == 0
    assert evictor.exitcode == 0
    assert reader_result.get(timeout=5) == {"status": "PASS"}
    assert evict_result.get(timeout=5) == {"status": "PASS", "evicted": [asset.identity]}
    assert not source_path.exists()


def test_windows_multiprocess_rasterio_reader_serializes_duplicate_publish(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    cache = BoundedCache(root, DiskBudget(10_000_000, 20_000_000, 1))
    payload = _write_tiny_geotiff(tmp_path / "source.tif")
    asset = _raster_asset("HLS.S30.duplicate-publish", payload)
    source_path = cache.publish_bytes(asset, [payload])
    context = multiprocessing.get_context("spawn")
    reader_ready = context.Event()
    release_reader = context.Event()
    publish_started = context.Event()
    reader_result = context.Queue()
    publish_result = context.Queue()
    reader = context.Process(
        target=_hold_rasterio_source_reader,
        args=(
            str(root),
            asset.identity,
            str(source_path),
            reader_ready,
            release_reader,
            reader_result,
        ),
    )
    publisher = context.Process(
        target=_republish_source_in_process,
        args=(str(root), asset, payload, publish_started, publish_result),
    )
    reader.start()
    assert reader_ready.wait(timeout=20)
    publisher.start()
    assert publish_started.wait(timeout=20)
    publisher.join(timeout=0.5)
    assert publisher.is_alive(), "publication must not replace a canonical file under a reader"
    release_reader.set()
    reader.join(timeout=20)
    publisher.join(timeout=20)
    assert reader.exitcode == 0
    assert publisher.exitcode == 0
    assert reader_result.get(timeout=5) == {"status": "PASS"}
    assert publish_result.get(timeout=5)["status"] == "PASS"
    assert cache.get(asset.identity) == source_path


def test_download_admission_reclaims_to_normal_budget_and_preserves_reserved_sources(
    tmp_path: Path,
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    first = _asset("first")
    second = _asset("second")
    third = _asset("third")
    first_path = cache.publish_bytes(first, [b"abc"])
    cache.acquire_lease("localizing-window", [first.identity])
    cache.publish_bytes(second, [b"def"])

    # The third admission would exceed the normal six-byte working set.  It
    # must evict only the unreserved validated input before staging bytes.
    cache.publish_bytes(third, [b"ghi"])

    assert first_path.is_file()
    assert cache.get(first.identity) is not None
    assert cache.get(second.identity) is None
    assert cache.get(third.identity) is not None
    assert cache.working_bytes() <= cache.budget.normal_cache_bytes
    cache.release_lease("localizing-window")


def test_cache_eviction_defers_windows_shared_reader_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(3, 20, 1))
    source = _asset("shared")
    path = cache.publish_bytes(source, [b"abc"])
    original_unlink = Path.unlink

    def sharing_violation(candidate: Path, *args: object, **kwargs: object) -> None:
        if candidate == path:
            raise PermissionError(32, "used by another process", str(candidate))
        original_unlink(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", sharing_violation)
    assert cache.evict_to_normal_limit() == []
    assert path.is_file()
    assert cache.get(source.identity) == path


def test_cache_eviction_hashing_does_not_hold_index_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    cache.publish_bytes(_asset("first"), [b"abc"])
    cache.publish_bytes(_asset("second"), [b"def"])
    hashing = threading.Event()
    release = threading.Event()
    original = local_backend.sha256_file

    def controlled_hash(path: Path) -> str:
        if (
            threading.current_thread().name.startswith("eviction")
            and not hashing.is_set()
        ):
            hashing.set()
            assert release.wait(timeout=5)
        return original(path)

    monkeypatch.setattr(local_backend, "sha256_file", controlled_hash)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="eviction") as executor:
        eviction = executor.submit(cache.evict_to_limit, 3)
        assert hashing.wait(timeout=5)
        read = executor.submit(cache.get, _asset("second").identity)
        try:
            assert read.result(timeout=1) is not None
        finally:
            release.set()
        assert eviction.result(timeout=5)


def test_disk_hard_limit_stops_before_publish(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(2, 2, 1))
    with pytest.raises(DiskBudgetError, match="ceiling"):
        cache.publish_bytes(_asset(), [b"abc"])


def test_atomic_progress_write_is_replayable(tmp_path: Path) -> None:
    path = tmp_path / "state" / "progress.json"
    atomic_json(path, {"completed": ["Iowa|2020"], "remaining": 89})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "completed": ["Iowa|2020"],
        "remaining": 89,
    }
    assert list(path.parent.glob("*.part")) == []


def test_target_grid_is_frozen_5070_30m_and_snaps_outward() -> None:
    grid = target_grid((1.0, 31.0, 61.0, 92.0))
    assert grid == FrozenGrid(
        crs="EPSG:5070",
        transform=from_origin(0.0, 120.0, 30.0, 30.0),
        width=3,
        height=3,
    )


def test_benchmark_validation_requires_exact_reference_key_universes() -> None:
    weekly = [{"state": "Iowa", "window_key": "2020_20200413"}]
    scenes = [
        {
            "state": "Iowa",
            "window_key": "2020_20200413",
            "producer_granule_id": "HLS.S30.T15TUG.2020105T170901.v2.0",
        }
    ]
    reference = {
        "rows": {"Iowa|2020_20200413": {}},
        "scene_rows": {
            "Iowa|2020_20200413|HLS.S30.T15TUG.2020105T170901.v2.0": {}
        },
    }
    validate_benchmark_result(weekly, scenes, reference)
    with pytest.raises(LocalBackendError, match="weekly key universe"):
        validate_benchmark_result([], scenes, reference)


def test_window_compositor_applies_cdl_class_one_and_same_day_median() -> None:
    def scene(value: int, fmask: int = 0) -> dict[str, np.ndarray]:
        return {
            "blue": np.full((1, 2), value, dtype=np.int16),
            "green": np.full((1, 2), value, dtype=np.int16),
            "red": np.full((1, 2), value, dtype=np.int16),
            "nir": np.full((1, 2), value * 2, dtype=np.int16),
            "swir1": np.full((1, 2), value, dtype=np.int16),
            "swir2": np.full((1, 2), value, dtype=np.int16),
            "Fmask": np.full((1, 2), fmask, dtype=np.uint8),
        }

    composite, diagnostics = compose_analysis_window(
        [
            ("2020-06-01T16:00:00Z", scene(1000)),
            ("2020-06-01T17:00:00Z", scene(2000)),
        ],
        np.array([[1, 5]], dtype=np.uint8),
        np.ones((1, 2), dtype=bool),
    )
    assert composite["ndvi"][0, 0] == pytest.approx(1 / 3)
    assert np.isnan(composite["ndvi"][0, 1])
    assert diagnostics["crop_support_pixel_count"] == 1
    assert diagnostics["quality"] == 2
