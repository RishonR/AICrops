"""Regression tests for the bounded corrected-week execution primitives."""

from __future__ import annotations

import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio  # type: ignore[import-untyped]
from rasterio.io import MemoryFile  # type: ignore[import-untyped]
from rasterio.windows import Window  # type: ignore[import-untyped]
from scripts.run_phase4b_corrected_week import (
    AMENDED_PORTABLE_FIELDS,
    AMENDED_REDUCER_FIELDS,
    AMENDED_SPECTRAL_FIELDS,
    AMENDED_SUPPORT_FIELDS,
    GRID_TRANSFORM,
    _acquire_temporary_workspace_lock,
    _band_names,
    _cleanup_temporary_workspace,
    _close_float32_array,
    _conservative_source_window_on_target,
    _contiguous_window_shards,
    _ExactGridReader,
    _initial_weekly_qa,
    _open_float32_array,
    _process_blocks_with_bounded_lookahead,
    _publish_final_status,
    _read_scene_sources,
    _release_temporary_workspace_lock,
    _scene_inventory_status,
    _windows_intersect,
)


def _memory_dataset(values: np.ndarray):  # type: ignore[no-untyped-def]
    memory = MemoryFile()
    dataset = memory.open(
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs="EPSG:5070",
        transform=GRID_TRANSFORM,
    )
    dataset.write(values, 1)
    return memory, dataset


def test_exact_reflectance_reader_scales_before_identity_bilinear_sampling() -> None:
    memory, dataset = _memory_dataset(
        np.array([[1000, 2000], [3000, 4000]], dtype=np.int16)
    )
    try:
        reader = _ExactGridReader(dataset, categorical=False)
        result = reader.read(
            1,
            window=Window(0, 0, 2, 2),
            out_dtype="float32",
        )
    finally:
        dataset.close()
        memory.close()
    np.testing.assert_array_equal(
        result,
        np.array([[1000, 2000], [3000, 4000]], dtype=np.float32)
        * np.float32(0.0001),
    )


def test_fused_reflectance_and_nearest_mask_match_separate_reads() -> None:
    memory, dataset = _memory_dataset(
        np.array([[1000, 2000], [3000, 4000]], dtype=np.int16)
    )
    try:
        reader = _ExactGridReader(dataset, categorical=False)
        window = Window(0, 0, 2, 2)
        expected_values = reader.read(1, window=window, out_dtype="float32")
        expected_mask = reader.read_masks(1, window=window)
        values, mask = reader.read_reflectance_with_nearest_mask(window)
    finally:
        dataset.close()
        memory.close()
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_array_equal(mask, expected_mask)


def test_exact_categorical_reader_preserves_identity_lattice() -> None:
    expected = np.array([[0, 1], [254, 255]], dtype=np.uint8)
    memory, dataset = _memory_dataset(expected)
    try:
        reader = _ExactGridReader(dataset, categorical=True)
        result = reader.read(
            1,
            window=Window(0, 0, 2, 2),
            out_dtype="uint8",
        )
    finally:
        dataset.close()
        memory.close()
    np.testing.assert_array_equal(result, expected)


def test_portable_authority_field_families_are_explicit_and_disjoint() -> None:
    assert AMENDED_SUPPORT_FIELDS == {"crop_support_pixel_count", "crop_support_area_m2"}
    assert {"valid_pixel_count", "represented_valid_area_m2"} <= AMENDED_SPECTRAL_FIELDS
    assert AMENDED_REDUCER_FIELDS.isdisjoint(AMENDED_SUPPORT_FIELDS)
    assert AMENDED_REDUCER_FIELDS.isdisjoint(AMENDED_SPECTRAL_FIELDS)
    assert AMENDED_SUPPORT_FIELDS.isdisjoint(AMENDED_SPECTRAL_FIELDS)
    assert AMENDED_PORTABLE_FIELDS == (
        AMENDED_REDUCER_FIELDS | AMENDED_SUPPORT_FIELDS | AMENDED_SPECTRAL_FIELDS
    )


def test_source_window_filter_is_conservative_at_grid_boundary() -> None:
    memory, dataset = _memory_dataset(np.ones((2, 2), dtype=np.uint8))
    try:
        window = _conservative_source_window_on_target(dataset, margin_pixels=1)
    finally:
        dataset.close()
        memory.close()
    assert window == (0, 0, 3, 3)
    assert _windows_intersect(window, Window(2, 2, 1, 1))
    assert not _windows_intersect(window, Window(3, 3, 1, 1))


def test_window_shards_preserve_canonical_order_without_empty_shards() -> None:
    windows = [Window(index, 0, 1, 1) for index in range(10)]
    shards = _contiguous_window_shards(windows, workers=3)
    assert [len(shard) for shard in shards] == [4, 3, 3]
    assert [window for shard in shards for window in shard] == windows


def test_bounded_lookahead_submits_later_block_before_prior_straggler_finishes() -> None:
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    consumed: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        def submit(name: str):  # type: ignore[no-untyped-def]
            def run() -> str:
                if name == "first":
                    first_started.set()
                    assert release_first.wait(timeout=2)
                else:
                    assert first_started.wait(timeout=2)
                    second_started.set()
                    release_first.set()
                return name

            return pool.submit(run)

        _process_blocks_with_bounded_lookahead(
            ["first", "second"],
            max_inflight_blocks=2,
            submit=submit,
            consume=lambda future: consumed.append(future.result()),
        )
    assert consumed == ["first", "second"]


def test_scene_workers_open_and_close_their_own_dataset_readers(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stream = "HLSS30"
    paths: dict[str, Path] = {}
    original_open = rasterio.open
    for band in {*_band_names(stream).values(), "Fmask"}:
        path = tmp_path / f"{band}.tif"
        dtype = "uint8" if band == "Fmask" else "int16"
        with original_open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype=dtype,
            crs="EPSG:5070",
            transform=GRID_TRANSFORM,
        ) as dataset:
            dataset.write(np.zeros((2, 2), dtype=dtype), 1)
        paths[band] = path

    barrier = threading.Barrier(2)
    instances = []
    instances_lock = threading.Lock()

    class TrackedDataset:
        def __init__(self, dataset, path: Path) -> None:  # type: ignore[no-untyped-def]
            self.dataset = dataset
            self.path = path
            self.opening_thread = threading.get_ident()
            self.reading_threads: set[int] = set()
            self.closed = False
            self.waited = False

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(self.dataset, name)

        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *args) -> None:  # type: ignore[no-untyped-def]
            self.dataset.close()
            self.closed = True

        def _record_read(self) -> None:
            self.reading_threads.add(threading.get_ident())
            if self.path.name == "Fmask.tif" and not self.waited:
                self.waited = True
                barrier.wait(timeout=5)

        def read(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            self._record_read()
            return self.dataset.read(*args, **kwargs)

        def read_masks(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            self._record_read()
            return self.dataset.read_masks(*args, **kwargs)

    def tracked_open(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        instance = TrackedDataset(original_open(path, *args, **kwargs), Path(path))
        with instances_lock:
            instances.append(instance)
        return instance

    monkeypatch.setattr(rasterio, "open", tracked_open)
    window = Window(0, 0, 2, 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_read_scene_sources, paths, stream, window)
            for _ in range(2)
        ]
        for future in futures:
            fmask, reflectance = future.result()
            assert fmask.shape == (2, 2)
            assert set(reflectance) == set(_band_names(stream))

    assert len({instance.opening_thread for instance in instances}) == 2
    assert all(instance.reading_threads == {instance.opening_thread} for instance in instances)
    assert all(instance.closed for instance in instances)


def test_final_status_supersedes_interim_ee_v8_failure(tmp_path) -> None:  # type: ignore[no-untyped-def]
    result_path = tmp_path / "result.json"
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps({"status": "FAIL", "mismatch_count": 4}))
    result_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "mismatch_count": 0,
                "runtime_seconds": 12.5,
                "historical_ee_v8_known_differences": [{"field": "cloud_fraction"}],
            }
        )
    )
    _publish_final_status(result_path, status_path)
    status = json.loads(status_path.read_text())
    assert status["status"] == "PASS"
    assert status["mismatch_count"] == 0
    assert status["historical_ee_v8_known_difference_count"] == 1
    assert status["supersedes_interim_status"] is True


def test_temporary_workspace_cleanup_reports_and_removes_reproducible_files(
    tmp_path,
) -> None:  # type: ignore[no-untyped-def]
    workspace = tmp_path / "temporary" / "iowa" / "2020" / "2020_20200420"
    workspace.mkdir(parents=True)
    (workspace / "ndvi.f32").write_bytes(b"1234")
    (workspace / "scratch.part").write_bytes(b"56")

    assert _cleanup_temporary_workspace(workspace) == {
        "path": str(workspace.resolve()),
        "files_removed": 2,
        "bytes_removed": 6,
    }
    assert not workspace.exists()


def test_temporary_workspace_cleanup_retries_only_transient_windows_sharing_violation(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    workspace = tmp_path / "temporary" / "iowa" / "2020" / "2020_20200420"
    workspace.mkdir(parents=True)
    (workspace / "evi.f32").write_bytes(b"1234")
    real_rmtree = shutil.rmtree
    calls = 0

    def transient_rmtree(path, *, ignore_errors):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 1:
            error = PermissionError("sharing violation")
            error.winerror = 32  # type: ignore[attr-defined]
            raise error
        return real_rmtree(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(shutil, "rmtree", transient_rmtree)
    result = _cleanup_temporary_workspace(workspace)
    assert result["files_removed"] == 1
    assert calls == 2
    assert not workspace.exists()


def test_temporary_workspace_cleanup_preserves_workspace_on_live_sharing_violation(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    workspace = tmp_path / "temporary" / "iowa" / "2020" / "2020_20200420"
    workspace.mkdir(parents=True)
    locked = workspace / "evi.f32"
    locked.write_bytes(b"1234")

    def live_owner_rmtree(path, *, ignore_errors):  # type: ignore[no-untyped-def]
        error = PermissionError("live writer still owns evi.f32")
        error.winerror = 32  # type: ignore[attr-defined]
        raise error

    monkeypatch.setattr(shutil, "rmtree", live_owner_rmtree)
    with np.testing.assert_raises_regex(PermissionError, "live writer"):
        _cleanup_temporary_workspace(workspace)
    assert locked.is_file()


def test_temporary_workspace_lock_rejects_concurrent_owner(tmp_path) -> None:  # type: ignore[no-untyped-def]
    workspace = tmp_path / "temporary" / "iowa" / "2020" / "2020_20200420"
    first = _acquire_temporary_workspace_lock(workspace)
    try:
        with np.testing.assert_raises_regex(RuntimeError, "already active"):
            _acquire_temporary_workspace_lock(workspace)
    finally:
        _release_temporary_workspace_lock(first)
    second = _acquire_temporary_workspace_lock(workspace)
    _release_temporary_workspace_lock(second)


def test_empty_weekly_value_file_opens_as_empty_array_not_memmap(
    tmp_path,
) -> None:  # type: ignore[no-untyped-def]
    empty = tmp_path / "empty.f32"
    empty.touch()
    result = _open_float32_array(empty)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert result.shape == (0,)

    populated = tmp_path / "populated.f32"
    np.asarray([0.25, 0.5], dtype=np.float32).tofile(populated)
    mapped = _open_float32_array(populated)
    np.testing.assert_array_equal(mapped, [0.25, 0.5])
    _close_float32_array(mapped)
    populated.unlink()


def test_empty_scene_inventory_is_valid_no_source_observation() -> None:
    assert _scene_inventory_status([]) == "NO_SOURCE_OBSERVATION"
    assert _scene_inventory_status(["scene-a"]) == "AVAILABLE"
    assert _initial_weekly_qa() == {
        "opportunity": 0.0,
        "cloud": 0.0,
        "snow": 0.0,
        "aerosol_0": 0.0,
        "aerosol_1": 0.0,
        "aerosol_2": 0.0,
        "aerosol_3": 0.0,
        "quality": 0.0,
    }
