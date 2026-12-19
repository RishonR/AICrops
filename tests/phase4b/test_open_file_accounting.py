"""Capacity checks must include active download and reducer writers on Windows."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from aicrops import phase4b_local as backend
from aicrops.phase4b_local import BoundedCache, DiskBudget, DiskBudgetError


def test_working_bytes_counts_open_files_and_subsequent_growth(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    (cache.sources / "published.tif").write_bytes(b"published")
    nested = cache.temporary / "state" / "year" / "week"
    nested.mkdir(parents=True)
    with (
        (cache.partials / "active.part").open("wb", buffering=0) as download,
        (nested / "scratch.f32").open("wb", buffering=0) as scratch,
    ):
        download.write(b"x" * 17)
        scratch.write(b"y" * 31)
        assert cache.working_bytes() == len(b"published") + 17 + 31
        download.write(b"x" * 23)
        scratch.write(b"y" * 47)
        assert cache.working_bytes() == len(b"published") + 40 + 78


def test_mutable_paths_bypass_stale_directory_size_metadata(tmp_path: Path, monkeypatch) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(1000, 2000, 1))
    (cache.sources / "published.tif").write_bytes(b"published")
    (cache.partials / "active.part").write_bytes(b"x" * 17)
    (cache.temporary / "scratch.f32").write_bytes(b"y" * 31)
    original_scandir = backend.os.scandir

    class StaleEntry:
        def __init__(self, entry):
            self.entry = entry
            self.path = entry.path

        def is_dir(self, **kwargs):
            return self.entry.is_dir(**kwargs)

        def is_file(self, **kwargs):
            return self.entry.is_file(**kwargs)

        def stat(self, **kwargs):
            if self.entry.name in {"active.part", "scratch.f32"}:
                return SimpleNamespace(st_size=0)
            return self.entry.stat(**kwargs)

    @contextmanager
    def stale_scandir(path):
        with original_scandir(path) as entries:
            yield (StaleEntry(entry) for entry in entries)

    monkeypatch.setattr(backend.os, "scandir", stale_scandir)
    assert cache.working_bytes() == len(b"published") + 17 + 31


def test_capacity_rejects_open_scratch_that_cannot_be_reclaimed(tmp_path: Path) -> None:
    cache = BoundedCache(tmp_path / "cache", DiskBudget(6, 20, 1))
    with (cache.temporary / "active.f32").open("wb", buffering=0) as scratch:
        scratch.write(b"x" * 9)
        with pytest.raises(DiskBudgetError):
            cache.assert_capacity()
