"""Lease publication and eviction deletion must linearize on one index lock."""

import json
import threading
from pathlib import Path

import pytest

from aicrops import phase4b_local as module


def fixture_cache(tmp_path):
    cache = module.BoundedCache(tmp_path, module.DiskBudget(1024, 2048, 1))
    identity = "SYNTHETIC_TRANSACTION_FIXTURE|B01"
    path = cache.sources / "fixture.bin"
    path.write_bytes(b"synthetic source bytes")
    module.atomic_json(
        cache.index_path,
        {
            identity: dict(
                identity=identity,
                local_path="sources/fixture.bin",
                size_bytes=path.stat().st_size,
                sha256=module.sha256_file(path),
                completed_at="2026-11-05",
                download_status="complete",
                validation_status="validated_synthetic",
                url="https://example.invalid/source",
            )
        },
    )
    return cache, identity, path


@pytest.mark.parametrize("allow_missing", [False, True])
def test_lease_publication_holds_both_index_locks(tmp_path, monkeypatch, allow_missing):
    cache, identity, path = fixture_cache(tmp_path)
    original = module.atomic_json

    def publish(target, payload):
        if Path(target).parent == cache.state / "leases":
            assert module._CACHE_INDEX_LOCK.locked()
            assert cache.index_lock_path.exists()
            assert json.loads(cache.index_lock_path.read_text())["pid"] == __import__("os").getpid()
        return original(target, payload)

    monkeypatch.setattr(module, "atomic_json", publish)
    cache.acquire_lease("reader", [identity], allow_missing=allow_missing)
    assert path.exists()


@pytest.mark.parametrize("selected", [False, True])
def test_final_lease_snapshot_and_delete_share_index_transaction(tmp_path, monkeypatch, selected):
    cache, identity, path = fixture_cache(tmp_path)
    original = cache.active_lease_identities
    calls = []

    def snapshot():
        calls.append(1)
        if len(calls) >= 2:
            assert module._CACHE_INDEX_LOCK.locked()
            assert cache.index_lock_path.exists()
        return original()

    monkeypatch.setattr(cache, "active_lease_identities", snapshot)
    evicted = cache.evict_identities([identity]) if selected else cache.evict_to_limit(0)
    assert evicted == [identity] and not path.exists() and len(calls) >= 2


def test_publisher_blocks_eviction_until_lease_is_durable(tmp_path, monkeypatch):
    cache, identity, path = fixture_cache(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    errors = []
    original = module.atomic_json

    def publish(target, payload):
        if Path(target).parent == cache.state / "leases":
            entered.set()
            assert release.wait(5)
        return original(target, payload)

    def publisher():
        try:
            cache.acquire_lease("reader", [identity])
        except Exception as error:
            errors.append(error)

    def eviction():
        try:
            assert cache.evict_to_limit(0) == []
        except module.DiskBudgetError:
            pass
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    monkeypatch.setattr(module, "atomic_json", publish)
    reader = threading.Thread(target=publisher)
    reader.start()
    assert entered.wait(5)
    evictor = threading.Thread(target=eviction)
    evictor.start()
    try:
        assert not finished.wait(0.1), "Eviction completed while lease publication was paused"
    finally:
        release.set()
        reader.join(5)
        evictor.join(5)
    assert not reader.is_alive() and not evictor.is_alive() and not errors
    assert path.exists() and identity in cache._load_index()
    assert identity in cache.active_lease_identities()


def test_eviction_winner_cannot_be_followed_by_false_valid_lease(tmp_path):
    cache, identity, path = fixture_cache(tmp_path)
    assert cache.evict_to_limit(0) == [identity]
    with pytest.raises(module.LocalBackendError, match="unindexed"):
        cache.acquire_lease("reader", [identity])
    assert not (cache.state / "leases/reader.json").exists()
