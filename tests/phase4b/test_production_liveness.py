"""Duplicate detection must inspect process liveness without sending a signal."""

import json
import os
from pathlib import Path

import pytest

from aicrops import phase4b_production as production


def test_duplicate_unit_lock_never_signals_the_current_process(tmp_path, monkeypatch):
    lock = tmp_path / "unit.lock"
    production.acquire_unit_lock(lock)

    def reject_signal(*args):
        raise AssertionError("Liveness checks must not signal the production owner")

    monkeypatch.setattr(production.os, "kill", reject_signal)
    with pytest.raises(production.ProductionContractError, match="already active"):
        production.acquire_unit_lock(lock)
    assert json.loads(lock.read_text())["pid"] == os.getpid()


def test_unit_lock_uses_safe_liveness_result_for_another_owner(tmp_path: Path, monkeypatch):
    lock = tmp_path / "unit.lock"
    lock.write_text(json.dumps({"pid": 4321}))
    observed = []

    def alive(pid):
        observed.append(pid)
        return True

    monkeypatch.setattr(production, "_pid_is_alive", alive)
    with pytest.raises(production.ProductionContractError, match="4321"):
        production.acquire_unit_lock(lock)
    assert observed == [4321]
    assert json.loads(lock.read_text())["pid"] == 4321
