from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aicrops.phase4b_promotion import (
    PromotionInput,
    PromotionIntegrityError,
    promote_crash_safe,
    sha256_file,
    validate_startup_universe,
)

CODE_SHA = "2" * 40


class SimulatedCrash(BaseException):
    pass


@dataclass
class PromotionFixture:
    root: Path
    quarantine_manifest: Path
    quarantine_sha256: str
    journal: Path
    final_manifest: Path
    inputs: list[PromotionInput]
    old_result_bytes: dict[str, bytes]
    old_status_bytes: dict[str, bytes]

    def promote(self, fault_hook: Any = None) -> dict[str, Any]:
        return promote_crash_safe(
            inputs=self.inputs,
            root=self.root,
            journal_path=self.journal,
            final_manifest_path=self.final_manifest,
            code_sha=CODE_SHA,
            quarantine_manifest_path=self.quarantine_manifest,
            quarantine_manifest_sha256=self.quarantine_sha256,
            fault_hook=fault_hook,
        )

    def originals(self) -> list[dict[str, Any]]:
        return [
            {
                "authority_key": item.authority_key,
                "path": str(item.original_result_path),
                "sha256": item.original_result_sha256,
            }
            for item in self.inputs
        ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path, count: int = 3) -> PromotionFixture:
    root = tmp_path / "recovery"
    canonical = tmp_path / "canonical"
    corrected = root / "recompute"
    manifest = tmp_path / "input_authority_quarantine.json"
    manifest.write_text(json.dumps({"affected_count": count}) + "\n", encoding="utf-8")
    inputs: list[PromotionInput] = []
    old_result_bytes: dict[str, bytes] = {}
    old_status_bytes: dict[str, bytes] = {}
    for index in range(count):
        window = f"2017_201704{17 + index:02d}"
        key = f"Iowa|{window}"
        old_result = canonical / f"{window}.json"
        old_status = canonical / f"{window}_status.json"
        new_result = corrected / f"{window}.json"
        new_status = corrected / f"{window}_status.json"
        corrected_cdl = tmp_path / "provenance" / f"cdl-{index}.tif"
        corrected_boundary = tmp_path / "provenance" / f"boundary-{index}.json"
        corrected_cdl.parent.mkdir(parents=True, exist_ok=True)
        corrected_cdl.write_bytes(f"causal-cdl-{index}".encode())
        corrected_boundary.write_bytes(f"boundary-reference-{index}".encode())
        corrected_cdl_sha256 = sha256_file(corrected_cdl)
        corrected_boundary_sha256 = sha256_file(corrected_boundary)
        _write_json(
            old_result,
            {
                "authority_key": key,
                "status": "PASS",
                "mismatch_count": 0,
                "generation": "old",
            },
        )
        old_result_sha256 = sha256_file(old_result)
        _write_json(
            old_status,
            {
                "status": "PASS",
                "result_sha256": old_result_sha256,
                "generation": "old",
            },
        )
        corrected_result_payload = {
            "authority_key": key,
            "status": "PASS",
            "mismatch_count": 0,
            "candidate_weekly_row": {"crop_year": 2017, "crop_support_year": 2016},
            "cdl_sha256": corrected_cdl_sha256,
            "boundary_reference_sha256": corrected_boundary_sha256,
            "generation": "corrected",
        }
        _write_json(new_result, corrected_result_payload)
        corrected_result_sha256 = sha256_file(new_result)
        _write_json(
            new_status,
            {
                "authority_key": key,
                "status": "PASS",
                "mismatch_count": 0,
                "result_sha256": corrected_result_sha256,
                "generation": "corrected",
            },
        )
        inputs.append(
            PromotionInput(
                authority_key=key,
                original_result_path=old_result,
                original_result_sha256=old_result_sha256,
                original_status_path=old_status,
                corrected_result_path=new_result,
                corrected_result_sha256=corrected_result_sha256,
                corrected_status_path=new_status,
                corrected_status_sha256=sha256_file(new_status),
                crop_support_year=2016,
                corrected_cdl_path=corrected_cdl,
                corrected_cdl_sha256=corrected_cdl_sha256,
                corrected_boundary_reference_path=corrected_boundary,
                corrected_boundary_reference_sha256=corrected_boundary_sha256,
                original_cdl_sha256="f" * 64,
            )
        )
        old_result_bytes[key] = old_result.read_bytes()
        old_status_bytes[key] = old_status.read_bytes()
    return PromotionFixture(
        root=root,
        quarantine_manifest=manifest,
        quarantine_sha256=sha256_file(manifest),
        journal=root / "promotion_journal.json",
        final_manifest=root / "promotion_supersession_manifest.json",
        inputs=inputs,
        old_result_bytes=old_result_bytes,
        old_status_bytes=old_status_bytes,
    )


def _crash_at(expected_event: str) -> Any:
    def hook(event: str) -> None:
        if event == expected_event:
            raise SimulatedCrash(event)

    return hook


def _assert_corrected(env: PromotionFixture) -> None:
    for item in env.inputs:
        assert sha256_file(item.original_result_path) == item.corrected_result_sha256
        assert item.original_status_path is not None
        assert sha256_file(item.original_status_path) == item.corrected_status_sha256


def test_clean_promotion_from_all_old_state(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    outcome = env.promote()
    assert outcome["count"] == 3
    _assert_corrected(env)
    assert json.loads(env.journal.read_text())["state"] == "COMPLETE"


def test_restart_before_any_canonical_replacement(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at("after_journal_prepared"))
    assert all(
        item.original_result_path.read_bytes() == env.old_result_bytes[item.authority_key]
        for item in env.inputs
    )
    env.promote()
    _assert_corrected(env)


def test_crash_after_original_preservation_before_journal_update(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    key = env.inputs[0].authority_key
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(f"after_originals_copied_before_journal:{key}"))
    assert json.loads(env.journal.read_text())["records"][0]["state"] == "PREPARED"
    env.promote()
    _assert_corrected(env)


def test_crash_after_result_replacement_before_status_replacement(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    item = env.inputs[0]
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(f"after_result_promoted:{item.authority_key}"))
    assert sha256_file(item.original_result_path) == item.corrected_result_sha256
    assert item.original_status_path is not None
    assert item.original_status_path.read_bytes() == env.old_status_bytes[item.authority_key]
    env.promote()
    _assert_corrected(env)


def test_crash_after_pair_replacement_before_record_finalization(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    item = env.inputs[0]
    event = f"after_status_replaced_before_journal:{item.authority_key}"
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(event))
    _assert_corrected(env)
    assert json.loads(env.journal.read_text())["records"][0]["state"] == (
        "CANONICAL_RESULT_PROMOTED"
    )
    env.promote()
    assert json.loads(env.journal.read_text())["state"] == "COMPLETE"


def test_crash_after_several_keys_leaves_mixed_recognized_generations(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    second_key = env.inputs[1].authority_key
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(f"after_record_validated:{second_key}"))
    assert sha256_file(env.inputs[0].original_result_path) == env.inputs[0].corrected_result_sha256
    assert sha256_file(env.inputs[1].original_result_path) == env.inputs[1].corrected_result_sha256
    assert (
        env.inputs[2].original_result_path.read_bytes()
        == env.old_result_bytes[env.inputs[2].authority_key]
    )
    validate_startup_universe(
        original_records=env.originals(),
        journal_path=env.journal,
        code_sha=CODE_SHA,
        quarantine_manifest_sha256=env.quarantine_sha256,
    )
    env.promote()
    _assert_corrected(env)


def test_restart_after_all_canonical_corrected_before_finalization(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at("after_final_manifest_written"))
    _assert_corrected(env)
    assert env.final_manifest.is_file()
    assert json.loads(env.journal.read_text())["state"] == "PROMOTING"
    env.promote()
    assert json.loads(env.journal.read_text())["state"] == "COMPLETE"


def test_existing_valid_quarantine_backup_is_reused(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    item = env.inputs[0]
    result_backup = (
        env.root
        / "quarantined_originals"
        / "iowa"
        / f"{item.authority_key.split('|')[1]}.{item.original_result_sha256}.json"
    )
    assert item.original_status_path is not None
    old_status_sha = sha256_file(item.original_status_path)
    status_backup = result_backup.with_name(
        f"{item.authority_key.split('|')[1]}_status.{old_status_sha}.json"
    )
    result_backup.parent.mkdir(parents=True)
    shutil.copy2(item.original_result_path, result_backup)
    shutil.copy2(item.original_status_path, status_backup)
    result_mtime = result_backup.stat().st_mtime_ns
    status_mtime = status_backup.stat().st_mtime_ns
    env.promote()
    assert result_backup.stat().st_mtime_ns == result_mtime
    assert status_backup.stat().st_mtime_ns == status_mtime


def test_corrupted_quarantine_backup_fails_closed(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    item = env.inputs[0]
    backup = (
        env.root
        / "quarantined_originals"
        / "iowa"
        / f"{item.authority_key.split('|')[1]}.{item.original_result_sha256}.json"
    )
    backup.parent.mkdir(parents=True)
    backup.write_bytes(b"unknown backup bytes")
    with pytest.raises(PromotionIntegrityError, match="Conflicting quarantine result"):
        env.promote()
    assert item.original_result_path.read_bytes() == env.old_result_bytes[item.authority_key]


def test_unexpected_canonical_hash_fails_closed(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at("after_journal_prepared"))
    env.inputs[0].original_result_path.write_bytes(b"unrecognized canonical bytes")
    with pytest.raises(PromotionIntegrityError, match="Unexpected canonical result state"):
        env.promote()


def test_no_journal_unexpected_canonical_hash_remains_hard_failure(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    env.inputs[0].original_result_path.write_bytes(b"unrecognized canonical bytes")
    with pytest.raises(PromotionIntegrityError, match="Original canonical"):
        validate_startup_universe(
            original_records=env.originals(),
            journal_path=env.journal,
            code_sha=CODE_SHA,
            quarantine_manifest_sha256=env.quarantine_sha256,
        )


def test_corrected_staging_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    env = _fixture(tmp_path, count=1)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at("after_journal_prepared"))
    env.inputs[0].corrected_result_path.write_bytes(b"changed corrected staging")
    with pytest.raises(PromotionIntegrityError, match="Corrected result hash mismatch"):
        env.promote()
    assert (
        env.inputs[0].original_result_path.read_bytes()
        == env.old_result_bytes[env.inputs[0].authority_key]
    )


def test_complete_rerun_is_idempotent_no_op(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    first = env.promote()
    paths = [env.journal, env.final_manifest]
    paths.extend(item.original_result_path for item in env.inputs)
    paths.extend(item.original_status_path for item in env.inputs if item.original_status_path)
    mtimes = {path: path.stat().st_mtime_ns for path in paths}
    second = env.promote()
    assert second == first
    assert {path: path.stat().st_mtime_ns for path in paths} == mtimes


def test_original_historical_bytes_remain_sha_identical_and_recoverable(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    env.promote()
    journal = json.loads(env.journal.read_text())
    for record in journal["records"]:
        key = record["authority_key"]
        result_backup = Path(record["quarantined_original_result_path"])
        status_backup = Path(record["quarantined_original_status_path"])
        assert result_backup.read_bytes() == env.old_result_bytes[key]
        assert status_backup.read_bytes() == env.old_status_bytes[key]
        assert sha256_file(result_backup) == record["original_result_sha256"]
        assert sha256_file(status_backup) == record["original_status_sha256"]


def test_final_manifest_contains_exact_expected_universe(tmp_path: Path) -> None:
    env = _fixture(tmp_path)
    env.promote()
    final = json.loads(env.final_manifest.read_text())
    assert final["promoted_count"] == len(env.inputs)
    assert len(final["records"]) == len(env.inputs)
    assert {record["authority_key"] for record in final["records"]} == {
        item.authority_key for item in env.inputs
    }
    assert all(record["old_status_sha256"] for record in final["records"])
    assert all(record["new_status_sha256"] for record in final["records"])


def _prepared(tmp_path: Path) -> PromotionFixture:
    env = _fixture(tmp_path)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at("after_journal_prepared"))
    return env


def _startup(env: PromotionFixture) -> None:
    validate_startup_universe(
        original_records=env.originals(),
        journal_path=env.journal,
        code_sha=CODE_SHA,
        quarantine_manifest_sha256=env.quarantine_sha256,
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "canonical",
        "staging",
        "escape",
        "case_alias",
        "backup_pair",
        "duplicate",
        "invalid_state",
        "count",
        "expected_count",
        "universe",
        "record_state",
    ],
)
def test_invalid_journal_rejected_before_mutation(tmp_path: Path, mutation: str) -> None:
    env = _prepared(tmp_path)
    journal = json.loads(env.journal.read_text())
    row = journal["records"][0]
    if mutation == "canonical":
        row["quarantined_original_result_path"] = row["original_result_path"]
        row["quarantined_original_status_path"] = row["original_status_path"]
    elif mutation == "staging":
        row["quarantined_original_result_path"] = row["corrected_result_path"]
    elif mutation == "escape":
        row["quarantined_original_result_path"] = str(tmp_path / "escaped.json")
    elif mutation == "case_alias":
        row["quarantined_original_result_path"] = row["original_result_path"].upper()
    elif mutation == "backup_pair":
        row["quarantined_original_status_path"] = row["quarantined_original_result_path"]
    elif mutation == "duplicate":
        journal["records"][1] = row.copy()
    elif mutation == "invalid_state":
        journal["state"] = "INVALID"
    elif mutation == "count":
        journal["records"].pop()
    elif mutation == "expected_count":
        journal["expected_mapping_count"] += 1
    elif mutation == "universe":
        row["authority_key"] = "Iowa|2017_20170801"
    else:
        row["state"] = "INVALID"
    _write_json(env.journal, journal)
    for action in (lambda: _startup(env), env.promote):
        with pytest.raises(PromotionIntegrityError):
            action()
    for item in env.inputs:
        assert item.original_result_path.read_bytes() == env.old_result_bytes[item.authority_key]
        assert item.original_status_path is not None
        assert item.original_status_path.read_bytes() == env.old_status_bytes[item.authority_key]


@pytest.mark.parametrize("which", ["result", "status"])
def test_missing_backup_after_promotion_rejected(tmp_path: Path, which: str) -> None:
    env = _fixture(tmp_path, 1)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(f"after_result_promoted:{env.inputs[0].authority_key}"))
    row = json.loads(env.journal.read_text())["records"][0]
    Path(row[f"quarantined_original_{which}_path"]).unlink()
    with pytest.raises(PromotionIntegrityError, match="without verified original backup"):
        env.promote()


def test_backup_reverified_before_complete(tmp_path: Path) -> None:
    env = _fixture(tmp_path, 1)

    def hook(event: str) -> None:
        if event == "after_final_manifest_written":
            row = json.loads(env.journal.read_text())["records"][0]
            Path(row["quarantined_original_status_path"]).unlink()

    with pytest.raises(PromotionIntegrityError):
        env.promote(hook)
    assert json.loads(env.journal.read_text())["state"] != "COMPLETE"


def test_changed_manifest_rejected(tmp_path: Path) -> None:
    env = _prepared(tmp_path)
    env.quarantine_manifest.write_text("{}")
    with pytest.raises(PromotionIntegrityError, match="Quarantine manifest"):
        env.promote()


@pytest.mark.parametrize("content", ["{", "[]"])
def test_corrupt_journal_rejected(tmp_path: Path, content: str) -> None:
    env = _prepared(tmp_path)
    env.journal.write_text(content)
    with pytest.raises(PromotionIntegrityError):
        _startup(env)
    with pytest.raises(PromotionIntegrityError):
        env.promote()


def test_stale_parts_are_never_adopted(tmp_path: Path) -> None:
    env = _prepared(tmp_path)
    stale = [
        env.journal.with_name(".promotion_journal.json.dead.part"),
        env.inputs[0].original_result_path.with_suffix(".json.promotion.part"),
    ]
    for path in stale:
        path.write_bytes(b"incomplete garbage")
    env.promote()
    _assert_corrected(env)
    assert all(path.read_bytes() == b"incomplete garbage" for path in stale)


def test_exclusive_writer_and_release(tmp_path: Path) -> None:
    from aicrops.phase4b_promotion import promotion_lock

    env = _fixture(tmp_path, 1)
    with promotion_lock(env.root):
        with pytest.raises(PromotionIntegrityError, match="lock unavailable"):
            env.promote()
        assert not env.journal.exists()
    env.promote()
    _assert_corrected(env)


def test_process_death_releases_writer_lock(tmp_path: Path) -> None:
    import subprocess
    import sys

    env = _fixture(tmp_path, 1)
    program = (
        "import sys,os; from pathlib import Path; "
        "from aicrops.phase4b_promotion import promotion_lock; "
        "lock=promotion_lock(Path(sys.argv[1])); lock.__enter__(); "
        "print('locked', flush=True); sys.stdin.readline(); os._exit(91)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", program, str(env.root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(PromotionIntegrityError, match="lock unavailable"):
            env.promote()
    finally:
        # Exit the actual interpreter, including when sys.executable is a
        # Windows venv launcher. os._exit bypasses context-manager cleanup.
        child.communicate(input="\n", timeout=5)
    env.promote()
    _assert_corrected(env)


@pytest.mark.parametrize("event", ["after_original_preserved", "after_status_promoted"])
def test_additional_persisted_boundaries(tmp_path: Path, event: str) -> None:
    env = _fixture(tmp_path, 1)
    with pytest.raises(SimulatedCrash):
        env.promote(_crash_at(f"{event}:{env.inputs[0].authority_key}"))
    env.promote()
    _assert_corrected(env)


@pytest.mark.parametrize(
    "case",
    ["valid", "missing", "malformed", "wrong_head", "untracked", "modified", "executing", "module"],
)
def test_committed_code_provenance(tmp_path: Path, monkeypatch: Any, case: str) -> None:
    import importlib.util
    import subprocess

    script = Path(__file__).resolve().parents[2] / "scripts/cdl_authority_recovery.py"
    spec = importlib.util.spec_from_file_location("recovery_pin_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = tmp_path / "code"
    paths = [code / "scripts/cdl_authority_recovery.py", code / "src/aicrops/phase4b_promotion.py"]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"committed bytes\r\n")
    deployed = tmp_path / "deployed.py"
    deployed.write_bytes(paths[0].read_bytes())
    imported = tmp_path / "module.py"
    imported.write_bytes(paths[1].read_bytes())

    def git(command: list[str], **kwargs: Any) -> Any:
        if command[1] == "rev-parse":
            output = (("3" * 40 if case == "wrong_head" else CODE_SHA) + "\n").encode()
        elif command[1] == "cat-file":
            if case == "untracked":
                raise subprocess.CalledProcessError(1, command)
            output = b"committed bytes\r\n"
        else:
            output = b"tracked"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(module.subprocess, "run", git)
    if case == "modified":
        paths[1].write_bytes(b"modified")
    if case == "executing":
        deployed.write_bytes(b"wrong executable")
    if case == "module":
        imported.write_bytes(b"wrong import")
    pin = "" if case == "missing" else "bad" if case == "malformed" else CODE_SHA

    def check() -> None:
        module.validate_code_provenance(
            code=code, pin=pin, executing_script=deployed, imported_module=imported
        )

    if case == "valid":
        check()
    else:
        with pytest.raises(RuntimeError):
            check()


@pytest.mark.parametrize("failure_at", [1, 3, 4, 6])
def test_atomic_replace_failure_resumes(tmp_path: Path, monkeypatch: Any, failure_at: int) -> None:
    import aicrops.phase4b_promotion as promotion

    env = _fixture(tmp_path, 1)
    real_replace = promotion.os.replace
    calls = 0

    def replace(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == failure_at:
            raise OSError("injected publication failure")
        real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(promotion.os, "replace", replace)
        with pytest.raises(OSError, match="injected"):
            env.promote()
    env.promote()
    _assert_corrected(env)
    assert not list(tmp_path.rglob("*.part"))


def test_permission_error_retry(tmp_path: Path, monkeypatch: Any) -> None:
    import aicrops.phase4b_promotion as promotion

    env = _fixture(tmp_path, 1)
    real_replace = promotion.os.replace
    attempts = 0

    def replace(source: Path, destination: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise PermissionError("transient sharing violation")
        real_replace(source, destination)

    monkeypatch.setattr(promotion.os, "replace", replace)
    monkeypatch.setattr(promotion.time, "sleep", lambda _: None)
    env.promote()
    assert attempts > 2
    _assert_corrected(env)


def test_hardlink_backup_alias_rejected(tmp_path: Path) -> None:
    import os

    env = _prepared(tmp_path)
    row = json.loads(env.journal.read_text())["records"][0]
    backup = Path(row["quarantined_original_result_path"])
    backup.parent.mkdir(parents=True, exist_ok=True)
    os.link(env.inputs[0].original_result_path, backup)
    with pytest.raises(PromotionIntegrityError, match="alias"):
        env.promote()
    assert (
        env.inputs[0].original_result_path.read_bytes()
        == env.old_result_bytes[env.inputs[0].authority_key]
    )


def test_startup_rejects_changed_staging_mapping(tmp_path: Path) -> None:
    env = _prepared(tmp_path)
    with pytest.raises(PromotionIntegrityError, match="staging mapping"):
        validate_startup_universe(
            original_records=env.originals(),
            journal_path=env.journal,
            code_sha=CODE_SHA,
            quarantine_manifest_sha256=env.quarantine_sha256,
            corrected_paths={item.authority_key: tmp_path / "wrong.json" for item in env.inputs},
        )


def test_duplicate_json_fields_rejected(tmp_path: Path) -> None:
    env = _prepared(tmp_path)
    env.journal.write_text('{"state":"PREPARED","state":"COMPLETE"}')
    with pytest.raises(PromotionIntegrityError, match="Duplicate JSON field"):
        _startup(env)
