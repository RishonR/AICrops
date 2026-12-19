"""Process-interruption-safe promotion of corrected Phase 4B authority artifacts.

The promotion journal is the transaction coordinator for the result/status file pair.
It is sealed before any canonical file is replaced and is reconciled from file hashes
after every restart. Unknown bytes always stop promotion.

Supported: Python exceptions, process termination and orchestrator restart on a
filesystem providing atomic same-directory replacement. File contents are fsynced
before publication. Windows directory persistence ordering is not guaranteed:
this is NOT an unconditional OS-crash, storage-failure or power-loss guarantee.
Missing evidence after such an event fails closed; never reconstruct provenance
by guessing. Orphan unique .part files are ignored, never adopted or reused.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

JournalState = Literal["PREPARED", "PROMOTING", "COMPLETE"]
RecordState = Literal[
    "PREPARED",
    "ORIGINAL_PRESERVED",
    "CANONICAL_RESULT_PROMOTED",
    "CANONICAL_STATUS_PROMOTED",
    "VALIDATED",
]
FaultHook = Callable[[str], None]
ProgressHook = Callable[[int, int], None]

JOURNAL_SCHEMA_VERSION = 1
SUPERSESSION_SCHEMA_VERSION = 2


class PromotionIntegrityError(RuntimeError):
    """Raised when observed bytes cannot be reconciled without guessing."""


@dataclass(frozen=True)
class PromotionInput:
    """Immutable evidence needed to prepare one supersession mapping."""

    authority_key: str
    original_result_path: Path
    original_result_sha256: str
    original_status_path: Path | None
    corrected_result_path: Path
    corrected_result_sha256: str
    corrected_status_path: Path | None
    corrected_status_sha256: str | None
    crop_support_year: int
    corrected_cdl_path: Path
    corrected_cdl_sha256: str
    corrected_boundary_reference_path: Path
    corrected_boundary_reference_sha256: str
    original_cdl_sha256: str


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _fsync_directory(path: Path) -> None:
    """Fsync a directory where supported; Windows atomic replace is the fallback."""
    flags = getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish JSON atomically after flushing contents; see module durability limits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with source.open("rb") as reader, temporary.open("wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        observed = sha256_file(temporary)
        if observed != expected_sha256:
            raise PromotionIntegrityError(
                f"Promotion copy hash mismatch: source={source} destination={destination} "
                f"expected={expected_sha256} observed={observed}"
            )
        _replace_with_retry(temporary, destination)
        _fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _replace_with_retry(source: Path, destination: Path) -> None:
    for attempt in range(10):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PromotionIntegrityError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError) as error:
        raise PromotionIntegrityError(f"Cannot read JSON {path}: {error}") from error
    if not isinstance(payload, dict):
        raise PromotionIntegrityError(f"Expected a JSON object: {path}")
    return payload


def _observed_hash(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        return "MISSING"
    return sha256_file(path)


def _assert_hash(path: Path, expected: str, label: str) -> None:
    observed = _observed_hash(path)
    if observed != expected:
        raise PromotionIntegrityError(
            f"{label} hash mismatch: path={path} expected={expected} observed={observed}"
        )


def _validate_original_status(
    status_path: Path, expected_result_sha256: str, authority_key: str
) -> None:
    status = _read_json(status_path)
    if status.get("result_sha256") != expected_result_sha256:
        raise PromotionIntegrityError(
            f"Original status/result mismatch for {authority_key}: path={status_path} "
            f"expected_result_sha256={expected_result_sha256} "
            f"observed_result_sha256={status.get('result_sha256')}"
        )


def validate_corrected_source(item: PromotionInput) -> None:
    """Validate hashes plus the frozen scientific successor contract."""
    _assert_hash(item.corrected_result_path, item.corrected_result_sha256, "Corrected result")
    result = _read_json(item.corrected_result_path)
    reasons: list[str] = []
    if result.get("authority_key") != item.authority_key:
        reasons.append(f"authority_key={result.get('authority_key')!r}")
    if result.get("status") != "PASS":
        reasons.append(f"status={result.get('status')!r}")
    if result.get("mismatch_count") != 0:
        reasons.append(f"mismatch_count={result.get('mismatch_count')!r}")
    candidate = result.get("candidate_weekly_row")
    if not isinstance(candidate, dict):
        reasons.append("candidate_weekly_row missing")
    elif candidate.get("crop_support_year") != item.crop_support_year:
        reasons.append(f"crop_support_year={candidate.get('crop_support_year')!r}")
    crop_year_text = item.authority_key.split("|", 1)[1][:4]
    try:
        crop_year = int(crop_year_text)
    except ValueError:
        reasons.append(f"invalid authority crop year={crop_year_text!r}")
    else:
        if item.crop_support_year != crop_year - 1:
            reasons.append(
                f"non-causal crop support: crop_year={crop_year} "
                f"support_year={item.crop_support_year}"
            )
    if result.get("cdl_sha256") != item.corrected_cdl_sha256:
        reasons.append("cdl_sha256")
    if result.get("boundary_reference_sha256") != item.corrected_boundary_reference_sha256:
        reasons.append("boundary_reference_sha256")
    _assert_hash(item.corrected_cdl_path, item.corrected_cdl_sha256, "Corrected causal CDL")
    _assert_hash(
        item.corrected_boundary_reference_path,
        item.corrected_boundary_reference_sha256,
        "Corrected boundary reference",
    )

    if item.corrected_status_path is None or item.corrected_status_sha256 is None:
        reasons.append("corrected status missing from promotion input")
    else:
        _assert_hash(item.corrected_status_path, item.corrected_status_sha256, "Corrected status")
        status = _read_json(item.corrected_status_path)
        if status.get("status") != "PASS":
            reasons.append(f"status file status={status.get('status')!r}")
        if status.get("mismatch_count") != 0:
            reasons.append(f"status file mismatch_count={status.get('mismatch_count')!r}")
        if status.get("result_sha256") != item.corrected_result_sha256:
            reasons.append("status file result_sha256")
        status_key = status.get("authority_key")
        if status_key is not None and status_key != item.authority_key:
            reasons.append(f"status file authority_key={status_key!r}")
    if reasons:
        raise PromotionIntegrityError(
            f"Corrected successor validation failed for {item.authority_key}: {reasons}"
        )


def _backup_paths(
    root: Path, item: PromotionInput, original_status_sha256: str | None
) -> tuple[Path, Path | None]:
    state, window = item.authority_key.split("|", 1)
    directory = root / "quarantined_originals" / state.lower().replace(" ", "_")
    result = directory / f"{window}.{item.original_result_sha256}.json"
    status = (
        directory / f"{window}_status.{original_status_sha256}.json"
        if item.original_status_path is not None and original_status_sha256 is not None
        else None
    )
    return result, status


def _record_from_input(root: Path, item: PromotionInput) -> dict[str, Any]:
    _assert_hash(item.original_result_path, item.original_result_sha256, "Original result")
    original_status_sha256 = None
    if item.original_status_path is not None:
        if not item.original_status_path.is_file():
            raise PromotionIntegrityError(f"Original status missing: {item.original_status_path}")
        _validate_original_status(
            item.original_status_path, item.original_result_sha256, item.authority_key
        )
        original_status_sha256 = sha256_file(item.original_status_path)
    validate_corrected_source(item)
    backup_result, backup_status = _backup_paths(root, item, original_status_sha256)
    return {
        "authority_key": item.authority_key,
        "original_result_path": str(item.original_result_path),
        "original_result_sha256": item.original_result_sha256,
        "original_status_path": str(item.original_status_path)
        if item.original_status_path
        else None,
        "original_status_sha256": original_status_sha256,
        "quarantined_original_result_path": str(backup_result),
        "quarantined_original_status_path": str(backup_status) if backup_status else None,
        "corrected_result_path": str(item.corrected_result_path),
        "corrected_result_sha256": item.corrected_result_sha256,
        "corrected_status_path": str(item.corrected_status_path)
        if item.corrected_status_path
        else None,
        "corrected_status_sha256": item.corrected_status_sha256,
        "destination_result_path": str(item.original_result_path),
        "destination_status_path": str(item.original_status_path)
        if item.original_status_path
        else None,
        "crop_support_year": item.crop_support_year,
        "corrected_cdl_path": str(item.corrected_cdl_path),
        "original_cdl_sha256": item.original_cdl_sha256,
        "corrected_cdl_sha256": item.corrected_cdl_sha256,
        "corrected_boundary_reference_path": str(item.corrected_boundary_reference_path),
        "corrected_boundary_reference_sha256": item.corrected_boundary_reference_sha256,
        "correction_reason": "INPUT_AUTHORITY_MISMATCH; frozen crop year Y -> CDL Y-1",
        "state": "PREPARED",
        "promoted_utc": None,
    }


def _input_identity(item: PromotionInput) -> dict[str, Any]:
    payload = asdict(item)
    return {key: str(value) if isinstance(value, Path) else value for key, value in payload.items()}


def _journal_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "authority_key": record["authority_key"],
        "original_result_path": record["original_result_path"],
        "original_result_sha256": record["original_result_sha256"],
        "original_status_path": record["original_status_path"],
        "corrected_result_path": record["corrected_result_path"],
        "corrected_result_sha256": record["corrected_result_sha256"],
        "corrected_status_path": record["corrected_status_path"],
        "corrected_status_sha256": record["corrected_status_sha256"],
        "crop_support_year": record["crop_support_year"],
        "corrected_cdl_path": record["corrected_cdl_path"],
        "corrected_cdl_sha256": record["corrected_cdl_sha256"],
        "corrected_boundary_reference_path": record["corrected_boundary_reference_path"],
        "corrected_boundary_reference_sha256": record["corrected_boundary_reference_sha256"],
        "original_cdl_sha256": record["original_cdl_sha256"],
    }


def _validate_journal_record_structure(record: Mapping[str, Any]) -> None:
    key = record.get("authority_key")
    required_paths = (
        "original_result_path",
        "original_status_path",
        "quarantined_original_result_path",
        "quarantined_original_status_path",
        "corrected_result_path",
        "corrected_status_path",
        "destination_result_path",
        "destination_status_path",
        "corrected_cdl_path",
        "corrected_boundary_reference_path",
    )
    if not isinstance(key, str) or not key or any(not record.get(name) for name in required_paths):
        raise PromotionIntegrityError(f"Promotion journal record paths are incomplete: {key}")
    if record.get("destination_result_path") != record.get("original_result_path") or record.get(
        "destination_status_path"
    ) != record.get("original_status_path"):
        raise PromotionIntegrityError(f"Promotion journal destination mismatch: {key}")
    valid_states = {
        "PREPARED",
        "ORIGINAL_PRESERVED",
        "CANONICAL_RESULT_PROMOTED",
        "CANONICAL_STATUS_PROMOTED",
        "VALIDATED",
    }
    if record.get("state") not in valid_states:
        raise PromotionIntegrityError(f"Promotion journal record state is invalid: {key}")
    hash_fields = (
        "original_result_sha256",
        "original_status_sha256",
        "corrected_result_sha256",
        "corrected_status_sha256",
        "original_cdl_sha256",
        "corrected_cdl_sha256",
        "corrected_boundary_reference_sha256",
    )
    for name in hash_fields:
        value = record.get(name)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise PromotionIntegrityError(f"Promotion journal {name} is invalid: {key}")


@contextmanager
def promotion_lock(root: Path) -> Iterator[None]:
    """Kernel-held exclusive writer lock, automatically released on process death.

    The persistent lock file is never removed or treated as proof of ownership.
    No PID/age based stale-lock breaking is used. Unrelated watchdogs are unaffected.
    """
    root.mkdir(parents=True, exist_ok=True)
    with (root / "promotion.lock").open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise PromotionIntegrityError("Exclusive promotion lock unavailable") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _normalized(path: Path) -> str:
    return os.path.normcase(str(path.resolve())).casefold()


def _record_input(record: Mapping[str, Any]) -> PromotionInput:
    identity = _journal_identity(record)
    for name in identity:
        if name.endswith("_path") and identity[name] is not None:
            identity[name] = Path(identity[name])
    return PromotionInput(**identity)


def _validate_paths(records: Sequence[Mapping[str, Any]], root: Path) -> None:
    quarantine = (root / "quarantined_originals").resolve()
    if not quarantine.is_relative_to(root.resolve()):
        raise PromotionIntegrityError("Quarantine root escapes authorized root")
    occupied: list[Path] = []
    for record in records:
        item = _record_input(record)
        expected = _backup_paths(root, item, record["original_status_sha256"])
        actual = (
            Path(record["quarantined_original_result_path"]),
            Path(record["quarantined_original_status_path"]),
        )
        for path, target in zip(actual, expected, strict=True):
            if (
                target is None
                or not path.is_absolute()
                or _normalized(path) != _normalized(target)
                or not path.resolve().is_relative_to(quarantine)
            ):
                raise PromotionIntegrityError("Invalid hash-addressed quarantine path")
        # Protect every pair across the entire universe, including hard links and
        # Windows case, junction, symlink and relative-component aliases.
        paths = [
            item.original_result_path,
            item.original_status_path,
            item.corrected_result_path,
            item.corrected_status_path,
            *actual,
        ]
        for artifact in paths:
            if artifact is None or not artifact.is_absolute():
                raise PromotionIntegrityError("Promotion paths must be absolute")
            for other in occupied:
                if _normalized(artifact) == _normalized(other) or (
                    artifact.exists() and other.exists() and artifact.samefile(other)
                ):
                    raise PromotionIntegrityError("Unsafe promotion path alias")
            occupied.append(artifact)


def _validate_journal_header(
    journal: Mapping[str, Any],
    *,
    count: int,
    code_sha: str,
    quarantine_manifest_sha256: str,
    root: Path,
) -> None:
    records = journal.get("records")
    if (
        journal.get("schema_version") != JOURNAL_SCHEMA_VERSION
        or journal.get("code_sha") != code_sha
        or journal.get("quarantine_manifest_sha256") != quarantine_manifest_sha256
        or journal.get("state") not in {"PREPARED", "PROMOTING", "COMPLETE"}
        or not isinstance(records, list)
        or journal.get("expected_mapping_count") != count
        or len(records) != count
        or count == 0
    ):
        raise PromotionIntegrityError("Promotion journal header or mapping count is invalid")
    for record in records:
        if not isinstance(record, dict):
            raise PromotionIntegrityError("Invalid journal record")
        _validate_journal_record_structure(record)
    keys = [record["authority_key"] for record in records]
    if len(set(keys)) != count:
        raise PromotionIntegrityError("Promotion journal contains duplicate authority keys")
    _validate_paths(records, root)


def _validate_journal(
    journal: Mapping[str, Any],
    *,
    inputs: Sequence[PromotionInput],
    root: Path,
    code_sha: str,
    quarantine_manifest_sha256: str,
) -> None:
    _validate_journal_header(
        journal,
        count=len(inputs),
        code_sha=code_sha,
        quarantine_manifest_sha256=quarantine_manifest_sha256,
        root=root,
    )
    records = journal["records"]
    expected = [
        _input_identity(item) for item in sorted(inputs, key=lambda value: value.authority_key)
    ]
    observed = [_journal_identity(record) for record in records]
    if observed != expected:
        raise PromotionIntegrityError(
            "Promotion journal does not match the expected supersession universe"
        )
    keys = [str(record.get("authority_key")) for record in records]
    if len(keys) != len(set(keys)):
        raise PromotionIntegrityError("Promotion journal contains duplicate authority keys")
    for record in records:
        _validate_journal_record_structure(record)


def prepare_promotion_journal(
    *,
    inputs: Sequence[PromotionInput],
    root: Path,
    journal_path: Path,
    code_sha: str,
    quarantine_manifest_path: Path,
    quarantine_manifest_sha256: str,
) -> dict[str, Any]:
    """Create or validate the complete journal before any canonical replacement."""
    _assert_hash(quarantine_manifest_path, quarantine_manifest_sha256, "Quarantine manifest")
    ordered = sorted(inputs, key=lambda item: item.authority_key)
    if not ordered or len({item.authority_key for item in ordered}) != len(ordered):
        raise PromotionIntegrityError(
            "Promotion inputs must be non-empty with unique authority keys"
        )
    if journal_path.exists():
        journal = _read_json(journal_path)
        _validate_journal(
            journal,
            inputs=ordered,
            root=root,
            code_sha=code_sha,
            quarantine_manifest_sha256=quarantine_manifest_sha256,
        )
        for item in ordered:
            validate_corrected_source(item)
        return journal

    records = [_record_from_input(root, item) for item in ordered]
    journal = {
        "schema_version": JOURNAL_SCHEMA_VERSION,
        "state": "PREPARED",
        "code_sha": code_sha,
        "quarantine_manifest_path": str(quarantine_manifest_path),
        "quarantine_manifest_sha256": quarantine_manifest_sha256,
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "expected_mapping_count": len(records),
        "records": records,
    }
    _validate_journal(
        journal,
        inputs=ordered,
        root=root,
        code_sha=code_sha,
        quarantine_manifest_sha256=quarantine_manifest_sha256,
    )
    atomic_write_json(journal_path, journal)
    return _read_json(journal_path)


def _persist_journal(path: Path, journal: dict[str, Any]) -> None:
    journal["updated_utc"] = utc_now()
    atomic_write_json(path, journal)


def _paths(record: Mapping[str, Any]) -> dict[str, Path | None]:
    def convert(name: str) -> Path | None:
        value = record.get(name)
        return Path(str(value)) if value else None

    return {
        "old_result": convert("destination_result_path"),
        "old_status": convert("destination_status_path"),
        "backup_result": convert("quarantined_original_result_path"),
        "backup_status": convert("quarantined_original_status_path"),
        "new_result": convert("corrected_result_path"),
        "new_status": convert("corrected_status_path"),
    }


def _unexpected(
    record: Mapping[str, Any], label: str, path: Path | None, observed: str | None
) -> None:
    old = record.get(f"original_{label}_sha256")
    new = record.get(f"corrected_{label}_sha256")
    raise PromotionIntegrityError(
        f"Unexpected canonical {label} state for {record['authority_key']}: path={path} "
        f"expected_old={old} expected_corrected={new} observed={observed}"
    )


def _reconcile_record(record: dict[str, Any]) -> RecordState:
    paths = _paths(record)
    result_path = paths["old_result"]
    status_path = paths["old_status"]
    if result_path is None:
        raise PromotionIntegrityError(f"Missing destination result path: {record['authority_key']}")
    result_hash = _observed_hash(result_path)
    status_hash = _observed_hash(status_path)
    old_result = record["original_result_sha256"]
    new_result = record["corrected_result_sha256"]
    old_status = record["original_status_sha256"]
    new_status = record["corrected_status_sha256"]

    backup_result_hash = _observed_hash(paths["backup_result"])
    backup_status_hash = _observed_hash(paths["backup_status"])
    if backup_result_hash not in {"MISSING", old_result}:
        raise PromotionIntegrityError(
            f"Conflicting quarantine result for {record['authority_key']}: "
            f"path={paths['backup_result']} expected={old_result} observed={backup_result_hash}"
        )
    if backup_status_hash not in {None, "MISSING", old_status}:
        raise PromotionIntegrityError(
            f"Conflicting quarantine status for {record['authority_key']}: "
            f"path={paths['backup_status']} expected={old_status} observed={backup_status_hash}"
        )

    result_is_old = result_hash == old_result
    result_is_new = result_hash == new_result
    status_is_old = status_hash == old_status
    status_is_new = status_hash == new_status
    backup_complete = backup_result_hash == old_result and (
        paths["backup_status"] is None or backup_status_hash == old_status
    )

    if not result_is_old and not result_is_new:
        _unexpected(record, "result", result_path, result_hash)
    if not status_is_old and not status_is_new:
        _unexpected(record, "status", status_path, status_hash)
    if result_is_old and status_is_new and not result_is_new:
        raise PromotionIntegrityError(
            f"Unexpected generation order for {record['authority_key']}: "
            "corrected status with old result"
        )
    if (result_is_new or status_is_new) and not backup_complete:
        raise PromotionIntegrityError(
            f"Canonical successor exists without verified original backup for "
            f"{record['authority_key']}"
        )
    if result_is_new and status_is_new and backup_complete:
        return "CANONICAL_STATUS_PROMOTED"
    if result_is_new and status_is_old and backup_complete:
        return "CANONICAL_RESULT_PROMOTED"
    if result_is_old and status_is_old and backup_complete:
        return "ORIGINAL_PRESERVED"
    return "PREPARED"


def _set_record_state(
    journal_path: Path, journal: dict[str, Any], record: dict[str, Any], state: RecordState
) -> None:
    if record.get("state") != state:
        record["state"] = state
        _persist_journal(journal_path, journal)


def _preserve_originals(record: dict[str, Any]) -> None:
    paths = _paths(record)
    pairs = (
        (
            paths["old_result"],
            paths["backup_result"],
            str(record["original_result_sha256"]),
            "result",
        ),
        (
            paths["old_status"],
            paths["backup_status"],
            record.get("original_status_sha256"),
            "status",
        ),
    )
    for source, backup, expected, label in pairs:
        if source is None or backup is None or expected is None:
            continue
        if backup.exists():
            _assert_hash(backup, str(expected), f"Quarantined original {label}")
            continue
        _assert_hash(source, str(expected), f"Canonical original {label}")
        _atomic_copy(source, backup, str(expected))
        _assert_hash(backup, str(expected), f"Quarantined original {label}")


def _validate_canonical_successor(record: Mapping[str, Any]) -> None:
    paths = _paths(record)
    result_path = paths["old_result"]
    status_path = paths["old_status"]
    if result_path is None or status_path is None:
        raise PromotionIntegrityError(f"Canonical pair incomplete: {record['authority_key']}")
    _assert_hash(result_path, str(record["corrected_result_sha256"]), "Canonical result")
    _assert_hash(status_path, str(record["corrected_status_sha256"]), "Canonical status")
    item = PromotionInput(
        authority_key=str(record["authority_key"]),
        original_result_path=result_path,
        original_result_sha256=str(record["original_result_sha256"]),
        original_status_path=status_path,
        corrected_result_path=result_path,
        corrected_result_sha256=str(record["corrected_result_sha256"]),
        corrected_status_path=status_path,
        corrected_status_sha256=str(record["corrected_status_sha256"]),
        crop_support_year=int(record["crop_support_year"]),
        corrected_cdl_path=Path(str(record["corrected_cdl_path"])),
        corrected_cdl_sha256=str(record["corrected_cdl_sha256"]),
        corrected_boundary_reference_path=Path(str(record["corrected_boundary_reference_path"])),
        corrected_boundary_reference_sha256=str(record["corrected_boundary_reference_sha256"]),
        original_cdl_sha256=str(record["original_cdl_sha256"]),
    )
    validate_corrected_source(item)


def _manifest_record(record: Mapping[str, Any], code_sha: str) -> dict[str, Any]:
    return {
        "authority_key": record["authority_key"],
        "old_output": record["original_result_path"],
        "old_sha256": record["original_result_sha256"],
        "old_status": record["original_status_path"],
        "old_status_sha256": record["original_status_sha256"],
        "preserved_old_output": record["quarantined_original_result_path"],
        "preserved_old_status": record["quarantined_original_status_path"],
        "new_source": record["corrected_result_path"],
        "new_source_status": record["corrected_status_path"],
        "new_output": record["destination_result_path"],
        "new_sha256": record["corrected_result_sha256"],
        "new_status": record["destination_status_path"],
        "new_status_sha256": record["corrected_status_sha256"],
        "correction_reason": record["correction_reason"],
        "old_cdl_sha256": record["original_cdl_sha256"],
        "new_cdl_sha256": record["corrected_cdl_sha256"],
        "new_cdl_path": record["corrected_cdl_path"],
        "boundary_reference_path": record["corrected_boundary_reference_path"],
        "boundary_reference_sha256": record["corrected_boundary_reference_sha256"],
        "crop_support_year": record["crop_support_year"],
        "code_sha": code_sha,
        "promoted_utc": record["promoted_utc"],
    }


def _validate_final_manifest(
    manifest: Mapping[str, Any], journal: Mapping[str, Any], code_sha: str
) -> None:
    records = journal["records"]
    expected = [_manifest_record(record, code_sha) for record in records]
    if (
        manifest.get("schema_version") != SUPERSESSION_SCHEMA_VERSION
        or manifest.get("status") != "PASS"
        or manifest.get("code_sha") != code_sha
        or manifest.get("source_quarantine_sha256") != journal["quarantine_manifest_sha256"]
        or manifest.get("promoted_count") != journal["expected_mapping_count"]
        or manifest.get("records") != expected
    ):
        raise PromotionIntegrityError("Final supersession manifest is incomplete or inconsistent")


def validate_startup_universe(
    *,
    original_records: Sequence[Mapping[str, Any]],
    journal_path: Path,
    code_sha: str,
    quarantine_manifest_sha256: str,
    corrected_paths: Mapping[str, Path] | None = None,
) -> None:
    """Accept only all-old state or hashes recognized by a valid sealed journal."""
    if not journal_path.exists():
        for record in original_records:
            path = Path(str(record["path"]))
            _assert_hash(
                path, str(record["sha256"]), f"Original canonical {record['authority_key']}"
            )
            status_path = path.with_name(f"{path.stem}_status.json")
            _validate_original_status(
                status_path, str(record["sha256"]), str(record["authority_key"])
            )
        return
    journal = _read_json(journal_path)
    _validate_journal_header(
        journal,
        count=len(original_records),
        code_sha=code_sha,
        quarantine_manifest_sha256=quarantine_manifest_sha256,
        root=journal_path.parent,
    )
    journal_records = journal["records"]
    originals_by_key = {str(record["authority_key"]): record for record in original_records}
    if len(originals_by_key) != len(original_records) or set(originals_by_key) != {
        str(record["authority_key"]) for record in journal_records
    }:
        raise PromotionIntegrityError(
            "Promotion journal authority universe differs from quarantine"
        )
    for record in journal_records:
        original = originals_by_key[str(record["authority_key"])]
        if (
            record.get("original_result_path") != str(Path(str(original["path"])))
            or record.get("original_result_sha256") != original["sha256"]
        ):
            raise PromotionIntegrityError(
                f"Promotion journal original evidence mismatch: {record['authority_key']}"
            )
        expected_status = Path(str(original["path"]))
        expected_status = expected_status.with_name(f"{expected_status.stem}_status.json")
        if record["original_status_path"] != str(expected_status):
            raise PromotionIntegrityError("Original status mapping mismatch")
        if (
            original.get("actual_cdl_sha256") is not None
            and record["original_cdl_sha256"] != original["actual_cdl_sha256"]
        ):
            raise PromotionIntegrityError("Original CDL mapping mismatch")
        if corrected_paths is not None:
            expected_source = corrected_paths.get(str(record["authority_key"]))
            if (
                expected_source is None
                or _normalized(Path(record["corrected_result_path"]))
                != _normalized(expected_source)
                or _normalized(Path(record["corrected_status_path"]))
                != _normalized(expected_source.with_name(f"{expected_source.stem}_status.json"))
            ):
                raise PromotionIntegrityError("Corrected staging mapping mismatch")
        validate_corrected_source(_record_input(record))
        _reconcile_record(record)


def promote_crash_safe(
    *,
    inputs: Sequence[PromotionInput],
    root: Path,
    journal_path: Path,
    final_manifest_path: Path,
    code_sha: str,
    quarantine_manifest_path: Path,
    quarantine_manifest_sha256: str,
    fault_hook: FaultHook | None = None,
    progress_hook: ProgressHook | None = None,
) -> dict[str, Any]:
    """Serialize the entire promotion transaction with a kernel-owned lock."""
    with promotion_lock(root):
        return _promote_locked(
            inputs=inputs,
            root=root,
            journal_path=journal_path,
            final_manifest_path=final_manifest_path,
            code_sha=code_sha,
            quarantine_manifest_path=quarantine_manifest_path,
            quarantine_manifest_sha256=quarantine_manifest_sha256,
            fault_hook=fault_hook,
            progress_hook=progress_hook,
        )


def _promote_locked(
    *,
    inputs: Sequence[PromotionInput],
    root: Path,
    journal_path: Path,
    final_manifest_path: Path,
    code_sha: str,
    quarantine_manifest_path: Path,
    quarantine_manifest_sha256: str,
    fault_hook: FaultHook | None,
    progress_hook: ProgressHook | None,
) -> dict[str, Any]:
    """Prepare, reconcile, and idempotently complete a promotion transaction."""
    hook = fault_hook or (lambda _event: None)
    journal = prepare_promotion_journal(
        inputs=inputs,
        root=root,
        journal_path=journal_path,
        code_sha=code_sha,
        quarantine_manifest_path=quarantine_manifest_path,
        quarantine_manifest_sha256=quarantine_manifest_sha256,
    )
    if journal["state"] == "COMPLETE":
        manifest = _read_json(final_manifest_path)
        _validate_final_manifest(manifest, journal, code_sha)
        for record in journal["records"]:
            if _reconcile_record(record) != "CANONICAL_STATUS_PROMOTED":
                raise PromotionIntegrityError(
                    f"Completed promotion canonical bytes changed: {record['authority_key']}"
                )
            _validate_canonical_successor(record)
        return {
            "path": str(final_manifest_path),
            "sha256": sha256_file(final_manifest_path),
            "count": journal["expected_mapping_count"],
        }

    hook("after_journal_prepared")
    if journal["state"] == "PREPARED":
        journal["state"] = "PROMOTING"
        _persist_journal(journal_path, journal)

    total = int(journal["expected_mapping_count"])
    for index, record in enumerate(journal["records"], start=1):
        state = _reconcile_record(record)
        _set_record_state(journal_path, journal, record, state)
        paths = _paths(record)
        if state == "PREPARED":
            _preserve_originals(record)
            hook(f"after_originals_copied_before_journal:{record['authority_key']}")
            _set_record_state(journal_path, journal, record, "ORIGINAL_PRESERVED")
            hook(f"after_original_preserved:{record['authority_key']}")
            state = "ORIGINAL_PRESERVED"
        if state == "ORIGINAL_PRESERVED":
            new_result = paths["new_result"]
            old_result = paths["old_result"]
            if new_result is None or old_result is None:
                raise PromotionIntegrityError(f"Result path missing: {record['authority_key']}")
            _assert_hash(
                new_result, str(record["corrected_result_sha256"]), "Corrected staging result"
            )
            _atomic_copy(new_result, old_result, str(record["corrected_result_sha256"]))
            _set_record_state(journal_path, journal, record, "CANONICAL_RESULT_PROMOTED")
            hook(f"after_result_promoted:{record['authority_key']}")
            state = "CANONICAL_RESULT_PROMOTED"
        if state == "CANONICAL_RESULT_PROMOTED":
            new_status = paths["new_status"]
            old_status = paths["old_status"]
            if new_status is None or old_status is None:
                raise PromotionIntegrityError(f"Status path missing: {record['authority_key']}")
            _assert_hash(
                new_status, str(record["corrected_status_sha256"]), "Corrected staging status"
            )
            _atomic_copy(new_status, old_status, str(record["corrected_status_sha256"]))
            hook(f"after_status_replaced_before_journal:{record['authority_key']}")
            _set_record_state(journal_path, journal, record, "CANONICAL_STATUS_PROMOTED")
            hook(f"after_status_promoted:{record['authority_key']}")
            state = "CANONICAL_STATUS_PROMOTED"
        if state == "CANONICAL_STATUS_PROMOTED":
            _validate_canonical_successor(record)
            record["promoted_utc"] = record.get("promoted_utc") or utc_now()
            _set_record_state(journal_path, journal, record, "VALIDATED")
            hook(f"after_record_validated:{record['authority_key']}")
        if progress_hook is not None:
            progress_hook(index, total)

    if any(record.get("state") != "VALIDATED" for record in journal["records"]):
        raise PromotionIntegrityError("Not every expected promotion mapping validated")
    for record in journal["records"]:
        if _reconcile_record(record) != "CANONICAL_STATUS_PROMOTED":
            raise PromotionIntegrityError("Final canonical/backup verification failed")
        _validate_canonical_successor(record)
    packet: dict[str, Any] = {
        "schema_version": SUPERSESSION_SCHEMA_VERSION,
        "status": "PASS",
        "code_sha": code_sha,
        "source_quarantine_manifest": journal["quarantine_manifest_path"],
        "source_quarantine_sha256": journal["quarantine_manifest_sha256"],
        "promoted_count": total,
        "records": [_manifest_record(record, code_sha) for record in journal["records"]],
        "created_utc": utc_now(),
    }
    if final_manifest_path.exists():
        _validate_final_manifest(_read_json(final_manifest_path), journal, code_sha)
    else:
        atomic_write_json(final_manifest_path, packet)
    _validate_final_manifest(_read_json(final_manifest_path), journal, code_sha)
    hook("after_final_manifest_written")
    for record in journal["records"]:
        if _reconcile_record(record) != "CANONICAL_STATUS_PROMOTED":
            raise PromotionIntegrityError("Historical backups changed before COMPLETE")
    journal["state"] = "COMPLETE"
    _persist_journal(journal_path, journal)
    sealed = _read_json(journal_path)
    _validate_final_manifest(_read_json(final_manifest_path), sealed, code_sha)
    if sealed.get("state") != "COMPLETE" or len(sealed["records"]) != total:
        raise PromotionIntegrityError("Completed journal failed durable re-read validation")
    return {
        "path": str(final_manifest_path),
        "sha256": sha256_file(final_manifest_path),
        "count": total,
    }
