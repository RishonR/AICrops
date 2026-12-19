"""Resumable execution contracts for generalized local Phase 4B production."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aicrops.phase4b_local import _pid_is_alive

SUPPORTED_STATES = (
    "Iowa",
    "Illinois",
    "Nebraska",
    "Minnesota",
    "Indiana",
    "South Dakota",
    "Kansas",
    "Ohio",
    "Wisconsin",
    "Missouri",
)
SUPPORTED_YEARS = tuple(range(2017, 2026))
REPOSITORY_ROOT = Path(
    os.environ.get("AICROPS_PHASE4B_RUNTIME_ROOT", Path(__file__).resolve().parents[2])
).resolve()


class ProductionContractError(RuntimeError):
    """Raised when generalized production cannot safely proceed."""


@dataclass(frozen=True)
class FailureDisposition:
    """Operational classification used for retries and systemic circuit breaking."""

    category: str
    transient: bool
    fingerprint: str


def classify_unit_failure(
    status: dict[str, Any] | None, *, returncode: int
) -> FailureDisposition:
    """Classify a failed unit from its preserved deepest child exception."""
    status = status or {}
    details = status.get("failure_details")
    details = details if isinstance(details, dict) else {}
    error_type = str(details.get("child_error_type") or status.get("error_type") or "UnknownError")
    error_message = str(details.get("child_error") or status.get("error") or f"exit {returncode}")
    if error_type in {
        "TransientSourceError",
        "Timeout",
        "TimeoutError",
        "ConnectionError",
        "ChunkedEncodingError",
    }:
        normalized = error_message.split(" for ", 1)[0]
        return FailureDisposition(
            "transient_source", True, f"{error_type}:{normalized}"
        )
    if error_type == "DiskBudgetError" or error_type == "PermissionError":
        return FailureDisposition(
            "systemic_deterministic", False, f"{error_type}:{error_message}"
        )
    if error_type == "ProtectedSourceAuthorizationError":
        return FailureDisposition(
            "authorization_source", True, f"{error_type}:authorization"
        )
    if "401" in error_message or "Unauthorized" in error_message:
        return FailureDisposition(
            "authorization_source", True, f"{error_type}:authorization"
        )
    if any(token in error_message for token in ("mismatch", "authority", "validation")):
        return FailureDisposition(
            "scientific_deterministic", False, f"{error_type}:{error_message}"
        )
    return FailureDisposition(
        "unknown_deterministic", False, f"{error_type}:{error_message}"
    )


@dataclass(frozen=True, order=True)
class ProductionUnit:
    """One independently checkpointed state-year production unit."""

    state: str
    crop_year: int

    def __post_init__(self) -> None:
        if self.state not in SUPPORTED_STATES or self.crop_year not in SUPPORTED_YEARS:
            raise ValueError("Unsupported Phase 4B production unit")

    @property
    def key(self) -> str:
        return f"{self.state.lower().replace(' ', '_')}_{self.crop_year}"


def production_units() -> tuple[ProductionUnit, ...]:
    """Return the frozen 90-unit production matrix in deterministic order."""
    return tuple(
        ProductionUnit(state, crop_year)
        for state in SUPPORTED_STATES
        for crop_year in SUPPORTED_YEARS
    )


def production_schedule() -> tuple[ProductionUnit, ...]:
    """Order units year-first to maximize cross-state physical-scene cache reuse."""
    return tuple(
        ProductionUnit(state, crop_year)
        for crop_year in SUPPORTED_YEARS
        for state in SUPPORTED_STATES
    )


def boundary_reference_path(state: str) -> Path:
    """Select Iowa's reconciled reference or an authorized portable state reference."""
    if state not in SUPPORTED_STATES:
        raise ValueError(f"Unsupported Phase 4B state: {state}")
    if state == "Iowa":
        return REPOSITORY_ROOT / "data/raw/phase4b_fast/iowa_epsg5070_boundary_weights.json"
    slug = state.lower().replace(" ", "_")
    return (
        REPOSITORY_ROOT
        / "data/raw/phase4b_fast/portable_boundary_references"
        / f"{slug}_epsg5070_portable_weights.json"
    )


def sha256_file(path: Path) -> str:
    """Hash exact persisted bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_valid(path: Path, unit: ProductionUnit) -> bool:
    """Validate one completed-unit checkpoint and every declared output."""
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != 2
        or payload.get("status") != "PASS"
        or payload.get("unit_key") != unit.key
    ):
        return False
    outputs = payload.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        return False
    if (
        payload.get("expected_windows") != len(outputs)
        or payload.get("completed_windows") != len(outputs)
    ):
        return False
    if unit.state == "Iowa" and unit.crop_year != 2020:
        from aicrops.phase4b_input_authority import is_superseded_iowa_result

        for row in outputs:
            try:
                weekly = json.loads(Path(row["path"]).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(weekly, dict) or is_superseded_iowa_result(weekly):
                return False
    return all(
        Path(row["path"]).is_file()
        and sha256_file(Path(row["path"])) == row["sha256"]
        for row in outputs
    )


def acquire_unit_lock(path: Path) -> int:
    """Acquire an exclusive unit lock; reclaim only a demonstrably stale PID."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        try:
            payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            pid = int(payload["pid"])
        except (OSError, SystemError, ValueError, KeyError, json.JSONDecodeError):
            path.unlink(missing_ok=True)
            return acquire_unit_lock(path)
        if not _pid_is_alive(pid):
            path.unlink(missing_ok=True)
            return acquire_unit_lock(path)
        raise ProductionContractError(f"Production unit already active under PID {pid}") from error
    os.write(descriptor, json.dumps({"pid": os.getpid()}).encode())
    os.close(descriptor)
    return os.getpid()
