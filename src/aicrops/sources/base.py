"""Source contracts, deterministic artifact naming, and domain errors."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from time import sleep
from typing import Any, TypeVar


class SourceError(RuntimeError):
    """Base class for recoverable and permanent external-source failures."""


class SourceValidationError(SourceError, ValueError):
    """Raised when a request or source payload violates its public contract."""


Result = TypeVar("Result")


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential-backoff policy for retryable external source failures."""

    max_attempts: int = 3
    initial_delay_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive.")
        if self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds must be non-negative.")


def retry_call(operation: Callable[[], Result], policy: RetryPolicy) -> Result:
    """Run a retryable source operation with bounded exponential backoff."""
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except SourceError:
            if attempt == policy.max_attempts:
                raise
            sleep(policy.initial_delay_seconds * 2 ** (attempt - 1))
    raise AssertionError("retry loop exited without returning or raising")


class SourceName(StrEnum):
    """Domains that must retain independently traceable source artifacts."""

    BOUNDARIES = "boundaries"
    CROP_MASK = "crop_mask"
    SENTINEL = "sentinel"
    WEATHER = "weather"
    FINANCE = "finance"
    CROP_PROGRESS = "crop_progress"
    RELEASE_CALENDAR = "release_calendar"


@dataclass(frozen=True)
class SourceRequest:
    """Bounded, deterministic request for a single source domain."""

    source: SourceName
    start: datetime
    end: datetime
    parameters: Mapping[str, Any]
    max_records: int

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise SourceValidationError("start and end must be timezone-aware.")
        if self.start >= self.end:
            raise SourceValidationError("start must be strictly before end.")
        if self.max_records <= 0:
            raise SourceValidationError("max_records must be positive.")

    def canonical_payload(self) -> dict[str, Any]:
        """Return a JSON-stable request representation used for cache identity."""
        return {
            "source": self.source.value,
            "start": self.start.astimezone(UTC).isoformat(),
            "end": self.end.astimezone(UTC).isoformat(),
            "parameters": dict(self.parameters),
            "max_records": self.max_records,
        }

    @property
    def cache_key(self) -> str:
        """Return a deterministic SHA-256 cache key for this request."""
        encoded = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SourceArtifact:
    """Payload and metadata paths produced by a successful source request."""

    source: SourceName
    artifact_path: Path
    metadata_path: Path
    cache_key: str
    record_count: int
    availability_time: datetime
    cache_hit: bool
