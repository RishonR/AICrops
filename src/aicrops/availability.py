"""Timestamp-aware multimodal feature availability and target ledgers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal, overload

import pandas as pd


class AvailabilityError(ValueError):
    """Raised when source timing, revision, or target contracts are invalid."""


@dataclass(frozen=True)
class AvailabilityRecord:
    """A source observation with publication and usable-availability timestamps."""

    source: str
    observation_time: datetime
    publication_time: datetime
    availability_time: datetime
    revision_status: Literal["first_release", "revised", "fixture"]

    def __post_init__(self) -> None:
        timestamps = (self.observation_time, self.publication_time, self.availability_time)
        if any(value.tzinfo is None for value in timestamps):
            raise AvailabilityError(
                "observation, publication, and availability times must be timezone-aware"
            )
        if self.publication_time < self.observation_time:
            raise AvailabilityError("revision/publication time cannot precede observation time")
        if self.availability_time < self.publication_time:
            raise AvailabilityError("availability time cannot precede publication time")


@overload
def align_available_records(
    records: Sequence[AvailabilityRecord], feature_cutoff: datetime
) -> list[AvailabilityRecord]: ...


@overload
def align_available_records(records: pd.DataFrame, feature_cutoff: datetime) -> pd.DataFrame: ...


def align_available_records(
    records: Sequence[AvailabilityRecord] | pd.DataFrame, feature_cutoff: datetime
) -> list[AvailabilityRecord] | pd.DataFrame:
    """Return only first-release records available at or before a feature cutoff."""
    if feature_cutoff.tzinfo is None:
        raise AvailabilityError("feature_cutoff must be timezone-aware")
    if isinstance(records, pd.DataFrame):
        required = {
            "source", "observation_time", "publication_time", "availability_time", "revision_status"
        }
        missing = required.difference(records.columns)
        if missing:
            raise AvailabilityError(f"availability frame missing columns: {sorted(missing)}")
        parsed = records.copy()
        for column in ("observation_time", "publication_time", "availability_time"):
            parsed[column] = pd.to_datetime(parsed[column], utc=True)
        if (parsed["publication_time"] < parsed["observation_time"]).any():
            raise AvailabilityError("revision/publication time cannot precede observation time")
        if (parsed["availability_time"] < parsed["publication_time"]).any():
            raise AvailabilityError("availability time cannot precede publication time")
        return parsed.loc[
            (parsed["availability_time"] <= pd.Timestamp(feature_cutoff))
            & (parsed["revision_status"] == "first_release")
        ].reset_index(drop=True)
    return [
        record
        for record in records
        if record.availability_time <= feature_cutoff and record.revision_status == "first_release"
    ]


def availability_frame(records: Sequence[AvailabilityRecord]) -> pd.DataFrame:
    """Convert explicit availability records into a portable ledger table."""
    return pd.DataFrame([asdict(record) for record in records])


def build_target_ledger(
    feature_cutoff: datetime, target_start: datetime, target_end: datetime, contract: str
) -> pd.DataFrame:
    """Create a forward-return target ledger with strict post-cutoff timing."""
    if any(value.tzinfo is None for value in (feature_cutoff, target_start, target_end)):
        raise AvailabilityError("target ledger timestamps must be timezone-aware")
    if target_start <= feature_cutoff:
        raise AvailabilityError("target_start must be strictly post-cutoff")
    if target_end <= target_start:
        raise AvailabilityError("target_end must be strictly after target_start")
    if not contract.strip():
        raise AvailabilityError("contract is required")
    return pd.DataFrame(
        [{
            "feature_cutoff": feature_cutoff,
            "target_start": target_start,
            "target_end": target_end,
            "contract": contract,
        }]
    )
