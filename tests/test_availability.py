"""TDD coverage for multimodal availability alignment."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from aicrops.availability import (
    AvailabilityError,
    AvailabilityRecord,
    align_available_records,
    build_target_ledger,
)


def _time(day: int) -> datetime:
    return datetime(2024, 6, day, 12, tzinfo=UTC)


def test_alignment_excludes_future_available_source_records() -> None:
    cutoff = _time(10)
    records = [
        AvailabilityRecord("weather", _time(8), _time(8), _time(9), "first_release"),
        AvailabilityRecord("crop_progress", _time(8), _time(8), _time(11), "first_release"),
    ]
    aligned = align_available_records(records, cutoff)
    assert [record.source for record in aligned] == ["weather"]


def test_alignment_rejects_revision_before_observation() -> None:
    with pytest.raises(AvailabilityError, match="revision"):
        AvailabilityRecord("weather", _time(8), _time(7), _time(9), "first_release")


def test_target_ledger_is_strictly_post_cutoff_and_contains_provenance() -> None:
    ledger = build_target_ledger(
        feature_cutoff=_time(10), target_start=_time(11), target_end=_time(17), contract="ZCZ24"
    )
    assert ledger.loc[0, "target_start"] > ledger.loc[0, "feature_cutoff"]
    assert ledger.loc[0, "contract"] == "ZCZ24"
    with pytest.raises(AvailabilityError, match="post-cutoff"):
        build_target_ledger(_time(10), _time(10), _time(17), "ZCZ24")


def test_alignment_frame_keeps_only_timely_first_release_rows() -> None:
    frame = pd.DataFrame(
        [{"source": "weather", "observation_time": _time(8), "publication_time": _time(8),
          "availability_time": _time(9), "revision_status": "first_release", "value": 20.0},
         {"source": "wasde", "observation_time": _time(8), "publication_time": _time(8),
          "availability_time": _time(11), "revision_status": "first_release", "value": 1.0}]
    )
    result = align_available_records(frame, _time(10))
    assert result["source"].tolist() == ["weather"]
