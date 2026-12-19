"""TDD coverage for public ESMIS archived NASS Crop Progress reports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aicrops.sources.base import SourceName, SourceRequest, SourceValidationError
from aicrops.sources.esmis_crop_progress import EsmisCropProgressSource

_RELEASE_PAGE = '''<a href="/sites/default/release-files/prog2324.txt">TXT</a>'''
_REPORT_TEXT = (
    "Crop Progress\n\n"
    "Released June 10, 2024, by the National Agricultural Statistics Service\n\n"
    "Corn Condition - Selected States: Week Ending June 9, 2024\n"
    "[These 18 States planted 92% of the 2023 corn acreage]\n"
    "----------------------------------------------------------------------------\n"
    "      State     : Very poor :   Poor    :   Fair    :   Good    : Excellent\n"
    "----------------------------------------------------------------------------\n"
    "Illinois .......:     -           4          22          56          18\n"
    "Iowa ...........:     1           3          20          59          17\n"
    "Minnesota .......:  2           5          24          51          18\n"
    "Nebraska ........:   1           4          21          57          17\n"
    "----------------------------------------------------------------------------\n"
)


def _request() -> SourceRequest:
    return SourceRequest(
        SourceName.CROP_PROGRESS,
        datetime(2024, 6, 10, tzinfo=UTC),
        datetime(2024, 6, 11, tzinfo=UTC),
        {
            "report_date": "2024-06-10",
            "states": ["IA", "IL", "MN", "NE"],
            "metric": "corn_condition_good_excellent_pct",
        },
        4,
    )


def test_esmis_adapter_parses_first_release_good_excellent_with_conservative_availability(
    tmp_path: Path,
) -> None:
    def transport(url: str) -> str:
        return _RELEASE_PAGE if url.endswith("/2024-06-10") else _REPORT_TEXT

    artifact = EsmisCropProgressSource(tmp_path / "cache", transport).fetch(_request())
    payload = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))

    assert artifact.record_count == 4
    assert payload["records"][0] == {
        "availability_time": "2024-06-11T12:00:00+00:00",
        "date": "2024-06-09",
        "release_date": "2024-06-10",
        "revision_status": "first_release",
        "state": "IA",
        "value_pct": 76.0,
    }
    assert metadata["provider"] == "usda_esmis_crop_progress_archived_text"
    assert metadata["availability_policy"] == "conservative_next_utc_day_date_only"
    assert metadata["revision_policy"] == "first_release_archived_report"
    assert artifact.cache_hit is False

    cached = EsmisCropProgressSource(tmp_path / "cache", transport).fetch(_request())
    assert cached.cache_hit is True


def test_esmis_adapter_rejects_invalid_request_or_missing_states(tmp_path: Path) -> None:
    source = EsmisCropProgressSource(tmp_path / "cache", lambda _: _REPORT_TEXT)
    invalid = SourceRequest(
        SourceName.CROP_PROGRESS,
        datetime(2024, 6, 10, tzinfo=UTC),
        datetime(2024, 6, 11, tzinfo=UTC),
        {
            "report_date": "not-a-date",
            "states": ["IA"],
            "metric": "corn_condition_good_excellent_pct",
        },
        1,
    )
    with pytest.raises(SourceValidationError, match="report_date"):
        source.fetch(invalid)

    def missing_state_transport(url: str) -> str:
        return (
            _RELEASE_PAGE
            if url.endswith("/2024-06-10")
            else _REPORT_TEXT.replace("Iowa", "Kansas")
        )

    with pytest.raises(SourceValidationError, match="missing requested"):
        EsmisCropProgressSource(tmp_path / "missing", missing_state_transport).fetch(_request())
