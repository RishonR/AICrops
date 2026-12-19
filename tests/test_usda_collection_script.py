"""Tests for resilient USDA collection orchestration."""

from __future__ import annotations

import json
from pathlib import Path

from aicrops.usda_collection import cached_report_dates


def test_cached_report_dates_recovers_planned_dates_from_prior_summaries(tmp_path: Path) -> None:
    (tmp_path / "collection_2851_2024-01-01_2024-12-31.json").write_text(
        json.dumps(
            {
                "outcomes": [
                    {"date": "2024-01-02", "status": "ok"},
                    {"date": "2024-01-03", "status": "failed"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert [day.isoformat() for day in cached_report_dates(tmp_path, "2851")] == [
        "2024-01-02",
        "2024-01-03",
    ]
