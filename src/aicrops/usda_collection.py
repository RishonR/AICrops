"""Reusable helpers for resilient USDA collection orchestration."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path


def cached_report_dates(cache_root: Path, slug: str) -> list[date]:
    """Recover the complete planned date index from prior collection summaries."""
    dates: set[date] = set()
    for path in cache_root.glob(f"collection_{slug}_*.json"):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        outcomes = document.get("outcomes") if isinstance(document, dict) else None
        if not isinstance(outcomes, list):
            continue
        for outcome in outcomes:
            value = outcome.get("date") if isinstance(outcome, dict) else None
            if not isinstance(value, str):
                continue
            try:
                dates.add(datetime.strptime(value, "%Y-%m-%d").date())
            except ValueError:
                continue
    return sorted(dates)
