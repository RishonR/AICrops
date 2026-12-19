"""Collect direct USDA-reported Corn futures settlements from one MARS report family."""

from __future__ import annotations

import argparse
import base64
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from aicrops.environment import load_provider_environment
from aicrops.sources import MyMarketNewsFuturesSettlementSource, SourceName, SourceRequest
from aicrops.usda_collection import cached_report_dates

_DATE_INDEX_URL = "https://marsapi.ams.usda.gov/services/v3.1/reports/{slug}/reportDates"


def main() -> None:
    """Collect a bounded date range, preserving cache artifacts for every report date."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", required=True)
    parser.add_argument("--start", required=True, type=_date)
    parser.add_argument("--end", required=True, type=_date)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--delay-seconds", type=float, default=0.25)
    args = parser.parse_args()
    if args.end < args.start or args.delay_seconds < 0:
        raise ValueError("invalid date range or delay")
    environment = load_provider_environment()
    key = environment.get("USDA_MARS_API_KEY", "")
    if not key:
        raise RuntimeError("USDA_MARS_API_KEY is not configured locally")
    try:
        indexed_dates = _report_dates(_fetch_index(args.slug, key))
    except RuntimeError:
        indexed_dates = cached_report_dates(args.cache_root, args.slug)
        if not indexed_dates:
            raise
    dates = [day for day in indexed_dates if args.start <= day <= args.end]
    source = MyMarketNewsFuturesSettlementSource(key, args.cache_root)
    outcomes: list[dict[str, str | int]] = []
    for index, day in enumerate(dates, start=1):
        request = SourceRequest(
            SourceName.FINANCE,
            datetime.combine(day, datetime.min.time(), UTC),
            datetime.combine(day + timedelta(days=1), datetime.min.time(), UTC),
            {"report_slug": args.slug, "report_date": day.isoformat()},
            12,
        )
        try:
            artifact = source.fetch(request)
            outcomes.append(
                {"date": day.isoformat(), "status": "ok", "records": artifact.record_count}
            )
        except (
            Exception
        ) as error:  # collection must record provider/schema gaps rather than hide them
            outcomes.append({"date": day.isoformat(), "status": "failed", "error": str(error)})
        if index < len(dates):
            time.sleep(args.delay_seconds)
    summary = {
        "report_slug": args.slug,
        "start": args.start.isoformat(),
        "end": args.end.isoformat(),
        "planned_dates": len(dates),
        "successes": sum(item["status"] == "ok" for item in outcomes),
        "failures": sum(item["status"] == "failed" for item in outcomes),
        "outcomes": outcomes,
    }
    output = args.cache_root / f"collection_{args.slug}_{args.start}_{args.end}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("planned_dates", "successes", "failures")}))


def _date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _fetch_index(slug: str, key: str) -> list[object]:
    credentials = base64.b64encode(f"{key}:".encode()).decode()
    request = Request(
        _DATE_INDEX_URL.format(slug=slug),
        headers={
            "Authorization": f"Basic {credentials}",
            "User-Agent": "AICrops/0.1 research-contact",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:  # noqa: S310 - fixed USDA endpoint
            payload = json.loads(response.read())
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError("USDA MARS report-date index request failed") from error
    if not isinstance(payload, list):
        raise RuntimeError("USDA MARS report-date index is invalid")
    return payload


def _report_dates(nodes: list[object]) -> list[date]:
    output: list[date] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        value = node.get("value")
        if isinstance(value, str):
            output.append(_date(value))
        children = node.get("childs")
        if isinstance(children, list):
            output.extend(_report_dates(children))
    return sorted(set(output))


if __name__ == "__main__":
    main()
