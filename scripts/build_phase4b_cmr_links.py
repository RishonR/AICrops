"""Build a resumable validated CMR HLS link ledger for one Phase 4B unit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import requests

from aicrops.phase4b_local import atomic_json, select_cmr_band_links
from aicrops.phase4b_state import scenes_for_window

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
METADATA = Path("data/raw/phase4b/cmr_us_scene_metadata.json")
TRANSIENT = {429, 500, 502, 503, 504}


def _all_rows(state: str, year: int) -> list[dict[str, Any]]:
    payload = json.loads(METADATA.read_text(encoding="utf-8"))
    return sorted(
        [
            dict(row)
            for row in payload["rows"]
            if row["state"] == state and int(row["crop_year"]) == year
        ],
        key=lambda row: str(row["ee_system_index"]),
    )


def _entry(session: requests.Session, row: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(5):
        response = session.get(CMR, params={"concept_id": row["cmr_concept_id"]}, timeout=60)
        if response.status_code not in TRANSIENT:
            response.raise_for_status()
            entries = response.json()["feed"]["entry"]
            if (
                len(entries) != 1
                or entries[0].get("producer_granule_id")
                != row["producer_granule_id"]
            ):
                raise RuntimeError(f"CMR identity mismatch for {row['ee_system_index']}")
            return dict(entries[0])
        if attempt == 4:
            response.raise_for_status()
        time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--window")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = (
        scenes_for_window(METADATA, args.state, args.year, args.window)
        if args.window
        else _all_rows(args.state, args.year)
    )
    slug = args.state.lower().replace(" ", "_")
    output = args.output or Path(
        f"data/raw/phase4b_local/state/{slug}_{args.year}_cmr_links.json"
    )
    saved = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {"rows": {}}
    result: dict[str, Any] = dict(saved.get("rows", {}))
    session = requests.Session()
    session.headers["User-Agent"] = "AICrops-Phase4B-CMR-links/1.0"
    for index, row in enumerate(rows, 1):
        scene_id = str(row["ee_system_index"])
        if scene_id not in result:
            entry = _entry(session, row)
            result[scene_id] = {
                "metadata": row,
                "links": select_cmr_band_links(entry, str(row["sensor_stream"])),
            }
        if index % 25 == 0:
            atomic_json(output, {"schema_version": 1, "rows": result})
    atomic_json(output, {"schema_version": 1, "rows": result})
    print(json.dumps({"status": "PASS", "output": str(output), "rows": len(result)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
