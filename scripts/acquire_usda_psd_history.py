"""Acquire and audit exact USDA FAS PSD archives; outputs remain in ignored raw cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aicrops.controls.usda_psd_history import (
    PsdArchiveError,
    archive_months_for_calendar,
    build_historical_psd_features,
    download_archive,
    write_cache_inventory,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    cache = root / "data/raw/phase3/usda_psd_archives"
    metadata = []
    failures: list[dict[str, str]] = []
    for year, month in archive_months_for_calendar():
        try:
            item = download_archive(year, month, cache)
            metadata.append(item)
            print(f"VERIFIED {year:04d}-{month:02d} {item.sha256} rows={item.row_count}")
        except PsdArchiveError as exc:
            failures.append({"vintage": f"{year:04d}-{month:02d}", "blocker": str(exc)})
            print(f"BLOCKED {year:04d}-{month:02d}: {exc}")
    inventory = write_cache_inventory(cache, metadata, failures)
    if failures:
        print(f"inventory={inventory}; verified={len(metadata)} blocked={len(failures)}")
        return 2
    if not args.download_only:
        calendar = pd.read_parquet(root / "data/processed/december_weekly_calendar.parquet")[
            ["crop_year", "week_id", "forecast_origin_timestamp"]
        ]
        panel, vintages = build_historical_psd_features(calendar, cache)
        panel.to_parquet(cache / "phase2_aligned_corn_features.parquet", index=False)
        vintages.to_parquet(cache / "corn_vintages.parquet", index=False)
        feature_count = sum(column.startswith("psd_") for column in panel)
        print(
            f"origins={len(panel)} vintages={len(vintages)} "
            f"feature_columns={feature_count}"
        )
    print(f"inventory={inventory}; verified={len(metadata)} blocked=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
