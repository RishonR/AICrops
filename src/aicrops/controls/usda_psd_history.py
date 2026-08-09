"""Exact-vintage USDA FAS PSD Corn archive acquisition and Phase-2 alignment.

Archives are public USDA files. This module never queries the current PSD endpoint and
never backfills a missing vintage with a later revision. Because exact publication time
is unresolved, a monthly archive becomes usable only at the first Phase-2 Friday after
the archive month's final calendar day.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

ARCHIVE_NAME = "psd_grains_pulses_csv.zip"
ARCHIVE_URL = (
    "https://apps.fas.usda.gov/psdonline/downloads/archives/{year}/{month:02d}/" + ARCHIVE_NAME
)
REQUIRED_COLUMNS = frozenset(
    {
        "Commodity_Description",
        "Country_Name",
        "Market_Year",
        "Attribute_ID",
        "Attribute_Description",
        "Unit_Description",
        "Value",
    }
)
GEOGRAPHIES = ("United States", "China", "Brazil", "Argentina", "Ukraine", "European Union")
FEATURE_GEOGRAPHY = {
    "United States": "us",
    "China": "china",
    "Brazil": "brazil",
    "Argentina": "argentina",
    "Ukraine": "ukraine",
    "European Union": "eu",
}


class PsdArchiveError(RuntimeError):
    """An exact archive is unavailable, corrupt, or incompatible; fail closed."""


@dataclass(frozen=True)
class ArchiveMetadata:
    year: int | None
    month: int | None
    path: str
    url: str | None
    sha256: str
    byte_size: int
    member: str
    member_crc32: str
    row_count: int
    columns: tuple[str, ...]


def archive_months_for_calendar(
    first_year: int = 2017, last_year: int = 2025
) -> list[tuple[int, int]]:
    """Return April predecessor plus May--October vintages for every study year."""
    if first_year > last_year:
        raise ValueError("first_year must not exceed last_year")
    return [(year, month) for year in range(first_year, last_year + 1) for month in range(4, 11)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_member(bundle: zipfile.ZipFile) -> zipfile.ZipInfo:
    members = [
        item
        for item in bundle.infolist()
        if not item.is_dir() and item.filename.lower().endswith(".csv")
    ]
    if len(members) != 1:
        raise PsdArchiveError(f"archive must contain exactly one CSV, found {len(members)}")
    return members[0]


def _read_archive(path: Path) -> tuple[pd.DataFrame, zipfile.ZipInfo]:
    try:
        with zipfile.ZipFile(path) as bundle:
            bad = bundle.testzip()
            if bad is not None:
                raise PsdArchiveError(f"ZIP CRC verification failed for {bad}")
            member = _csv_member(bundle)
            with bundle.open(member) as handle:
                frame = pd.read_csv(handle, low_memory=False)
    except (zipfile.BadZipFile, OSError, pd.errors.ParserError) as exc:
        raise PsdArchiveError(f"invalid PSD archive {path}: {exc}") from exc
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise PsdArchiveError(f"PSD CSV missing required columns: {sorted(missing)}")
    return frame, member


def inspect_archive(
    path: Path, year: int | None = None, month: int | None = None
) -> ArchiveMetadata:
    try:
        with zipfile.ZipFile(path) as bundle:
            bad = bundle.testzip()
            if bad is not None:
                raise PsdArchiveError(f"ZIP CRC verification failed for {bad}")
            member = _csv_member(bundle)
            with bundle.open(member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                header = text.readline().rstrip("\r\n").split(",")
                row_count = sum(1 for _ in text)
    except (zipfile.BadZipFile, OSError, UnicodeError) as exc:
        raise PsdArchiveError(f"invalid PSD archive {path}: {exc}") from exc
    missing = REQUIRED_COLUMNS - set(header)
    if missing:
        raise PsdArchiveError(f"PSD CSV missing required columns: {sorted(missing)}")
    return ArchiveMetadata(
        year=year,
        month=month,
        path=path.as_posix(),
        url=ARCHIVE_URL.format(year=year, month=month)
        if year is not None and month is not None
        else None,
        sha256=_sha256(path),
        byte_size=path.stat().st_size,
        member=member.filename,
        member_crc32=f"{member.CRC:08x}",
        row_count=row_count,
        columns=tuple(header),
    )


def download_archive(
    year: int,
    month: int,
    root: Path,
    *,
    transport: Callable[[str], bytes] | None = None,
    attempts: int = 4,
) -> ArchiveMetadata:
    """Download atomically or verify/reuse an existing exact monthly archive."""
    destination = root / f"{year:04d}-{month:02d}" / ARCHIVE_NAME
    if destination.is_file():
        return inspect_archive(destination, year, month)
    url = ARCHIVE_URL.format(year=year, month=month)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if transport is None:

        def transport(target: str) -> bytes:
            request = urllib.request.Request(
                target, headers={"User-Agent": "AICrops/USDA-PSD-historical-research"}
            )
            with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310
                return cast(bytes, response.read(100_000_000))

    error: Exception | None = None
    for attempt in range(attempts):
        try:
            payload = transport(url)
            temporary = destination.with_suffix(".zip.part")
            temporary.write_bytes(payload)
            inspect_archive(temporary, year, month)
            os.replace(temporary, destination)
            return inspect_archive(destination, year, month)
        except Exception as exc:  # bounded retry; final exception retains exact blocker
            error = exc
            destination.with_suffix(".zip.part").unlink(missing_ok=True)
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise PsdArchiveError(
        f"official archive download failed for {year:04d}-{month:02d}: {error}"
    ) from error


def next_phase2_origin(release_date: pd.Timestamp, calendar: pd.DataFrame) -> pd.Timestamp:
    origins = pd.to_datetime(calendar["forecast_origin_timestamp"])
    candidates = origins[origins.map(lambda value: value.date() > release_date.date())]
    if candidates.empty:
        raise PsdArchiveError(
            f"no Phase-2 Friday strictly after nominal release {release_date.date()}"
        )
    return candidates.min()


def parse_corn_vintage(path: Path, crop_year: int) -> dict[str, float]:
    """Parse a <=15-value same-vintage block for one market year.

    The compact aggregates cover exactly the frozen six-geography economic universe.
    They are deliberately not called world totals because the archive has no World row and
    summing all rows would double-count aggregate/member series such as the European Union.
    """
    frame, _ = _read_archive(path)
    all_corn = frame[frame["Commodity_Description"] == "Corn"]
    eligible_years = sorted(
        int(year) for year in all_corn["Market_Year"].dropna().unique() if int(year) <= crop_year
    )
    if not eligible_years:
        raise PsdArchiveError(f"archive has no Corn market year at or before {crop_year}")
    selected_market_year = eligible_years[-1]
    corn = all_corn[all_corn["Market_Year"] == selected_market_year].copy()
    corn = corn[
        corn["Attribute_Description"].isin(
            ["Production", "Ending Stocks", "Domestic Consumption", "TY Exports"]
        )
    ]
    if corn.empty:
        raise PsdArchiveError(f"archive has no Corn values for market year {selected_market_year}")
    units = set(corn["Unit_Description"].dropna().astype(str))
    if units != {"(1000 MT)"}:
        raise PsdArchiveError(f"incompatible Corn units for additive/ratio fields: {sorted(units)}")
    if corn.duplicated(["Country_Name", "Attribute_Description"]).any():
        raise PsdArchiveError(
            "duplicate country/attribute Corn rows prevent unambiguous vintage parsing"
        )
    pivot = corn.pivot(index="Country_Name", columns="Attribute_Description", values="Value")
    required_attributes = {"Production", "Ending Stocks", "Domestic Consumption", "TY Exports"}
    if not required_attributes <= set(pivot.columns):
        raise PsdArchiveError(
            f"Corn vintage missing attributes: {sorted(required_attributes - set(pivot.columns))}"
        )
    missing_geographies = set(GEOGRAPHIES) - set(pivot.index)
    if missing_geographies:
        raise PsdArchiveError(
            f"Corn vintage missing frozen geographies: {sorted(missing_geographies)}"
        )
    selected = pivot.loc[list(GEOGRAPHIES)]
    totals = selected[["Production", "Ending Stocks", "Domestic Consumption"]].sum(
        axis=0, min_count=1
    )
    use = float(totals["Domestic Consumption"])
    if use <= 0:
        raise PsdArchiveError("six-geography Domestic Consumption is unavailable or nonpositive")
    values: dict[str, float] = {
        "value_market_year": float(selected_market_year),
        "psd_six_geography_production_1000mt": float(totals["Production"]),
        "psd_six_geography_ending_stocks_1000mt": float(totals["Ending Stocks"]),
        "psd_six_geography_stocks_to_use": float(totals["Ending Stocks"]) / use,
    }
    for geography, slug in FEATURE_GEOGRAPHY.items():
        values[f"psd_{slug}_production_1000mt"] = float(
            cast(Any, pivot.loc[geography, "Production"])
        )
        values[f"psd_{slug}_ty_exports_1000mt"] = float(
            cast(Any, pivot.loc[geography, "TY Exports"])
        )
    if len(values) > 16:
        raise AssertionError("PSD feature block exceeds approved dimensionality")
    return values


def build_historical_psd_features(
    calendar: pd.DataFrame,
    archive_root: Path,
    *,
    months: Iterable[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align exact vintages to origins and carry forward only the latest prior vintage."""
    required = {"crop_year", "week_id", "forecast_origin_timestamp"}
    if not required <= set(calendar):
        raise PsdArchiveError(f"calendar missing columns: {sorted(required - set(calendar))}")
    selected_months = list(months if months is not None else archive_months_for_calendar())
    vintage_rows: list[dict[str, Any]] = []
    for year, month in selected_months:
        path = archive_root / f"{year:04d}-{month:02d}" / ARCHIVE_NAME
        if not path.is_file():
            raise PsdArchiveError(f"exact vintage not cached: {path}")
        metadata = inspect_archive(path, year, month)
        conservative_cutoff = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        availability = next_phase2_origin(conservative_cutoff, calendar)
        crop_years = sorted(
            set(calendar.loc[calendar["crop_year"] == year, "crop_year"].astype(int))
        )
        if not crop_years:
            continue
        values = parse_corn_vintage(path, crop_years[0])
        vintage_rows.append(
            {
                "report_vintage": f"USDA_FAS_PSD_{year:04d}_{month:02d}",
                "release_date": pd.NA,
                "release_time": pd.NA,
                "conservative_cutoff_date": conservative_cutoff.date().isoformat(),
                "availability_timestamp": availability.isoformat(),
                "source_hash": metadata.sha256,
                "source_url": metadata.url,
                "source_archive_path": metadata.path,
                "revision_status": "historical_public_release_exact_vintage",
                **values,
            }
        )
    vintages = pd.DataFrame(vintage_rows).sort_values("availability_timestamp")
    left = calendar.copy()
    left["_origin"] = pd.to_datetime(left["forecast_origin_timestamp"], utc=True)
    right = vintages.copy()
    right["_availability"] = pd.to_datetime(right["availability_timestamp"], utc=True)
    panel = pd.merge_asof(
        left.sort_values("_origin"),
        right.sort_values("_availability"),
        left_on="_origin",
        right_on="_availability",
        direction="backward",
    )
    if panel["report_vintage"].isna().any():
        raise PsdArchiveError("one or more Phase-2 origins lack a prior exact PSD vintage")
    panel["carry_age_days"] = (panel["_origin"] - panel["_availability"]).dt.total_seconds() / 86400
    panel = panel.drop(columns=["_origin", "_availability"])
    return panel, vintages


def write_cache_inventory(
    root: Path, metadata: Iterable[ArchiveMetadata], failures: list[dict[str, str]]
) -> Path:
    """Write a cache-local machine-readable verification/blocker inventory."""
    path = root / "archive_inventory.json"
    document = {
        "schema_version": 1,
        "archives": [asdict(item) for item in metadata],
        "failures": failures,
    }
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
