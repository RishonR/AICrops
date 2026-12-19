"""Strict MIRCA2000 source parsing and spatial lookup; no inferred crop stages."""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd


class CalendarSourceError(ValueError):
    """Historical calendar structure or native grid identity is inconsistent."""


def growing_months(start: int, end: int) -> tuple[int, ...]:
    """Source convention: first day of start month through last day of end month."""
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or int(start) != start
        or int(end) != end
        or not 1 <= start <= 12
        or not 1 <= end <= 12
    ):
        raise CalendarSourceError("integer calendar months 1..12 required")
    return tuple((start - 1 + step) % 12 + 1 for step in range((end - start) % 12 + 1))


def parse_ccc(
    text: str, irrigation: str, *, crop_class: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all declarations and validated subcrop values, preserving zero area.

    By default all crop values are checked. A selected crop class limits value
    validation to that crop; declaration rows explicitly mark unvalidated others.
    """
    if irrigation not in ("irrigated", "rainfed"):
        raise CalendarSourceError("explicit source irrigation system required")
    if crop_class is not None and (
        isinstance(crop_class, bool) or not 1 <= crop_class <= 26 or int(crop_class) != crop_class
    ):
        raise CalendarSourceError("selected source crop class must be an integer in 1..26")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (
        len(lines) < 5
        or "MIRCA2000 Version 1.1" not in lines[0]
        or f"of {irrigation} crops" not in lines[0]
    ):
        raise CalendarSourceError("MIRCA2000 v1.1 source/system header mismatch")
    declarations, periods, seen = [], [], set()
    for number, line in enumerate(lines[4:], start=5):
        fields = line.split()
        try:
            unit, crop, count = map(int, fields[:3])
        except (ValueError, TypeError):
            raise CalendarSourceError("calendar record declaration is not three integers") from None
        if (
            unit <= 0
            or not 1 <= crop <= 26
            or not 0 <= count <= 5
            or len(fields) != 3 + 3 * count
            or (unit, crop) in seen
        ):
            raise CalendarSourceError("duplicate or malformed calendar/subcrop declaration")
        seen.add((unit, crop))
        base = {
            "calendar_unit_id": unit,
            "crop_class": crop,
            "irrigation": irrigation,
            "source_nonempty_line": number,
        }
        selected = crop_class is None or crop == crop_class
        declarations.append(
            {**base, "declared_subcrops": count, "period_values_validated": selected}
        )
        if not selected:
            continue
        for index in range(count):
            try:
                area = float(fields[3 + 3 * index])
                start, end = int(fields[4 + 3 * index]), int(fields[5 + 3 * index])
            except ValueError:
                raise CalendarSourceError("invalid source subcrop numeric field") from None
            months = growing_months(start, end)
            if not math.isfinite(area) or area < 0:
                raise CalendarSourceError("source harvested area must be finite and nonnegative")
            periods.append(
                {
                    **base,
                    "subcrop_ordinal": index + 1,
                    "harvested_area_ha": area,
                    "start_month": start,
                    "end_month": end,
                    "positive_area": area > 0,
                    "wraps_year": start > end,
                    "source_span_months": len(months),
                }
            )
    if not declarations:
        raise CalendarSourceError("source has no crop/unit declarations")
    period_columns = [
        "calendar_unit_id",
        "crop_class",
        "irrigation",
        "source_nonempty_line",
        "subcrop_ordinal",
        "harvested_area_ha",
        "start_month",
        "end_month",
        "positive_area",
        "wraps_year",
        "source_span_months",
    ]
    return pd.DataFrame(declarations), pd.DataFrame(periods, columns=period_columns)


def parse_unit_names(text: str) -> dict[int, str]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or lines[0].split() != ["UnitCode", "UnitName"]:
        raise CalendarSourceError("calendar unit-name header mismatch")
    names = {}
    for line in lines[1:]:
        key, value = line.split("\t", 1)
        key = int(key)
        if key <= 0 or key in names or not value.strip():
            raise CalendarSourceError("duplicate or empty source unit name")
        names[key] = value.strip()
    return names


def sample_ascii_units(stream, sites: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stream native ASCII rows; use enclosing cells without nearest-neighbor fill.

    The stream is binary and may be a nested gzip member. Complete row/column
    counts and bounded line lengths are checked; only requested cells are retained.
    Geographic coordinates are interpreted from the original global grid header.
    """
    if (
        set(sites) != {"site_id", "longitude", "latitude"}
        or sites.empty
        or sites.isna().any().any()
        or sites.site_id.duplicated().any()
    ):
        raise CalendarSourceError("unique complete site coordinate schema required")
    header = {}
    for _ in range(6):
        line = stream.readline(65537)
        if len(line) > 65536:
            raise CalendarSourceError("calendar grid header exceeds line cap")
        try:
            key, value = line.decode("ascii").split()
            header[key.lower()] = float(value)
        except (ValueError, UnicodeError):
            raise CalendarSourceError("invalid ASCII grid header") from None
    if set(header) != {"ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"}:
        raise CalendarSourceError("exact corner-based source grid header required")
    if (
        not all(math.isfinite(value) for value in header.values())
        or header["cellsize"] <= 0
        or header["ncols"] != int(header["ncols"])
        or header["nrows"] != int(header["nrows"])
        or not 0 < header["ncols"] <= 10000
        or not 0 < header["nrows"] <= 10000
    ):
        raise CalendarSourceError("invalid grid dimensions/resolution")
    ncols, nrows = int(header["ncols"]), int(header["nrows"])
    north = header["yllcorner"] + nrows * header["cellsize"]
    wanted = defaultdict(list)
    for site in sites.itertuples(index=False):
        if not math.isfinite(site.longitude) or not math.isfinite(site.latitude):
            raise CalendarSourceError("nonfinite site coordinate")
        col = math.floor((site.longitude - header["xllcorner"]) / header["cellsize"])
        row = math.floor((north - site.latitude) / header["cellsize"])
        if not 0 <= col < ncols or not 0 <= row < nrows:
            raise CalendarSourceError("site lies outside source calendar grid")
        wanted[row].append((site.site_id, col))
    samples = []
    for row in range(nrows):
        line = stream.readline(65537)
        if not line or len(line) > 65536:
            raise CalendarSourceError("truncated calendar grid or oversized row")
        fields = line.split()
        if len(fields) != ncols:
            raise CalendarSourceError("calendar grid row width mismatch")
        for site_id, col in wanted.get(row, []):
            try:
                value = int(fields[col])
            except ValueError:
                raise CalendarSourceError("calendar unit code is not an integer") from None
            samples.append(
                {
                    "site_id": site_id,
                    "calendar_unit_id": value,
                    "calendar_grid_row": row,
                    "calendar_grid_column": col,
                    "calendar_grid_nodata": value == header["nodata_value"],
                }
            )
    if stream.read(1):
        raise CalendarSourceError("unexpected trailing calendar grid data")
    if len(samples) != len(sites):
        raise CalendarSourceError("calendar spatial sampling lost a requested site")
    return pd.DataFrame(samples).sort_values("site_id").reset_index(drop=True), header
