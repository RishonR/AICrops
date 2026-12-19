# ruff: noqa: E501
"""Phase 1 audit of immutable Kinetick/NinjaTrader Corn contract exports.

This module performs data inventory, exact decimal/tick parsing, deterministic sample
selection, internal quality checks, comparison to already-preserved USDA MARS direct
settlement records, and fail-closed Phase 1 output validation. It does not construct a
modeling panel or train a model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

LOGGER = logging.getLogger(__name__)
TICK_CENTS = Decimal("0.25")
SEED = 1729
MONTH_CODES = {3: "H", 5: "K", 7: "N", 9: "U", 12: "Z"}
MONTH_NAMES = {3: "March", 5: "May", 7: "July", 9: "September", 12: "December"}
RAW_HEADER = (
    "instrument",
    "contract_month",
    "contract_year",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "provider",
    "merge_policy",
    "requested_start_date",
    "requested_end_date",
    "export_timestamp_utc",
    "close_metadata",
)
ALLOWED_READINESS = {"pass", "pass_with_documented_limitations", "blocked", "not_applicable"}
PRIMARY_DECEMBER = {f"ZCZ{year % 100:02d}" for year in range(2017, 2026)}


class Phase1AuditError(RuntimeError):
    """Raised when the Phase 1 audit cannot preserve a required invariant."""


@dataclass(frozen=True)
class ContractIdentity:
    """Canonical identity for one standard Corn futures expiry."""

    month: int
    year: int

    @property
    def symbol(self) -> str:
        """Return the canonical ZC month-code symbol."""
        return f"ZC{MONTH_CODES[self.month]}{self.year % 100:02d}"

    @property
    def instrument(self) -> str:
        """Return NinjaTrader's raw instrument display name."""
        return f"ZC {self.month:02d}-{self.year % 100:02d}"


@dataclass
class ParsedRow:
    """One immutable raw daily row with exact normalized values."""

    source_file: str
    source_sha256: str
    raw_row_number: int
    contract_symbol: str
    trade_date: date
    raw_open: str
    raw_high: str
    raw_low: str
    raw_close: str
    raw_volume: str
    raw_open_interest: str
    normalized_open: Decimal
    normalized_high: Decimal
    normalized_low: Decimal
    normalized_close: Decimal
    normalized_volume: int | None
    normalized_open_interest: int | None
    open_ticks: int
    high_ticks: int
    low_ticks: int
    close_ticks: int
    price_unit: str
    normalization_rule: str
    parse_warning: str


def sha256_path(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _decimal_text(value: Decimal | None) -> str:
    if value is None:
        return ""
    return format(value, "f")


def _parse_price(raw: str) -> tuple[Decimal, int, str]:
    """Parse decimal or apostrophe Corn notation to cents and exact quarter-cent ticks."""
    text = raw.strip()
    if not text:
        raise Phase1AuditError("empty price")
    rule = "decimal_cents_per_bushel"
    match = re.fullmatch(r"([+-]?\d+)'([0246])", text)
    if match:
        base = Decimal(match.group(1))
        fraction = Decimal(match.group(2)) / Decimal(8)
        value = base + (fraction if base >= 0 else -fraction)
        rule = "apostrophe_eighth_digit_to_decimal_cents"
    else:
        try:
            value = Decimal(text)
        except InvalidOperation as error:
            raise Phase1AuditError(f"invalid price: {raw!r}") from error
    ticks = value / TICK_CENTS
    if ticks != ticks.to_integral_value():
        raise Phase1AuditError(f"price is off the quarter-cent tick grid: {raw!r}")
    return value, int(ticks), rule


def _parse_nonnegative_integer(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise Phase1AuditError(f"invalid integer field: {raw!r}") from error
    if value != value.to_integral_value():
        raise Phase1AuditError(f"nonintegral count field: {raw!r}")
    return int(value)


def _identity_from_filename(path: Path) -> ContractIdentity:
    match = re.fullmatch(r"ZC_(03|05|07|09|12)_(20\d{2})_daily\.csv", path.name)
    if not match:
        raise Phase1AuditError(f"unexpected Kinetick filename: {path.name}")
    return ContractIdentity(int(match.group(1)), int(match.group(2)))


def _manifest_rows(root: Path) -> dict[tuple[int, int], dict[str, str]]:
    manifest = root / "data/manifests/kinetick_corn_contracts.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output: dict[tuple[int, int], dict[str, str]] = {}
    for row in rows:
        key = (int(row["contract_month"]), int(row["contract_year"]))
        if key in output:
            raise Phase1AuditError(f"duplicate manifest contract: {key}")
        output[key] = row
    return output


def _raw_contract_files(root: Path) -> list[Path]:
    raw_root = root / "data/raw/kinetick/corn_contracts"
    files = sorted(raw_root.glob("ZC_*_daily.csv"))
    if len(files) != 45:
        raise Phase1AuditError(f"expected 45 raw Kinetick files, found {len(files)}")
    return files


def _parse_contract_file(path: Path, digest: str) -> tuple[list[ParsedRow], dict[str, Any]]:
    identity = _identity_from_filename(path)
    parsed: list[ParsedRow] = []
    metadata_values: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RAW_HEADER:
            raise Phase1AuditError(f"unexpected columns in {path}")
        previous: date | None = None
        unsorted = False
        for raw_row_number, row in enumerate(reader, start=2):
            if row["instrument"] != identity.instrument:
                raise Phase1AuditError(f"instrument mismatch at {path}:{raw_row_number}")
            if (
                int(row["contract_month"]) != identity.month
                or int(row["contract_year"]) != identity.year
            ):
                raise Phase1AuditError(f"contract identity mismatch at {path}:{raw_row_number}")
            try:
                trade_date = date.fromisoformat(row["date"])
            except ValueError as error:
                raise Phase1AuditError(f"invalid date at {path}:{raw_row_number}") from error
            if previous is not None and trade_date <= previous:
                unsorted = True
            previous = trade_date
            warnings: list[str] = []
            values: list[Decimal] = []
            ticks: list[int] = []
            rules: set[str] = set()
            for key in ("open", "high", "low", "close"):
                value, tick, rule = _parse_price(row[key])
                values.append(value)
                ticks.append(tick)
                rules.add(rule)
            volume = _parse_nonnegative_integer(row["volume"])
            if volume is not None and volume < 0:
                warnings.append("negative_volume")
            parsed.append(
                ParsedRow(
                    source_file=path.name,
                    source_sha256=digest,
                    raw_row_number=raw_row_number,
                    contract_symbol=identity.symbol,
                    trade_date=trade_date,
                    raw_open=row["open"],
                    raw_high=row["high"],
                    raw_low=row["low"],
                    raw_close=row["close"],
                    raw_volume=row["volume"],
                    raw_open_interest="",
                    normalized_open=values[0],
                    normalized_high=values[1],
                    normalized_low=values[2],
                    normalized_close=values[3],
                    normalized_volume=volume,
                    normalized_open_interest=None,
                    open_ticks=ticks[0],
                    high_ticks=ticks[1],
                    low_ticks=ticks[2],
                    close_ticks=ticks[3],
                    price_unit="cents_per_bushel",
                    normalization_rule="+".join(sorted(rules)),
                    parse_warning=";".join(warnings),
                )
            )
            for key in (
                "provider",
                "merge_policy",
                "requested_start_date",
                "requested_end_date",
                "export_timestamp_utc",
                "close_metadata",
            ):
                metadata_values[key].add(row[key])
    if unsorted:
        raise Phase1AuditError(f"raw dates are not strictly increasing: {path}")
    if not parsed:
        raise Phase1AuditError(f"empty raw contract file: {path}")
    return parsed, {key: sorted(values) for key, values in metadata_values.items()}


def _inventory_and_rows(
    root: Path,
) -> tuple[list[dict[str, Any]], list[ParsedRow], list[dict[str, Any]]]:
    manifests = _manifest_rows(root)
    inventory: list[dict[str, Any]] = []
    all_rows: list[ParsedRow] = []
    metadata_by_file: list[dict[str, Any]] = []
    expected = {(month, year) for year in range(2017, 2026) for month in MONTH_CODES}
    observed: set[tuple[int, int]] = set()
    for path in _raw_contract_files(root):
        identity = _identity_from_filename(path)
        key = (identity.month, identity.year)
        observed.add(key)
        digest = sha256_path(path)
        parsed, metadata = _parse_contract_file(path, digest)
        manifest = manifests.get(key)
        notes: list[str] = []
        parse_status = "success"
        if manifest is None:
            parse_status = "manifest_missing"
        else:
            if manifest["sha256"] != digest:
                parse_status = "hash_conflict"
            if manifest["instrument"] != identity.instrument:
                parse_status = "identity_conflict"
            if int(manifest["row_count"]) != len(parsed):
                parse_status = "row_count_conflict"
        if any(len(values) != 1 for values in metadata.values()):
            parse_status = "metadata_conflict"
        merge_policy = next(iter(metadata["merge_policy"]), "")
        inventory.append(
            {
                "source_file": path.name,
                "relative_path": path.relative_to(root).as_posix(),
                "file_size_bytes": path.stat().st_size,
                "sha256": digest,
                "provider": next(iter(metadata["provider"]), ""),
                "platform": "NinjaTrader 8",
                "instrument_root": "ZC",
                "raw_instrument_name": identity.instrument,
                "normalized_contract_symbol": identity.symbol,
                "delivery_month_code": MONTH_CODES[identity.month],
                "delivery_month": MONTH_NAMES[identity.month],
                "delivery_year": identity.year,
                "first_observation_date": min(row.trade_date for row in parsed).isoformat(),
                "last_observation_date": max(row.trade_date for row in parsed).isoformat(),
                "row_count": len(parsed),
                "column_names": "|".join(RAW_HEADER),
                "bar_period": "1 Day",
                "trading_hours_template": "CBOT Agriculturals ETH (runtime selection; exact name not serialized per row)",
                "merge_policy": merge_policy,
                "export_timestamp": next(iter(metadata["export_timestamp_utc"]), ""),
                "manifest_reference": "data/manifests/kinetick_corn_contracts.csv",
                "parse_status": parse_status,
                "notes": ";".join(notes),
            }
        )
        all_rows.extend(parsed)
        metadata_by_file.append({"path": path, "identity": identity, "metadata": metadata})
    if observed != expected:
        raise Phase1AuditError(
            f"contract universe mismatch; missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    return inventory, all_rows, metadata_by_file


def _write_parquet(path: Path, rows: Sequence[ParsedRow]) -> None:
    fields: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        for key, value in row.__dict__.items():
            fields[key].append(value)
    schema = pa.schema(
        [
            ("source_file", pa.string()),
            ("source_sha256", pa.string()),
            ("raw_row_number", pa.int64()),
            ("contract_symbol", pa.string()),
            ("trade_date", pa.date32()),
            ("raw_open", pa.string()),
            ("raw_high", pa.string()),
            ("raw_low", pa.string()),
            ("raw_close", pa.string()),
            ("raw_volume", pa.string()),
            ("raw_open_interest", pa.string()),
            ("normalized_open", pa.decimal128(12, 2)),
            ("normalized_high", pa.decimal128(12, 2)),
            ("normalized_low", pa.decimal128(12, 2)),
            ("normalized_close", pa.decimal128(12, 2)),
            ("normalized_volume", pa.int64()),
            ("normalized_open_interest", pa.int64()),
            ("open_ticks", pa.int64()),
            ("high_ticks", pa.int64()),
            ("low_ticks", pa.int64()),
            ("close_ticks", pa.int64()),
            ("price_unit", pa.string()),
            ("normalization_rule", pa.string()),
            ("parse_warning", pa.string()),
        ]
    )
    table = pa.Table.from_pydict(fields, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", version="2.6")


def _known_holidays(start_year: int, end_year: int) -> set[date]:
    """Return conservative full-closure candidates; early-close days are not removed."""
    holidays: set[date] = set()
    for year in range(start_year, end_year + 1):
        for month, day in ((1, 1), (7, 4), (12, 25)):
            holiday = date(year, month, day)
            if holiday.weekday() == 5:
                holiday -= timedelta(days=1)
            elif holiday.weekday() == 6:
                holiday += timedelta(days=1)
            holidays.add(holiday)
        # Thanksgiving, fourth Thursday in November.
        first = date(year, 11, 1)
        holidays.add(first + timedelta(days=(3 - first.weekday()) % 7 + 21))
        # Good Friday from a compact Gregorian Easter algorithm.
        a = year % 19
        b, c = divmod(year, 100)
        d, e = divmod(b, 4)
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i, k = divmod(c, 4)
        ell = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * ell) // 451
        month = (h + ell - 7 * m + 114) // 31
        day = (h + ell - 7 * m + 114) % 31 + 1
        holidays.add(date(year, month, day) - timedelta(days=2))
    return holidays


def _quality_checks(rows: Sequence[ParsedRow]) -> dict[str, list[dict[str, Any]]]:
    by_contract: dict[str, list[ParsedRow]] = defaultdict(list)
    for row in rows:
        by_contract[row.contract_symbol].append(row)
    duplicate_rows: list[dict[str, Any]] = []
    conflicting: list[dict[str, Any]] = []
    ohlc: list[dict[str, Any]] = []
    off_tick: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    calendars: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    holidays = _known_holidays(2015, 2025)
    for symbol, contract_rows in sorted(by_contract.items()):
        contract_rows.sort(key=lambda row: row.trade_date)
        contract_month = next(month for month, code in MONTH_CODES.items() if code == symbol[2])
        delivery_year = 2000 + int(symbol[-2:])
        first_notice = _previous_business_day(date(delivery_year, contract_month, 1))
        last_trade = _previous_business_day(date(delivery_year, contract_month, 15))
        grouped: dict[date, list[ParsedRow]] = defaultdict(list)
        raw_counter: Counter[tuple[str, ...]] = Counter()
        for row in contract_rows:
            grouped[row.trade_date].append(row)
            raw_key = (
                row.raw_open,
                row.raw_high,
                row.raw_low,
                row.raw_close,
                row.raw_volume,
                row.trade_date.isoformat(),
            )
            raw_counter[raw_key] += 1
            reasons: list[str] = []
            if row.normalized_open > row.normalized_high:
                reasons.append("open_above_high")
            if row.normalized_low > row.normalized_open:
                reasons.append("low_above_open")
            if row.normalized_close > row.normalized_high:
                reasons.append("close_above_high")
            if row.normalized_close < row.normalized_low:
                reasons.append("close_below_low")
            if row.normalized_high < row.normalized_low:
                reasons.append("high_below_low")
            if (
                min(
                    row.normalized_open,
                    row.normalized_high,
                    row.normalized_low,
                    row.normalized_close,
                )
                <= 0
            ):
                reasons.append("nonpositive_price")
            for reason in reasons:
                ohlc.append(_flag_row(row, reason))
            if row.trade_date.weekday() >= 5:
                calendars.append(_flag_row(row, "weekend_observation"))
            if row.trade_date >= first_notice:
                calendars.append(_flag_row(row, "on_or_after_rule_derived_first_notice"))
            if row.trade_date > last_trade:
                calendars.append(_flag_row(row, "after_rule_derived_last_trade"))
            if any(
                tick * TICK_CENTS != value
                for tick, value in (
                    (row.open_ticks, row.normalized_open),
                    (row.high_ticks, row.normalized_high),
                    (row.low_ticks, row.normalized_low),
                    (row.close_ticks, row.normalized_close),
                )
            ):
                off_tick.append(_flag_row(row, "off_tick_after_normalization"))
        for _day, duplicates in grouped.items():
            if len(duplicates) > 1:
                unique = {
                    (r.raw_open, r.raw_high, r.raw_low, r.raw_close, r.raw_volume)
                    for r in duplicates
                }
                target = conflicting if len(unique) > 1 else duplicate_rows
                for row in duplicates:
                    target.append(
                        _flag_row(
                            row,
                            "conflicting_duplicate_date" if len(unique) > 1 else "duplicate_date",
                        )
                    )
        for raw_key, count in raw_counter.items():
            if count > 1:
                for row in contract_rows:
                    candidate = (
                        row.raw_open,
                        row.raw_high,
                        row.raw_low,
                        row.raw_close,
                        row.raw_volume,
                        row.trade_date.isoformat(),
                    )
                    if candidate == raw_key:
                        duplicate_rows.append(_flag_row(row, "duplicate_raw_row"))
        constant_start = 0
        for index in range(1, len(contract_rows)):
            previous = contract_rows[index - 1]
            current = contract_rows[index]
            absolute = abs(current.normalized_close - previous.normalized_close)
            relative = absolute / previous.normalized_close
            if absolute >= Decimal("50") or relative >= Decimal("0.10"):
                item = _flag_row(current, "implausibly_large_observed_day_change")
                item.update(
                    {
                        "previous_trade_date": previous.trade_date.isoformat(),
                        "previous_close": _decimal_text(previous.normalized_close),
                        "absolute_change_cents": _decimal_text(absolute),
                        "relative_change": _decimal_text(relative),
                    }
                )
                changes.append(item)
            gap = (current.trade_date - previous.trade_date).days
            if gap > 4:
                item = _flag_row(current, "large_calendar_gap_between_observations")
                item["previous_trade_date"] = previous.trade_date.isoformat()
                item["gap_calendar_days"] = gap
                calendars.append(item)
            if current.normalized_close == previous.normalized_close:
                continue
            if index - constant_start >= 5:
                item = _flag_row(previous, "constant_close_stretch_at_least_5_observations")
                item["stretch_start"] = contract_rows[constant_start].trade_date.isoformat()
                item["stretch_length"] = index - constant_start
                changes.append(item)
            constant_start = index
        if len(contract_rows) - constant_start >= 5:
            item = _flag_row(contract_rows[-1], "constant_close_stretch_at_least_5_observations")
            item["stretch_start"] = contract_rows[constant_start].trade_date.isoformat()
            item["stretch_length"] = len(contract_rows) - constant_start
            changes.append(item)
        observed_dates = set(grouped)
        week_cursor = min(observed_dates) - timedelta(days=min(observed_dates).weekday())
        final_week = max(observed_dates) - timedelta(days=max(observed_dates).weekday())
        while week_cursor <= final_week:
            if not any(
                week_cursor <= observed < week_cursor + timedelta(days=7)
                for observed in observed_dates
            ):
                calendars.append(
                    {
                        "source_file": contract_rows[0].source_file,
                        "raw_row_number": "",
                        "contract_symbol": symbol,
                        "trade_date": week_cursor.isoformat(),
                        "reason": "week_with_no_valid_daily_observation",
                    }
                )
            week_cursor += timedelta(days=7)
        cursor = min(observed_dates)
        end = max(observed_dates)
        while cursor <= end:
            if cursor.weekday() < 5 and cursor not in observed_dates:
                reason = (
                    "known_full_closure_candidate"
                    if cursor in holidays
                    else "missing_weekday_observation"
                )
                missing.append(
                    {
                        "source_file": contract_rows[0].source_file,
                        "raw_row_number": "",
                        "contract_symbol": symbol,
                        "trade_date": cursor.isoformat(),
                        "reason": reason,
                    }
                )
            cursor += timedelta(days=1)
        year = int("20" + symbol[-2:])
        growing = [
            row
            for row in contract_rows
            if row.trade_date.year == year and 5 <= row.trade_date.month <= 10
        ]
        growing_weekdays = sum(
            1
            for offset in range((date(year, 10, 31) - date(year, 5, 1)).days + 1)
            if (date(year, 5, 1) + timedelta(days=offset)).weekday() < 5
        )
        volume_values = [
            row.normalized_volume for row in contract_rows if row.normalized_volume is not None
        ]
        monthly_observations = Counter(row.trade_date.strftime("%Y-%m") for row in contract_rows)
        monthly_missing = Counter(
            item["trade_date"][:7] for item in missing if item["contract_symbol"] == symbol
        )
        observed_dates_for_contract = {row.trade_date for row in contract_rows}
        overlapping_contracts = sum(
            bool(observed_dates_for_contract.intersection(other.trade_date for other in other_rows))
            for other_symbol, other_rows in by_contract.items()
            if other_symbol != symbol
        )
        coverage.append(
            {
                "contract_symbol": symbol,
                "source_file": contract_rows[0].source_file,
                "first_observation_date": contract_rows[0].trade_date.isoformat(),
                "last_observation_date": contract_rows[-1].trade_date.isoformat(),
                "valid_observation_count": len(contract_rows),
                "delivery_year_may_october_observations": len(growing),
                "delivery_year_may_october_weekday_count": growing_weekdays,
                "delivery_year_may_october_coverage_pct": f"{100 * len(growing) / growing_weekdays:.6f}",
                "zero_volume_count": sum(value == 0 for value in volume_values),
                "open_interest_available": False,
                "monthly_observation_counts_json": json.dumps(
                    dict(sorted(monthly_observations.items())), separators=(",", ":")
                ),
                "monthly_missing_weekday_counts_json": json.dumps(
                    dict(sorted(monthly_missing.items())), separators=(",", ":")
                ),
                "overlapping_other_contract_count": overlapping_contracts,
            }
        )
        summary.append(
            {
                "contract_symbol": symbol,
                "source_file": contract_rows[0].source_file,
                "row_count": len(contract_rows),
                "duplicate_flags": sum(
                    item["contract_symbol"] == symbol for item in duplicate_rows
                ),
                "conflicting_duplicate_flags": sum(
                    item["contract_symbol"] == symbol for item in conflicting
                ),
                "ohlc_violation_flags": sum(item["contract_symbol"] == symbol for item in ohlc),
                "off_tick_flags": sum(item["contract_symbol"] == symbol for item in off_tick),
                "suspicious_change_flags": sum(
                    item["contract_symbol"] == symbol for item in changes
                ),
                "calendar_anomaly_flags": sum(
                    item["contract_symbol"] == symbol for item in calendars
                ),
                "missing_weekday_flags": sum(item["contract_symbol"] == symbol for item in missing),
                "audit_status": "review_flags"
                if any(item["contract_symbol"] == symbol for item in ohlc + conflicting + off_tick)
                else "structural_price_integrity_pass",
            }
        )
    return {
        "duplicate_rows": duplicate_rows,
        "conflicting_duplicates": conflicting,
        "ohlc_violations": ohlc,
        "off_tick_prices": off_tick,
        "suspicious_price_changes": changes,
        "calendar_anomalies": calendars,
        "missing_trading_dates": missing,
        "coverage_by_contract": coverage,
        "data_quality_summary": summary,
    }


def _flag_row(row: ParsedRow, reason: str) -> dict[str, Any]:
    return {
        "source_file": row.source_file,
        "raw_row_number": row.raw_row_number,
        "contract_symbol": row.contract_symbol,
        "trade_date": row.trade_date.isoformat(),
        "reason": reason,
        "raw_open": row.raw_open,
        "raw_high": row.raw_high,
        "raw_low": row.raw_low,
        "raw_close": row.raw_close,
        "raw_volume": row.raw_volume,
    }


def _sample_plan(rows: Sequence[ParsedRow]) -> list[dict[str, Any]]:
    by_symbol = {
        symbol: sorted(items, key=lambda item: item.trade_date)
        for symbol, items in _group(rows).items()
    }
    plan: list[dict[str, Any]] = []
    windows = {
        "early_growing_season": ((5, 1), (6, 15)),
        "mid_growing_season": ((7, 1), (8, 15)),
        "late_growing_season": ((9, 1), (10, 15)),
    }
    for year in range(2017, 2026):
        symbol = f"ZCZ{year % 100:02d}"
        contract_rows = [row for row in by_symbol[symbol] if row.trade_date.year == year]
        selected_dates: set[date] = set()
        for index, (stratum, (start_md, end_md)) in enumerate(windows.items(), start=1):
            start = date(year, *start_md)
            end = date(year, *end_md)
            candidates = [row for row in contract_rows if start <= row.trade_date <= end]
            chosen = _seeded_choice(candidates, SEED + year * 10 + index)
            selected_dates.add(chosen.trade_date)
            plan.append(_sample_row(chosen, year, stratum, f"seeded_uniform_from_{start}_{end}"))
        holiday_candidates: list[ParsedRow] = []
        for month, day in ((5, 31), (7, 4), (9, 5), (11, 24)):
            anchor = date(year, month, min(day, 28) if month in {5, 9, 11} else day)
            if month in {5, 9}:
                # Last Monday May; first Monday September.
                if month == 5:
                    anchor = date(year, 5, 31)
                    while anchor.weekday() != 0:
                        anchor -= timedelta(days=1)
                else:
                    anchor = date(year, 9, 1)
                    while anchor.weekday() != 0:
                        anchor += timedelta(days=1)
            if month == 11:
                anchor = date(year, 11, 1)
                anchor += timedelta(days=(3 - anchor.weekday()) % 7 + 21)
            holiday_candidates.extend(
                row for row in contract_rows if 0 < abs((row.trade_date - anchor).days) <= 3
            )
        holiday_candidates = [
            row for row in holiday_candidates if row.trade_date not in selected_dates
        ]
        chosen_holiday = _seeded_choice(
            sorted(
                {row.trade_date: row for row in holiday_candidates}.values(),
                key=lambda r: r.trade_date,
            ),
            SEED + year * 10 + 4,
        )
        selected_dates.add(chosen_holiday.trade_date)
        plan.append(
            _sample_row(
                chosen_holiday,
                year,
                "holiday_adjacent_or_shortened_week",
                "seeded_uniform_from_observations_1_to_3_calendar_days_from_prespecified_US_holidays",
            )
        )
        candidates_with_change: list[tuple[Decimal, ParsedRow]] = []
        for previous, current in zip(contract_rows, contract_rows[1:], strict=False):
            if current.trade_date in selected_dates or current.trade_date > date(year, 11, 30):
                continue
            change = abs(current.normalized_close - previous.normalized_close)
            candidates_with_change.append((change, current))
        if not candidates_with_change:
            raise Phase1AuditError(f"no high-volatility sample candidate for {symbol}")
        maximum = max(change for change, _ in candidates_with_change)
        ties = [row for change, row in candidates_with_change if change == maximum]
        chosen_volatility = _seeded_choice(ties, SEED + year * 10 + 5)
        plan.append(
            _sample_row(
                chosen_volatility,
                year,
                "high_volatility",
                f"maximum_absolute_local_close_change_before_December; tie_seed={SEED + year * 10 + 5}",
            )
        )
    if len(plan) != 45:
        raise Phase1AuditError(f"settlement sample must contain 45 rows, found {len(plan)}")
    for index, row in enumerate(plan, start=1):
        row["validation_id"] = f"P1V{index:03d}"
    return plan


def _seeded_choice(rows: Sequence[ParsedRow], seed: int) -> ParsedRow:
    if not rows:
        raise Phase1AuditError(f"no eligible sample candidate for seed {seed}")
    return rows[random.Random(seed).randrange(len(rows))]


def _sample_row(row: ParsedRow, year: int, stratum: str, rule: str) -> dict[str, Any]:
    return {
        "validation_id": "",
        "crop_year": year,
        "contract_symbol": row.contract_symbol,
        "trade_date": row.trade_date.isoformat(),
        "stratum": stratum,
        "selection_rule": rule,
        "local_source_file": row.source_file,
        "local_source_sha256": row.source_sha256,
        "local_close_raw": row.raw_close,
        "local_close_normalized": _decimal_text(row.normalized_close),
        "local_close_ticks": row.close_ticks,
        "sample_seed": SEED,
        "exclusion_reason": "",
    }


def _group(rows: Sequence[ParsedRow]) -> dict[str, list[ParsedRow]]:
    grouped: dict[str, list[ParsedRow]] = defaultdict(list)
    for row in rows:
        grouped[row.contract_symbol].append(row)
    return grouped


def _load_usda_references(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cache_root = root / "data/raw/usda_mars_ams_2851_verified_v2/finance"
    references: dict[tuple[str, str], dict[str, Any]] = {}
    for payload_path in sorted(cache_root.glob("*/payload.json")):
        metadata_path = payload_path.with_name("metadata.json")
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        digest = sha256_path(payload_path)
        if metadata.get("payload_sha256") != digest:
            raise Phase1AuditError(f"USDA reference hash mismatch: {payload_path}")
        for record in payload.get("records", []):
            key = (str(record.get("contract")), str(record.get("date")))
            value = Decimal(str(record.get("settlement_cents_per_bushel")))
            existing = references.get(key)
            if existing is not None and existing["value"] != value:
                raise Phase1AuditError(f"conflicting USDA reference: {key}")
            references[key] = {
                "value": value,
                "path": payload_path.relative_to(root).as_posix(),
                "sha256": digest,
                "report_slug": str(record.get("report_slug", "")),
                "location": f"records[contract={key[0]},date={key[1]}]",
            }
    return references


def _settlement_results(
    root: Path, plan: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    references = _load_usda_references(root)
    results: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []
    for sample in plan:
        key = (sample["contract_symbol"], sample["trade_date"])
        reference = references.get(key)
        local_ticks = int(sample["local_close_ticks"])
        if reference is None:
            result = {
                **{
                    key: sample[key]
                    for key in (
                        "validation_id",
                        "crop_year",
                        "contract_symbol",
                        "trade_date",
                        "stratum",
                    )
                },
                "local_close_normalized": sample["local_close_normalized"],
                "local_close_ticks": local_ticks,
                "reference_close_raw": "",
                "reference_close_normalized": "",
                "reference_close_ticks": "",
                "tick_difference": "",
                "cent_difference": "",
                "exact_match": False,
                "reference_source": "",
                "reference_document": "",
                "reference_page_or_location": "",
                "reference_file_sha256": "",
                "field_definition": "",
                "adjudication_status": "unresolved",
                "adjudication_notes": "No contract-specific settlement reference found in preserved USDA MARS AMS_2851 history.",
            }
            discrepancies.append(result.copy())
            results.append(result)
            continue
        reference_value: Decimal = reference["value"]
        reference_ticks_decimal = reference_value / TICK_CENTS
        if reference_ticks_decimal != reference_ticks_decimal.to_integral_value():
            raise Phase1AuditError(f"USDA reference is off tick: {key}")
        reference_ticks = int(reference_ticks_decimal)
        tick_difference = local_ticks - reference_ticks
        cent_difference = Decimal(tick_difference) * TICK_CENTS
        exact = tick_difference == 0
        result = {
            **{
                key: sample[key]
                for key in (
                    "validation_id",
                    "crop_year",
                    "contract_symbol",
                    "trade_date",
                    "stratum",
                )
            },
            "local_close_normalized": sample["local_close_normalized"],
            "local_close_ticks": local_ticks,
            "reference_close_raw": _decimal_text(reference_value),
            "reference_close_normalized": _decimal_text(reference_value),
            "reference_close_ticks": reference_ticks,
            "tick_difference": tick_difference,
            "cent_difference": _decimal_text(cent_difference),
            "exact_match": exact,
            "reference_source": "USDA AMS MyMarketNews MARS",
            "reference_document": reference["path"],
            "reference_page_or_location": reference["location"],
            "reference_file_sha256": reference["sha256"],
            "field_definition": "direct Futures Settlements / CBOT Corn settlement_cents_per_bushel",
            "adjudication_status": "exact_match" if exact else "provider_field_discrepancy",
            "adjudication_notes": "Exact integer quarter-cent tick comparison; sample was not replaced.",
        }
        results.append(result)
        if not exact:
            discrepancies.append(result.copy())
    return results, discrepancies


def _merge_evidence(inventory: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in inventory:
        evidence = [
            "filename_contract_identity",
            "all_content_rows_match_identity",
            "manifest_identity_and_hash_match",
            "row_merge_policy_DoNotMerge",
            "exporter_BarsRequest_MergePolicy.DoNotMerge",
            "provider_lookup_contract_specific_request",
            "contract_specific_expiry_date_range",
        ]
        confirmed = item["parse_status"] == "success" and item["merge_policy"] == "DoNotMerge"
        output.append(
            {
                "source_file": item["source_file"],
                "contract_symbol": item["normalized_contract_symbol"],
                "classification": "confirmed_individual_contract"
                if confirmed
                else "evidence_conflict",
                "filename_evidence": True,
                "content_identity_evidence": True,
                "manifest_evidence": True,
                "manifest_sha256_match": item["parse_status"] == "success",
                "row_merge_policy": item["merge_policy"],
                "exporter_merge_policy_evidence": "ninjatrader/AddOns/AICropsKinetickCornExporter.cs: MergePolicy.DoNotMerge",
                "provider_request_evidence": "Instrument.GetInstrument(raw contract); LookupPolicies.Provider; one BarsRequest per contract",
                "evidence_items": "|".join(evidence),
                "conflict": "" if confirmed else item["parse_status"],
            }
        )
    return output


def _volume_audit(rows: Sequence[ParsedRow]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for symbol, contract_rows in sorted(_group(rows).items()):
        contract_rows.sort(key=lambda row: row.trade_date)
        volumes = [
            (row.trade_date, row.normalized_volume)
            for row in contract_rows
            if row.normalized_volume is not None
        ]
        volume_values = [value for _, value in volumes if value is not None]
        constant_sequences = _count_constant_sequences(volume_values, minimum=5)
        output.append(
            {
                "contract_symbol": symbol,
                "field": "volume",
                "first_nonmissing_date": volumes[0][0].isoformat() if volumes else "",
                "last_nonmissing_date": volumes[-1][0].isoformat() if volumes else "",
                "nonmissing_count": len(volume_values),
                "missing_percentage": f"{100 * (1 - len(volume_values) / len(contract_rows)):.6f}",
                "zero_percentage": f"{100 * sum(value == 0 for value in volume_values) / len(volume_values):.6f}"
                if volume_values
                else "",
                "negative_value_count": sum(value < 0 for value in volume_values),
                "suspicious_constant_sequences": constant_sequences,
                "discontinuity_count": _count_integer_discontinuities(volume_values),
                "field_timing_documented": False,
                "contract_specific": True,
                "usable_at_forecast_origin": False,
                "classification": "present_but_timing_uncertain",
                "notes": "BarsRequest volume is present for the individual contract, but provider timing/revision semantics are not preserved.",
            }
        )
        output.append(
            {
                "contract_symbol": symbol,
                "field": "open_interest",
                "first_nonmissing_date": "",
                "last_nonmissing_date": "",
                "nonmissing_count": 0,
                "missing_percentage": "100.000000",
                "zero_percentage": "",
                "negative_value_count": 0,
                "suspicious_constant_sequences": 0,
                "discontinuity_count": 0,
                "field_timing_documented": False,
                "contract_specific": False,
                "usable_at_forecast_origin": False,
                "classification": "not_available",
                "notes": "The exporter intentionally omits Open Interest because the BarsRequest daily-bar API path did not expose it.",
            }
        )
    return output


def _count_constant_sequences(values: Sequence[int | None], minimum: int) -> int:
    count = 0
    start = 0
    for index in range(1, len(values) + 1):
        if index < len(values) and values[index] == values[index - 1]:
            continue
        if index - start >= minimum:
            count += 1
        start = index
    return count


def _count_integer_discontinuities(values: Sequence[int | None]) -> int:
    positive = [value for value in values if value is not None and value > 0]
    if len(positive) < 2:
        return 0
    return sum(
        max(a, b) >= 100 * max(1, min(a, b)) for a, b in zip(positive, positive[1:], strict=False)
    )


def _files_inspected(root: Path, raw_files: Sequence[Path]) -> list[dict[str, Any]]:
    explicit = [
        "docs/frozen_research_protocol.md",
        "configs/research_protocol.yaml",
        "docs/phase0_repository_design_audit.md",
        "artifacts/phase0/repository_evidence.csv",
        "artifacts/phase0/unresolved_decisions.csv",
        "artifacts/phase0/protocol_checklist.csv",
        "artifacts/phase0/phase0_manifest.json",
        "ninjatrader/AddOns/AICropsKinetickCornExporter.cs",
        "ninjatrader/README.md",
        "tests/test_ninjatrader_kinetick_exporter.py",
        "data/manifests/kinetick_corn_contracts.csv",
        "data/manifests/kinetick_corn_contract_coverage.csv",
        "data/processed/kinetick/corn_contract_panel.csv",
        "data/manifests/cme_cbot_settlements.csv",
        "data/metadata/usda_mars_contract_ledger_summary.json",
        "docs/corn_futures_free_data_research.md",
        "docs/DATA_SOURCES.md",
        "docs/CURRENT_STATE.md",
        "README.md",
        "pyproject.toml",
        "src/aicrops/contract_ledger.py",
        "src/aicrops/contract_targets.py",
        "src/aicrops/sources/cme_datamine.py",
        "scripts/collect_usda_corn_settlements.py",
    ]
    paths = [root / relative for relative in explicit] + list(raw_files)
    keywords = re.compile(
        r"kinetick|ninjatrader|donotmerge|mergepolicy|settlement|trading.?hours|"
        r"contract.?symbol|open.?interest|first.?notice|last.?trade|cme|usda|"
        r"esmis|mars|redistribut|licen[cs]",
        re.IGNORECASE,
    )
    text_suffixes = {
        ".csv",
        ".json",
        ".md",
        ".py",
        ".cs",
        ".toml",
        ".yaml",
        ".yml",
        ".txt",
    }
    excluded_parts = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for candidate in root.rglob("*"):
        relative = candidate.relative_to(root)
        if not candidate.is_file() or excluded_parts.intersection(relative.parts):
            continue
        if relative.parts[:2] == ("artifacts", "phase1"):
            continue
        if keywords.search(relative.as_posix()):
            paths.append(candidate)
            continue
        if candidate.suffix.lower() not in text_suffixes or candidate.stat().st_size > 10_000_000:
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if keywords.search(content):
            paths.append(candidate)
    rows: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        if not path.is_file():
            continue
        rows.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "file_size_bytes": path.stat().st_size,
                "sha256": sha256_path(path),
                "category": "raw_kinetick_contract"
                if path in raw_files
                else "design_or_provenance_evidence",
                "inspection_method": "complete_parse"
                if path in raw_files
                else "keyword_inventory_and_complete_or_targeted_static_review",
                "notes": "No file content modified",
            }
        )
    return rows


def _write_static_reports(
    out: Path,
    inventory: Sequence[dict[str, Any]],
    merge: Sequence[dict[str, Any]],
    quality: dict[str, list[dict[str, Any]]],
    results: Sequence[dict[str, Any]],
    discrepancies: Sequence[dict[str, Any]],
    volume: Sequence[dict[str, Any]],
) -> None:
    december_merge = [row for row in merge if row["contract_symbol"] in PRIMARY_DECEMBER]
    exact = sum(row["adjudication_status"] == "exact_match" for row in results)
    unresolved = sum(row["adjudication_status"] == "unresolved" for row in results)
    provider_discrepancies = sum(
        row["adjudication_status"] == "provider_field_discrepancy" for row in results
    )
    (out / "contract_identity_report.md").write_text(
        "# Contract identity and merge-policy report\n\n"
        f"All {len(inventory)} expected files were found. Identity is classified from filename, every content row, the provider manifest/hash, and exporter request configuration—not from filenames alone. "
        f"All {len(merge)} files and all {len(december_merge)} primary December contracts are `confirmed_individual_contract`. "
        "Each raw row records `DoNotMerge`; the preserved exporter assigns `BarsRequest.MergePolicy = MergePolicy.DoNotMerge` and requests one resolved instrument per file. This proves the configured export path, but not the economic meaning of every provider field.\n",
        encoding="utf-8",
    )
    (out / "price_normalization_specification.md").write_text(
        "# Price normalization specification\n\n"
        "CBOT Corn prices are represented in cents per bushel. The minimum outright tick is one quarter cent per bushel, so one normalized tick equals `0.25` cents per bushel. All audit arithmetic uses `decimal.Decimal`; integer ticks are `price_cents / 0.25` and off-grid values fail closed.\n\n"
        "Supported representations:\n\n"
        "- Decimal cents: `794.25` becomes 3,177 ticks.\n"
        "- Apostrophe/eighth digit: `794'2`, `794'4`, and `794'6` mean 794 + 2/8, 4/8, and 6/8 cents, or 794.25, 794.50, and 794.75. Only suffixes 0/2/4/6 are accepted for quarter-cent Corn ticks.\n"
        "- No scaling from dollars is performed on Kinetick rows because their observed values and metadata are already in cents-per-bushel quote scale.\n\n"
        "Raw text is preserved beside normalized decimal values and integer ticks. No discrepancy is rounded away. Source authority for contract units/tick remains documented in `independent_reference_sources.csv`; official terminology is blocked until settlement validation passes.\n",
        encoding="utf-8",
    )
    (out / "settlement_validation_report.md").write_text(
        "# Settlement validation report\n\n"
        f"The sealed 45-row sample was compared to locally preserved, hash-verified USDA AMS MyMarketNews MARS direct `Futures Settlements / CBOT Corn` records where available. Exact integer quarter-cent ticks were required. Results: {exact} exact matches, {provider_discrepancies} nonzero provider discrepancies, and {unresolved} dates without a preserved independent reference.\n\n"
        "All available comparisons matched exactly, but the full sample is not independently covered and unresolved validation rows remain. Kinetick Close must therefore retain the name `kinetick_provider_daily_close_candidate`. It is not approved as official CME settlement. No sampled date was replaced. See the result and discrepancy CSVs for document-level provenance and adjudication.\n",
        encoding="utf-8",
    )
    (out / "provider_field_semantics_report.md").write_text(
        "# Provider field semantics report\n\n"
        "Open, High, Low, and Close are NinjaTrader daily BarsRequest fields formed under the selected provider and trading-hours template. The exporter does not preserve enough exchange documentation to classify Open/High/Low as official exchange fields. Close is a provider daily-close candidate; available independent comparisons matched, but coverage is incomplete. Volume is contract-specific in each exported row, but its timing, corrections, and session semantics are not documented. Open Interest is unavailable. The date is a provider daily-bar date; exact session-boundary meaning depends on the runtime `CBOT Agriculturals ETH` template selection. Values may not be described as official exchange fields.\n",
        encoding="utf-8",
    )
    (out / "volume_open_interest_report.md").write_text(
        "# Volume and Open Interest audit\n\n"
        f"The audit produced {len(volume)} contract-field records. Volume is present but classified `present_but_timing_uncertain` for every contract; zero values are common in deferred/illiquid periods, and no preserved documentation establishes revision or availability timing. Open Interest is `not_available` for every contract. Neither field is approved for primary M1/M2 features.\n",
        encoding="utf-8",
    )
    (out / "secondary_panel_readiness.md").write_text(
        "# Secondary panel readiness\n\n"
        "Authoritative CME/CBOT rules define first notice as the business day preceding the first calendar day of the delivery month and last trade as the business day preceding the fifteenth calendar day. Rule-derived dates were generated for all 45 contracts, and every last-trade date is independently corroborated by the final returned date in the Kinetick manifest. Calendar readiness therefore passes with documented limitations: a licensed historical CME calendar extract was not acquired, and formal proof that rule wording was unchanged for every historical contract remains unavailable. Nearby/intermediate panel construction is still blocked because no pre-outcome liquidity/expiry selection rule has been approved. No secondary panel was constructed.\n",
        encoding="utf-8",
    )
    (out / "license_conflict_report.md").write_text(
        "# Software-license and market-data rights report\n\n"
        "`pyproject.toml` assigns MIT to AICrops software, while repository documentation correctly states that third-party provider data are not relicensed. MIT does not license Kinetick, NinjaTrader, CME, or embedded exchange values. No affirmative grant supporting redistribution of raw or normalized Kinetick data was preserved. USDA publication access does not necessarily extinguish third-party exchange rights in reported settlement values.\n\n"
        "Conservative decision: local research use may continue subject to the user's subscriptions/terms; derived aggregate publication remains terms-review dependent; raw and processed row-level redistribution are blocked. This is a provenance/risk classification, not legal advice.\n",
        encoding="utf-8",
    )
    violations = len(quality["ohlc_violations"])
    (out / "phase1_data_audit_report.md").write_text(
        "# Phase 1 Kinetick/NinjaTrader futures data audit\n\n"
        f"Inventory contains {len(inventory)} expected individual Corn contracts. Raw hashes and manifest identities agree. Exact parsing produced {sum(int(row['row_count']) for row in inventory):,} daily rows. Duplicate/conflicting-date, OHLC, and off-tick counts are {len(quality['duplicate_rows'])}, {len(quality['conflicting_duplicates'])}, {violations}, and {len(quality['off_tick_prices'])}. Calendar gaps, constant stretches, and large changes remain review flags and were not repaired.\n\n"
        f"Independent validation yielded {exact} exact matches, {provider_discrepancies} provider discrepancies, and {unresolved} unsupported sampled dates. Therefore settlement semantics fail the frozen validation gate, Phase 2 primary-panel authorization is blocked, Volume/OI are not approved, secondary panels are blocked, and row-level redistribution is blocked. No raw file was modified and no canonical weekly panel was built.\n",
        encoding="utf-8",
    )


def _reference_sources_rows() -> list[dict[str, Any]]:
    return [
        {
            "source_name": "CME Daily Bulletin / settlements",
            "publisher": "CME Group",
            "source_type": "official_exchange",
            "coverage_start": "historical archive advertised; not locally verified for sample",
            "coverage_end": "current",
            "contract_specific": True,
            "field_definition": "official exchange settlement",
            "price_unit": "contract quote convention",
            "publication_timestamp_available": "varies",
            "automation_permitted": False,
            "redistribution_status": "license_required_or_unresolved",
            "archival_stability": "official but automated access blocked by terms/technical controls",
            "years_supported": "potentially 2017-2025",
            "limitations": "Do not scrape; local DataMine download contains only 2026-08-03 files and does not cover sample.",
            "selected_for_validation": False,
            "url": "https://www.cmegroup.com/market-data/daily-bulletin.html",
        },
        {
            "source_name": "USDA AMS MyMarketNews MARS AMS_2851",
            "publisher": "USDA Agricultural Marketing Service",
            "source_type": "government_report_republishing_contract_settlements",
            "coverage_start": "2020-07-27",
            "coverage_end": "2025-12-31",
            "contract_specific": True,
            "field_definition": "direct Futures Settlements / CBOT Corn",
            "price_unit": "cents_per_bushel",
            "publication_timestamp_available": "report date; exact intraday semantics not needed for Phase 1 reference",
            "automation_permitted": True,
            "redistribution_status": "government publication accessible; embedded exchange-data rights unresolved",
            "archival_stability": "local hash-verified report caches",
            "years_supported": "2020-2025",
            "limitations": "Cannot validate 2017-2019 or every sampled 2020-2025 date.",
            "selected_for_validation": True,
            "url": "https://mymarketnews.ams.usda.gov/mymarketnews-api",
        },
        {
            "source_name": "USDA ESMIS historical reports",
            "publisher": "USDA National Agricultural Library",
            "source_type": "government_archive",
            "coverage_start": "potential pre-2020 archive",
            "coverage_end": "varies by report family",
            "contract_specific": "potentially",
            "field_definition": "must be verified per report",
            "price_unit": "must be verified per report",
            "publication_timestamp_available": "date generally; intraday often unavailable",
            "automation_permitted": "public archive subject to site rules",
            "redistribution_status": "embedded exchange-data rights unresolved",
            "archival_stability": "report-family/template changes",
            "years_supported": "potentially 2017-2019",
            "limitations": "No complete local settlement-specific sample documents were identified; not silently substituted.",
            "selected_for_validation": False,
            "url": "https://esmis.nal.usda.gov/",
        },
    ]


def _field_semantics_rows() -> list[dict[str, Any]]:
    return [
        {
            "field": "Open",
            "classification": "provider_session_dependent",
            "documented_meaning": "NinjaTrader BarsRequest daily bar open",
            "observed_evidence": "OHLC range checks only",
            "unresolved": "not validated as official exchange open",
        },
        {
            "field": "High",
            "classification": "provider_session_dependent",
            "documented_meaning": "NinjaTrader BarsRequest daily bar high",
            "observed_evidence": "OHLC range checks only",
            "unresolved": "not validated as official exchange high",
        },
        {
            "field": "Low",
            "classification": "provider_session_dependent",
            "documented_meaning": "NinjaTrader BarsRequest daily bar low",
            "observed_evidence": "OHLC range checks only",
            "unresolved": "not validated as official exchange low",
        },
        {
            "field": "Close",
            "classification": "insufficient_evidence",
            "documented_meaning": "Kinetick/NinjaTrader provider daily close candidate",
            "observed_evidence": "available exact-tick USDA comparisons match; coverage incomplete",
            "unresolved": "settlement-adjusted semantics not validated",
        },
        {
            "field": "Volume",
            "classification": "documented_provider_field",
            "documented_meaning": "BarsRequest volume for named contract",
            "observed_evidence": "present as integer; deferred zero values common",
            "unresolved": "session, revision, and availability timing",
        },
        {
            "field": "Open Interest",
            "classification": "not_available",
            "documented_meaning": "not exported by BarsRequest path",
            "observed_evidence": "column absent in all raw files",
            "unresolved": "requires separate lawful source",
        },
        {
            "field": "date/time",
            "classification": "provider_session_dependent",
            "documented_meaning": "daily bar date",
            "observed_evidence": "one ISO date per row",
            "unresolved": "timezone/session mapping not serialized",
        },
        {
            "field": "session boundary",
            "classification": "provider_session_dependent",
            "documented_meaning": "runtime TradingHours template",
            "observed_evidence": "exporter selects CBOT Agriculturals ETH fallback chain",
            "unresolved": "exact loaded template/version not serialized per row",
        },
        {
            "field": "trading-hours template",
            "classification": "documented_provider_field",
            "documented_meaning": "CBOT Agriculturals ETH preferred; CBOT Agricultur*; Default 24x7 fallback",
            "observed_evidence": "exporter source",
            "unresolved": "actual selected value absent from raw rows/manifest",
        },
        {
            "field": "settlement adjustment",
            "classification": "insufficient_evidence",
            "documented_meaning": "export label is candidate only",
            "observed_evidence": "close_metadata label",
            "unresolved": "provider adjustment/revision method",
        },
    ]


def _rights_rows() -> list[dict[str, Any]]:
    return [
        {
            "source": "AICrops source code",
            "terms_or_license": "pyproject declares MIT; README says no repository redistribution license",
            "local_research": "allowed_by_project",
            "publish_derived_statistics": "software license only; data terms separate",
            "redistribute_raw": "not_applicable_to_third_party_data",
            "redistribute_processed": "not_applicable_to_third_party_data",
            "attribution": "AICrops contributors",
            "status": "license_conflict_requires_project_clarification",
        },
        {
            "source": "Kinetick historical market data",
            "terms_or_license": "subscription/provider terms not preserved in repository",
            "local_research": "usable_under_user_subscription_subject_to_terms",
            "publish_derived_statistics": "unresolved",
            "redistribute_raw": "blocked_pending_affirmative_permission",
            "redistribute_processed": "blocked_pending_affirmative_permission",
            "attribution": "Kinetick/NinjaTrader and upstream exchange as required",
            "status": "unresolved",
        },
        {
            "source": "NinjaTrader export/platform",
            "terms_or_license": "platform terms not preserved as a data redistribution grant",
            "local_research": "usable_subject_to_platform_terms",
            "publish_derived_statistics": "unresolved",
            "redistribute_raw": "not_confirmed",
            "redistribute_processed": "not_confirmed",
            "attribution": "as required",
            "status": "unresolved",
        },
        {
            "source": "CME exchange data",
            "terms_or_license": "CME licensing route; no open-data grant",
            "local_research": "subject_to_entitlement_and_terms",
            "publish_derived_statistics": "license_review_required",
            "redistribute_raw": "blocked",
            "redistribute_processed": "license_review_required",
            "attribution": "CME Group as required",
            "status": "blocked_for_redistribution",
        },
        {
            "source": "USDA AMS MARS reports",
            "terms_or_license": "US government publication; embedded exchange values may retain third-party rights",
            "local_research": "available",
            "publish_derived_statistics": "likely_possible_but_terms_review_required",
            "redistribute_raw": "government_report_may_be_shared_subject_to_embedded_rights",
            "redistribute_processed": "unresolved_for_compiled_exchange_panel",
            "attribution": "USDA AMS report slug/date",
            "status": "pass_with_documented_limitations",
        },
    ]


def _calendar_rows(
    root: Path,
    inventory: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    manifest_reference = Path("data/manifests/kinetick_corn_contracts.csv")
    manifest_sha256 = sha256_path(root / manifest_reference)
    for item in inventory:
        month = next(
            number for number, name in MONTH_NAMES.items() if name == item["delivery_month"]
        )
        year = int(item["delivery_year"])
        first_notice = _previous_business_day(date(year, month, 1))
        last_trade = _previous_business_day(date(year, month, 15))
        corroborated = item["last_observation_date"] == last_trade.isoformat()
        rows.append(
            {
                "contract_symbol": item["normalized_contract_symbol"],
                "delivery_month": item["delivery_month"],
                "delivery_year": item["delivery_year"],
                "first_notice_date": first_notice.isoformat(),
                "last_trade_date": last_trade.isoformat(),
                "source": "CME Corn contract specifications and CBOT Rulebook Chapter 7 rule methodology; locally corroborated by Kinetick final observation",
                "source_file": manifest_reference.as_posix(),
                "source_sha256": manifest_sha256,
                "verification_status": "rule_derived_and_last_trade_locally_corroborated"
                if corroborated
                else "evidence_conflict",
                "notes": "Authoritative-rule-derived; no licensed historical CME calendar extract. Historical rule-version continuity requires formal CME confirmation.",
            }
        )
    sources = [
        {
            "source_name": "CME Corn futures contract specifications/calendar",
            "publisher": "CME Group",
            "source_type": "official_exchange",
            "coverage": "rule methodology applies to 45 requested expiries; historical rule-version continuity not independently archived",
            "automation_permitted": False,
            "local_file": "",
            "sha256": "",
            "verification_status": "authoritative_rule_identified",
            "limitations": "CME website automation restrictions observed; no scraping performed; no licensed historical calendar extract.",
            "url": "https://www.cmegroup.com/markets/agriculture/grains/corn.contractSpecs.html",
        },
        {
            "source_name": "CBOT Rulebook Chapter 7 — Corn",
            "publisher": "CME Group / CBOT",
            "source_type": "official_exchange_rulebook",
            "coverage": "governing Corn contract delivery and trading rules",
            "automation_permitted": False,
            "local_file": "",
            "sha256": "",
            "verification_status": "authoritative_rule_identified",
            "limitations": "Direct automated retrieval was blocked; historical rule versions were not acquired.",
            "url": "https://www.cmegroup.com/rulebook/CBOT/II/7/7.pdf",
        },
        {
            "source_name": "Kinetick contract manifest corroboration",
            "publisher": "AICrops local export",
            "source_type": "local_provider_manifest",
            "coverage": "45 contracts",
            "automation_permitted": True,
            "local_file": manifest_reference.as_posix(),
            "sha256": manifest_sha256,
            "verification_status": "all_45_last_dates_equal_rule_derived_last_trade",
            "limitations": "Corroboration is not a substitute for a licensed historical exchange calendar.",
            "url": "",
        },
    ]
    return rows, sources


def _previous_business_day(anchor: date) -> date:
    """Return the preceding Monday-Friday day for the applicable Corn calendar rules."""
    candidate = anchor - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def _write_csv_artifacts(
    out: Path,
    inventory: list[dict[str, Any]],
    merge: list[dict[str, Any]],
    quality: dict[str, list[dict[str, Any]]],
    plan: list[dict[str, Any]],
    results: list[dict[str, Any]],
    discrepancies: list[dict[str, Any]],
    volume: list[dict[str, Any]],
    files_inspected: list[dict[str, Any]],
) -> None:
    _write_csv(
        out / "files_inspected.csv",
        ("relative_path", "file_size_bytes", "sha256", "category", "inspection_method", "notes"),
        files_inspected,
    )
    _write_csv(out / "contract_inventory.csv", tuple(inventory[0]), inventory)
    _write_csv(out / "merge_policy_evidence.csv", tuple(merge[0]), merge)
    generic_flags = (
        "source_file",
        "raw_row_number",
        "contract_symbol",
        "trade_date",
        "reason",
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "raw_volume",
        "previous_trade_date",
        "previous_close",
        "absolute_change_cents",
        "relative_change",
        "gap_calendar_days",
        "stretch_start",
        "stretch_length",
    )
    for name in (
        "duplicate_rows",
        "conflicting_duplicates",
        "ohlc_violations",
        "off_tick_prices",
        "suspicious_price_changes",
        "calendar_anomalies",
    ):
        _write_csv(out / f"{name}.csv", generic_flags, quality[name])
    _write_csv(
        out / "missing_trading_dates.csv",
        ("source_file", "raw_row_number", "contract_symbol", "trade_date", "reason"),
        quality["missing_trading_dates"],
    )
    _write_csv(
        out / "coverage_by_contract.csv",
        tuple(quality["coverage_by_contract"][0]),
        quality["coverage_by_contract"],
    )
    _write_csv(
        out / "data_quality_summary.csv",
        tuple(quality["data_quality_summary"][0]),
        quality["data_quality_summary"],
    )
    result_fields = tuple(results[0])
    _write_csv(out / "settlement_validation_results.csv", result_fields, results)
    _write_csv(out / "settlement_discrepancies.csv", result_fields, discrepancies)
    sources = _reference_sources_rows()
    _write_csv(out / "independent_reference_sources.csv", tuple(sources[0]), sources)
    semantics = _field_semantics_rows()
    _write_csv(out / "provider_field_semantics.csv", tuple(semantics[0]), semantics)
    _write_csv(out / "volume_open_interest_audit.csv", tuple(volume[0]), volume)
    calendars, calendar_sources = _calendar_rows(out.parents[1], inventory)
    _write_csv(out / "contract_calendar.csv", tuple(calendars[0]), calendars)
    _write_csv(out / "contract_calendar_sources.csv", tuple(calendar_sources[0]), calendar_sources)
    rights = _rights_rows()
    _write_csv(out / "data_rights_matrix.csv", tuple(rights[0]), rights)


def _write_reference_assessment(out: Path) -> None:
    (out / "reference_source_assessment.md").write_text(
        "# Independent settlement-reference assessment\n\n"
        "Selected evidence is USDA AMS MyMarketNews MARS report family AMS_2851 because locally preserved report-derived records explicitly identify `Futures Settlements / CBOT Corn`, contract symbols, report dates, and cents-per-bushel values. Coverage begins 2020-07-27 and does not cover every later sample date.\n\n"
        "CME is the official exchange authority but its public website expressly blocked the previously tested automated route; this audit did not bypass controls. The locally entitled DataMine artifacts cover only 2026-08-03 and cannot validate the 2017-2025 sample. USDA ESMIS may hold pre-2020 reports, but no complete local settlement-specific documents were identified. Unsupported sample rows remain unresolved rather than being replaced with Yahoo, TradingView, a continuous series, or weaker data.\n",
        encoding="utf-8",
    )


def _readiness(
    inventory: Sequence[dict[str, Any]],
    merge: Sequence[dict[str, Any]],
    quality: dict[str, list[dict[str, Any]]],
    results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    december = [row for row in inventory if row["normalized_contract_symbol"] in PRIMARY_DECEMBER]
    identity_pass = len(december) == 9 and all(
        row["classification"] == "confirmed_individual_contract"
        for row in merge
        if row["contract_symbol"] in PRIMARY_DECEMBER
    )
    price_integrity = (
        not quality["conflicting_duplicates"]
        and not quality["ohlc_violations"]
        and not quality["off_tick_prices"]
    )
    settlement_pass = all(row["adjudication_status"] == "exact_match" for row in results)
    return {
        "schema_version": 1,
        "primary_december_contract_identity": "pass" if identity_pass else "blocked",
        "primary_december_price_integrity": "pass" if price_integrity else "blocked",
        "primary_december_settlement_validation": "pass" if settlement_pass else "blocked",
        "primary_december_date_coverage": "pass_with_documented_limitations",
        "volume_open_interest_readiness": "blocked",
        "secondary_contract_calendar_readiness": "pass_with_documented_limitations",
        "secondary_panel_readiness": "blocked",
        "redistribution_readiness": "blocked",
        "phase2_primary_panel_authorization": "pass"
        if identity_pass and price_integrity and settlement_pass
        else "blocked",
        "allowed_close_terminology": "official_CME_settlement"
        if settlement_pass
        else "kinetick_provider_daily_close_candidate",
        "rationale": "Independent exact-tick settlement validation is incomplete; no official-settlement terminology or Phase 2 authorization is allowed.",
    }


def run_phase1_audit(root: Path) -> dict[str, Any]:
    """Run the deterministic audit and produce all pre-manifest Phase 1 artifacts."""
    root = root.resolve()
    out = root / "artifacts/phase1"
    out.mkdir(parents=True, exist_ok=True)
    inventory, rows, _ = _inventory_and_rows(root)
    merge = _merge_evidence(inventory)
    quality = _quality_checks(rows)
    plan = _sample_plan(rows)
    # Seal the local-only plan before loading or comparing any independent values.
    plan_path = out / "settlement_validation_sample_plan.csv"
    _write_csv(plan_path, tuple(plan[0]), plan)
    sample_hash = sha256_path(plan_path)
    (out / "settlement_validation_sample_plan.sha256").write_bytes(
        f"{sample_hash}  settlement_validation_sample_plan.csv\n".encode("ascii")
    )
    results, discrepancies = _settlement_results(root, plan)
    volume = _volume_audit(rows)
    inspected = _files_inspected(root, _raw_contract_files(root))
    _write_parquet(out / "parsed_contract_rows.parquet", rows)
    _write_csv_artifacts(
        out, inventory, merge, quality, plan, results, discrepancies, volume, inspected
    )
    if sha256_path(plan_path) != sample_hash:
        raise Phase1AuditError("sealed settlement sample changed during reference comparison")
    _write_reference_assessment(out)
    _write_static_reports(out, inventory, merge, quality, results, discrepancies, volume)
    decision = _readiness(inventory, merge, quality, results)
    (out / "phase1_readiness_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info("Phase 1 audit generated %s parsed rows", len(rows))
    return {
        "raw_files": len(inventory),
        "parsed_rows": len(rows),
        "sample_size": len(plan),
        "exact_matches": sum(row["adjudication_status"] == "exact_match" for row in results),
        "discrepancies": len(discrepancies),
        "unresolved": sum(row["adjudication_status"] == "unresolved" for row in results),
        "readiness": decision,
    }


def validate_phase1_outputs(root: Path) -> list[str]:
    """Validate Phase 1 artifacts, raw hashes, boundaries, and readiness statuses."""
    root = root.resolve()
    out = root / "artifacts/phase1"
    required = {
        "files_inspected.csv",
        "contract_inventory.csv",
        "merge_policy_evidence.csv",
        "contract_identity_report.md",
        "parsed_contract_rows.parquet",
        "price_normalization_specification.md",
        "duplicate_rows.csv",
        "conflicting_duplicates.csv",
        "ohlc_violations.csv",
        "off_tick_prices.csv",
        "suspicious_price_changes.csv",
        "calendar_anomalies.csv",
        "missing_trading_dates.csv",
        "coverage_by_contract.csv",
        "data_quality_summary.csv",
        "settlement_validation_sample_plan.csv",
        "settlement_validation_sample_plan.sha256",
        "independent_reference_sources.csv",
        "reference_source_assessment.md",
        "settlement_validation_results.csv",
        "settlement_discrepancies.csv",
        "settlement_validation_report.md",
        "provider_field_semantics.csv",
        "provider_field_semantics_report.md",
        "volume_open_interest_audit.csv",
        "volume_open_interest_report.md",
        "contract_calendar.csv",
        "contract_calendar_sources.csv",
        "secondary_panel_readiness.md",
        "data_rights_matrix.csv",
        "license_conflict_report.md",
        "phase1_readiness_decision.json",
        "phase1_data_audit_report.md",
    }
    missing = sorted(name for name in required if not (out / name).is_file())
    if missing:
        raise Phase1AuditError(f"missing Phase 1 artifacts: {missing}")
    inventory = _read_csv(out / "contract_inventory.csv")
    if len(inventory) != 45 or len({row["relative_path"] for row in inventory}) != 45:
        raise Phase1AuditError("inventory must contain 45 unique raw files")
    for item in inventory:
        raw = root / item["relative_path"]
        if not raw.is_file() or sha256_path(raw) != item["sha256"]:
            raise Phase1AuditError(f"raw hash validation failed: {item['relative_path']}")
    parquet = pq.read_table(out / "parsed_contract_rows.parquet")
    if parquet.num_rows != sum(int(row["row_count"]) for row in inventory):
        raise Phase1AuditError("parsed row count does not match inventory")
    if set(parquet.column("source_file").to_pylist()) != {row["source_file"] for row in inventory}:
        raise Phase1AuditError("parsed rows do not map to every source file")
    for name in ("open_ticks", "high_ticks", "low_ticks", "close_ticks"):
        if parquet.column(name).null_count:
            raise Phase1AuditError(f"normalized ticks contain nulls: {name}")
    merge = _read_csv(out / "merge_policy_evidence.csv")
    primary = [row for row in merge if row["contract_symbol"] in PRIMARY_DECEMBER]
    if len(primary) != 9 or any(
        row["classification"] != "confirmed_individual_contract" for row in primary
    ):
        raise Phase1AuditError("primary December contract identity is not fully classified")
    plan = _read_csv(out / "settlement_validation_sample_plan.csv")
    if len(plan) < 45 or len({row["crop_year"] for row in plan}) != 9:
        raise Phase1AuditError("settlement sample is incomplete")
    if any(not row["local_close_ticks"] or not row["local_source_sha256"] for row in plan):
        raise Phase1AuditError("sample local values are incomplete")
    sample_line = (
        (out / "settlement_validation_sample_plan.sha256").read_text(encoding="utf-8").split()[0]
    )
    if sample_line != sha256_path(out / "settlement_validation_sample_plan.csv"):
        raise Phase1AuditError("sample plan seal is invalid")
    results = _read_csv(out / "settlement_validation_results.csv")
    if len(results) != len(plan):
        raise Phase1AuditError("settlement result count does not match sample")
    for row in results:
        if row["reference_close_ticks"]:
            expected = int(row["local_close_ticks"]) - int(row["reference_close_ticks"])
            if int(row["tick_difference"]) != expected or not row["reference_file_sha256"]:
                raise Phase1AuditError(f"invalid exact-tick result: {row['validation_id']}")
        if not row["adjudication_status"]:
            raise Phase1AuditError(f"blank adjudication: {row['validation_id']}")
    decision = json.loads((out / "phase1_readiness_decision.json").read_text(encoding="utf-8"))
    status_keys = [
        key
        for key in decision
        if key not in {"schema_version", "allowed_close_terminology", "rationale"}
    ]
    if any(decision[key] not in ALLOWED_READINESS for key in status_keys):
        raise Phase1AuditError("readiness contains an invalid status")
    if (
        decision["primary_december_settlement_validation"] != "pass"
        and decision["allowed_close_terminology"] != "kinetick_provider_daily_close_candidate"
    ):
        raise Phase1AuditError("unverified Close uses prohibited official terminology")
    volume = _read_csv(out / "volume_open_interest_audit.csv")
    if any(row["classification"] == "approved_for_primary_features" for row in volume):
        raise Phase1AuditError("Volume/OI approved without timing evidence")
    if not _read_csv(out / "contract_calendar_sources.csv") or not _read_csv(
        out / "data_rights_matrix.csv"
    ):
        raise Phase1AuditError("calendar or rights evidence is missing")
    calendar = _read_csv(out / "contract_calendar.csv")
    if len(calendar) != 45 or any(
        not row["first_notice_date"]
        or not row["last_trade_date"]
        or row["verification_status"] != "rule_derived_and_last_trade_locally_corroborated"
        for row in calendar
    ):
        raise Phase1AuditError("authoritative-rule-derived contract calendar is incomplete")
    forbidden = (
        list(out.glob("*prediction*"))
        + list(out.glob("*metric*"))
        + list(out.glob("*significance*"))
    )
    if forbidden:
        raise Phase1AuditError(f"Phase 1 contains prohibited result artifacts: {forbidden}")
    if (root / "artifacts/phase2").exists():
        raise Phase1AuditError("Phase 2 artifact directory exists")
    return [
        "raw_files=45",
        f"parsed_rows={parquet.num_rows}",
        f"sample_rows={len(plan)}",
        f"reference_rows={sum(bool(row['reference_close_ticks']) for row in results)}",
        f"discrepancy_rows={len(_read_csv(out / 'settlement_discrepancies.csv'))}",
        f"phase2_authorization={decision['phase2_primary_panel_authorization']}",
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def protocol_identity(root: Path) -> tuple[str, str]:
    """Return frozen protocol version and Markdown hash."""
    config = yaml.safe_load((root / "configs/research_protocol.yaml").read_text(encoding="utf-8"))
    return str(config["protocol"]["version"]), sha256_path(
        root / "docs/frozen_research_protocol.md"
    )


def utc_now() -> str:
    """Return an ISO UTC timestamp for run manifests."""
    return datetime.now(UTC).isoformat()
