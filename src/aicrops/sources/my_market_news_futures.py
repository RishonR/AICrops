"""Parse direct CBOT Corn futures settlements from USDA MARS report files."""

from __future__ import annotations

import re
from datetime import date

from .base import SourceValidationError

_MONTH_CODES = {"Mar": "H", "May": "K", "Jul": "N", "Sep": "U", "Dec": "Z"}
_DELIVERY_MONTHS = {"Mar": 3, "May": 5, "Jul": 7, "Sep": 9, "Dec": 12}
_ENTRY = re.compile(r"(?P<price>\d+(?:\.\d+)?) \((?P<month>Mar|May|Jul|Sep|Dec) (?P<year>\d{2})\)")


def parse_corn_futures_settlements(
    text: str, report_date: date, report_slug: str
) -> list[dict[str, float | str]]:
    """Extract one explicit settlement per listed Corn maturity from report text.

    The parser requires the report's ``Futures Settlements`` section and accepts
    only the ``CBOT Corn`` line. Values are retained in cents per bushel exactly
    as reported; no cash-basis inference or continuous-contract construction is
    performed.
    """
    date_tokens = {
        report_date.strftime("%B %d, %Y").replace(" 0", " "),
        report_date.strftime("%m/%d/%Y"),
        f"{report_date.month}/{report_date.day}/{report_date.year}",
    }
    if not any(token in text for token in date_tokens):
        raise SourceValidationError("USDA report date does not match the request")
    slug_matches = set(re.findall(r"viewReport/(\d+)", text))
    canonical_slug = report_slug.removeprefix("AMS_")
    if slug_matches and slug_matches != {canonical_slug}:
        raise SourceValidationError("USDA report slug does not match the request")
    section = text.split("Futures Settlements", maxsplit=1)
    if len(section) != 2:
        raise SourceValidationError("USDA report has no Futures Settlements section")
    corn_match = re.search(
        r"CBOT\s+Corn\s+(?P<curve>.*?)(?=\s+CBOT\s+|\Z)", section[1], flags=re.DOTALL
    )
    if corn_match is None:
        raise SourceValidationError("USDA report has no CBOT Corn futures settlement line")
    records: list[dict[str, float | str]] = []
    contracts: set[str] = set()
    delivery_dates: list[date] = []
    for match in _ENTRY.finditer(corn_match.group("curve")):
        contract = f"ZC{_MONTH_CODES[match.group('month')]}{match.group('year')}"
        if contract in contracts:
            raise SourceValidationError("USDA report contains duplicate Corn maturity")
        contracts.add(contract)
        delivery = date(2000 + int(match.group("year")), _DELIVERY_MONTHS[match.group("month")], 1)
        months_ahead = (delivery.year - report_date.year) * 12 + delivery.month - report_date.month
        if months_ahead < 0 or months_ahead > 18:
            raise SourceValidationError("USDA report contains implausible Corn maturity")
        delivery_dates.append(delivery)
        records.append(
            {
                "date": report_date.isoformat(),
                "contract": contract,
                "settlement_cents_per_bushel": float(match.group("price")),
                "report_slug": report_slug,
            }
        )
    if not records:
        raise SourceValidationError("USDA report has no parseable Corn futures settlement")
    if delivery_dates != sorted(delivery_dates):
        raise SourceValidationError("USDA Corn maturities are not chronologically ordered")
    return records
