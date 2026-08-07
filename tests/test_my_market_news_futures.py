"""Tests for direct Corn futures-settlement parsing from USDA report files."""

from __future__ import annotations

from datetime import date

import pytest

from aicrops.sources import SourceValidationError
from aicrops.sources.my_market_news_futures import parse_corn_futures_settlements
from aicrops.sources.my_market_news_report_file import _extract_text


def test_parse_direct_corn_settlement_curve_with_maturity_identity() -> None:
    text = """
Ohio Daily Grain Bids
OH Dept. of Ag Market News June 25, 2024
Futures Settlements
CBOT Corn 425.50 (Jul 24) 431.75 (Sep 24) 443.00 (Dec 24) 454.00 (Mar 25) 462.25 (May 25)
CBOT Soybeans 1163.25 (Jul 24) 1145.50 (Aug 24)
"""
    records = parse_corn_futures_settlements(text, date(2024, 6, 25), "AMS_2851")

    assert records == [
        {
            "contract": "ZCN24",
            "date": "2024-06-25",
            "report_slug": "AMS_2851",
            "settlement_cents_per_bushel": 425.5,
        },
        {
            "contract": "ZCU24",
            "date": "2024-06-25",
            "report_slug": "AMS_2851",
            "settlement_cents_per_bushel": 431.75,
        },
        {
            "contract": "ZCZ24",
            "date": "2024-06-25",
            "report_slug": "AMS_2851",
            "settlement_cents_per_bushel": 443.0,
        },
        {
            "contract": "ZCH25",
            "date": "2024-06-25",
            "report_slug": "AMS_2851",
            "settlement_cents_per_bushel": 454.0,
        },
        {
            "contract": "ZCK25",
            "date": "2024-06-25",
            "report_slug": "AMS_2851",
            "settlement_cents_per_bushel": 462.25,
        },
    ]


def test_parse_direct_corn_settlement_curve_rejects_missing_or_duplicate_contracts() -> None:
    with pytest.raises(SourceValidationError, match="Corn futures settlement"):
        parse_corn_futures_settlements(
            "June 25, 2024\nFutures Settlements\nCBOT Wheat 1 (Jul 24)",
            date(2024, 6, 25),
            "AMS_2851",
        )
    with pytest.raises(SourceValidationError, match="duplicate"):
        parse_corn_futures_settlements(
            "June 25, 2024\nFutures Settlements\nCBOT Corn 425.50 (Jul 24) 426.00 (Jul 24)",
            date(2024, 6, 25),
            "AMS_2851",
        )


def test_extract_text_accepts_legacy_cp1252_reports() -> None:
    assert _extract_text("Corn bid – final".encode("cp1252")) == "Corn bid – final"


def test_direct_curve_parser_rejects_wrong_report_date_and_implausible_maturity() -> None:
    text = """Ohio Daily Grain Bids June 24, 2024
https://mymarketnews.ams.usda.gov/viewReport/2851
Futures Settlements
CBOT Corn 425.50 (Jul 24) 443.00 (Dec 99)
"""
    with pytest.raises(SourceValidationError, match="report date"):
        parse_corn_futures_settlements(text, date(2024, 6, 25), "2851")
