"""Unit tests for exact Phase 1 futures-audit primitives."""

from decimal import Decimal
from pathlib import Path

import pytest

from aicrops.audit.futures_phase1 import (
    ContractIdentity,
    Phase1AuditError,
    _identity_from_filename,
    _parse_price,
    _previous_business_day,
)


def test_contract_identity_normalizes_ninjatrader_filename() -> None:
    identity = _identity_from_filename(Path("ZC_12_2022_daily.csv"))
    assert identity == ContractIdentity(12, 2022)
    assert identity.instrument == "ZC 12-22"
    assert identity.symbol == "ZCZ22"


@pytest.mark.parametrize(
    ("raw", "expected", "ticks"),
    [
        ("794.25", Decimal("794.25"), 3177),
        ("794'2", Decimal("794.25"), 3177),
        ("794'4", Decimal("794.5"), 3178),
        ("794'6", Decimal("794.75"), 3179),
    ],
)
def test_price_parser_uses_exact_quarter_cent_ticks(
    raw: str, expected: Decimal, ticks: int
) -> None:
    value, actual_ticks, _ = _parse_price(raw)
    assert value == expected
    assert actual_ticks == ticks


def test_price_parser_fails_closed_off_tick() -> None:
    with pytest.raises(Phase1AuditError, match="off the quarter-cent"):
        _parse_price("794.10")


def test_contract_calendar_rule_dates() -> None:
    from datetime import date

    assert _previous_business_day(date(2025, 12, 1)) == date(2025, 11, 28)
    assert _previous_business_day(date(2025, 12, 15)) == date(2025, 12, 12)
