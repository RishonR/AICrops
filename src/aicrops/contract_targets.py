"""Contract-specific, post-cutoff forward-return target construction."""

from __future__ import annotations

import math
import re

import pandas as pd

_MONTHS = {"H": 3, "K": 5, "N": 7, "U": 9, "Z": 12}
_CONTRACT = re.compile(r"^ZC(?P<month>[HKNUZ])(?P<year>\d{2})$")


def build_contract_targets(
    ledger: pd.DataFrame,
    cutoffs: pd.DatetimeIndex,
    *,
    horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
    minimum_days_to_delivery_month: int = 30,
) -> pd.DataFrame:
    """Build maturity-role targets using future rows of the same identified contract."""
    if minimum_days_to_delivery_month <= 0 or not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons and delivery buffer must be positive")
    frame = ledger.copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.normalize()
    frame = frame.sort_values(["contract", "date"])
    identity = frame["contract"].map(_contract_identity)
    frame["delivery_month"] = [value[0] for value in identity]
    frame["delivery_year"] = [value[1] for value in identity]
    frame["delivery_start"] = pd.to_datetime(
        {"year": frame["delivery_year"], "month": frame["delivery_month"], "day": 1}, utc=True
    )
    rows: list[dict[str, object]] = []
    for raw_cutoff in cutoffs:
        cutoff = pd.Timestamp(raw_cutoff)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        cutoff_available = frame.loc[frame["date"] < cutoff.normalize()]
        eligible = cutoff_available.loc[
            cutoff_available["delivery_start"]
            > cutoff.normalize() + pd.Timedelta(days=minimum_days_to_delivery_month)
        ]
        contracts = (
            eligible[["contract", "delivery_start"]]
            .drop_duplicates()
            .sort_values("delivery_start")["contract"]
            .tolist()
        )
        if len(contracts) < 2:
            continue
        december = next((contract for contract in contracts if contract[2] == "Z"), None)
        roles = {"nearby": contracts[0], "intermediate": contracts[1]}
        if december is not None:
            roles["december_anchor"] = december
        for role, contract in roles.items():
            series = frame.loc[frame["contract"].eq(contract)].sort_values("date")
            prior = series.loc[series["date"] < cutoff.normalize()]
            future = series.loc[series["date"] > cutoff]
            if prior.empty:
                continue
            for horizon in horizons:
                if len(future) <= horizon:
                    continue
                start, end = future.iloc[0], future.iloc[horizon]
                start_price = float(start["settlement_cents_per_bushel"])
                end_price = float(end["settlement_cents_per_bushel"])
                rows.append(
                    {
                        "feature_cutoff": cutoff,
                        "maturity_role": role,
                        "target_contract": contract,
                        "horizon_trading_days": horizon,
                        "finance_settlement": float(prior.iloc[-1]["settlement_cents_per_bushel"]),
                        "target_start": start["date"],
                        "target_end": end["date"],
                        "target_return": math.log(end_price / start_price),
                    }
                )
    return pd.DataFrame(rows)


def _contract_identity(contract: object) -> tuple[int, int]:
    match = _CONTRACT.fullmatch(str(contract))
    if match is None:
        raise ValueError(f"invalid Corn contract identity: {contract}")
    return _MONTHS[match.group("month")], 2000 + int(match.group("year"))
