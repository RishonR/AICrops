"""Cutoff-safe trading-day forward targets for weekly research features."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .leakage import LeakageError, assert_leakage_safe


class MultiHorizonError(ValueError):
    """Raised when forward targets cannot satisfy their timing contract."""


def attach_trading_day_targets(
    features: pd.DataFrame,
    finance: pd.DataFrame,
    *,
    horizons: Iterable[int],
    target_contract: str = "yahoo_zc_generic_unadjusted",
) -> pd.DataFrame:
    """Expand weekly feature rows across exact future trading-observation horizons."""
    feature_required = {"feature_cutoff", "availability_time"}
    finance_required = {"date", "close", "availability_time"}
    if missing := feature_required.difference(features.columns):
        raise MultiHorizonError(f"feature table is missing {sorted(missing)}")
    if missing := finance_required.difference(finance.columns):
        raise MultiHorizonError(f"finance table is missing {sorted(missing)}")
    horizon_values = tuple(horizons)
    if (
        not horizon_values
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item <= 0
            for item in horizon_values
        )
        or len(set(horizon_values)) != len(horizon_values)
    ):
        raise MultiHorizonError("horizons must be unique positive integers")
    feature_data = features.copy()
    feature_data["feature_cutoff"] = pd.to_datetime(
        feature_data["feature_cutoff"], utc=True, errors="coerce"
    )
    feature_data["availability_time"] = pd.to_datetime(
        feature_data["availability_time"], utc=True, errors="coerce"
    )
    finance_data = finance.copy()
    finance_data["date"] = pd.to_datetime(finance_data["date"], utc=True, errors="coerce")
    finance_data["availability_time"] = pd.to_datetime(
        finance_data["availability_time"], utc=True, errors="coerce"
    )
    if feature_data[["feature_cutoff", "availability_time"]].isna().any().any():
        raise MultiHorizonError("feature table contains invalid timestamps")
    if finance_data[["date", "availability_time"]].isna().any().any():
        raise MultiHorizonError("finance table contains invalid timestamps")
    if finance_data["date"].duplicated().any():
        raise MultiHorizonError("finance table contains duplicate trading dates")
    if not np.isfinite(finance_data["close"]).all() or (finance_data["close"] <= 0).any():
        raise MultiHorizonError("finance closes must be finite and positive")
    finance_data = finance_data.sort_values("date").reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for feature in feature_data.sort_values("feature_cutoff").to_dict("records"):
        cutoff = pd.Timestamp(feature["feature_cutoff"])
        timely = finance_data.loc[
            (finance_data["date"] <= cutoff)
            & (finance_data["availability_time"] <= cutoff)
        ]
        if timely.empty:
            continue
        base = timely.iloc[-1]
        future = finance_data.loc[finance_data["date"] > cutoff]
        for horizon in horizon_values:
            if len(future) < horizon:
                continue
            target_window = pd.concat(
                [pd.Series([base["date"]]), future.iloc[:horizon]["date"]],
                ignore_index=True,
            )
            if target_window.diff().dropna().gt(pd.Timedelta(days=7)).any():
                continue
            target = future.iloc[horizon - 1]
            row: dict[str, object] = {str(key): value for key, value in feature.items()}
            row.update(
                {
                    "horizon_trading_days": horizon,
                    "target_start": cutoff + pd.Timedelta(1, unit="ns"),
                    "target_end": target["date"],
                    "target_contract": target_contract,
                    "target_return": float(np.log(target["close"] / base["close"])),
                    "target_direction": int(np.sign(target["close"] - base["close"])),
                }
            )
            rows.append(row)
    if not rows:
        raise MultiHorizonError("no complete future targets are available")
    result = pd.DataFrame(rows)
    try:
        assert_leakage_safe(result)
    except LeakageError as error:
        raise MultiHorizonError(f"multi-horizon leakage validation failed: {error}") from error
    return result.sort_values(["feature_cutoff", "horizon_trading_days"]).reset_index(drop=True)
