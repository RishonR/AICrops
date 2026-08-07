"""Tests for contract-specific weekly target construction."""

from __future__ import annotations

import pandas as pd

from aicrops.contract_targets import build_contract_targets


def test_build_contract_targets_preserves_contract_across_future_horizon() -> None:
    ledger = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-06-27", "2024-07-01", "2024-07-02", "2024-07-03"] * 2),
            "contract": ["ZCU24"] * 4 + ["ZCZ24"] * 4,
            "settlement_cents_per_bushel": [430, 431, 432, 434, 440, 441, 443, 446],
        }
    )
    result = build_contract_targets(
        ledger,
        pd.to_datetime(["2024-06-28 23:59:59"], utc=True),
        horizons=(1, 2),
        minimum_days_to_delivery_month=30,
    )
    nearby = result.loc[result["maturity_role"].eq("nearby")]
    assert set(nearby["target_contract"]) == {"ZCU24"}
    assert nearby.sort_values("horizon_trading_days")["target_end"].dt.date.astype(
        str
    ).tolist() == [
        "2024-07-02",
        "2024-07-03",
    ]
    assert set(result["maturity_role"]) == {"nearby", "intermediate", "december_anchor"}


def test_future_only_contract_cannot_change_cutoff_maturity_roles() -> None:
    ledger = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-06-27", "2024-07-01", "2024-07-02"] * 2 + ["2024-07-01", "2024-07-02"]
            ),
            "contract": ["ZCU24"] * 3 + ["ZCZ24"] * 3 + ["ZCN24"] * 2,
            "settlement_cents_per_bushel": [430, 431, 432, 440, 441, 442, 420, 421],
        }
    )
    result = build_contract_targets(
        ledger,
        pd.to_datetime(["2024-06-28 23:59:59"], utc=True),
        horizons=(1,),
        minimum_days_to_delivery_month=10,
    )
    assert set(result["target_contract"]) == {"ZCU24", "ZCZ24"}
    roles = result.set_index("maturity_role")["target_contract"].to_dict()
    assert roles["nearby"] == "ZCU24"
    assert roles["intermediate"] == "ZCZ24"
