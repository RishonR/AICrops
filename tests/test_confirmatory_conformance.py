from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scripts.run_confirmatory_research import preflight

from aicrops.confirmatory import (
    ConfirmatoryError,
    causal_anomaly,
    diebold_mariano_absolute,
    feature_sets,
    global_aggregate,
    holm_adjust,
    partition_rows,
    purge_target_overlap,
    validate_target_identity,
)


def _columns() -> list[str]:
    return [
        "market",
        "usda",
        *[
            f"satellite_{index}_lag{lag}_raw"
            for index in ("ndvi", "evi", "ndmi", "nbr2")
            for lag in (0, 1, 2, 4)
        ],
    ]


def test_exact_m2_m3_nesting_and_rejects_legacy_substitution() -> None:
    sets = feature_sets(["market"], ["usda"], _columns())
    assert sets["M2"] == ["market", "usda"]
    assert sets["M3"][:2] == sets["M2"]
    assert len(sets["M3"]) == 18
    with pytest.raises(ConfirmatoryError, match="NDWI"):
        feature_sets(["market"], ["usda"], [*_columns(), "satellite_ndwi_lag0_raw"])
    with pytest.raises(ConfirmatoryError, match="ndmi"):
        feature_sets(["market"], ["usda"], [c for c in _columns() if "ndmi_lag4" not in c])


def test_target_identity_partition_and_purge_are_exact() -> None:
    frame = pd.DataFrame(
        {
            "contract_identity": ["ZCZ24", "ZCZ25"],
            "feature_cutoff": ["2024-06-01T00:00:00Z", "2025-06-01T00:00:00Z"],
            "target_start": ["2024-06-02T00:00:00Z", "2025-06-02T00:00:00Z"],
            "target_end": ["2024-06-07T00:00:00Z", "2025-06-07T00:00:00Z"],
            "target_return": [0.1, 0.2],
        }
    )
    validate_target_identity(frame)
    assert partition_rows(frame)["evaluation_partition"].tolist() == ["development", "final"]
    assert len(purge_target_overlap(frame.iloc[:1], "2024-06-07T00:00:00Z")) == 0
    frame.loc[0, "contract_identity"] = "ZC=F"
    with pytest.raises(ConfirmatoryError, match="individual December"):
        validate_target_identity(frame)


def test_fold_safe_anomaly_and_global_coverage_gate() -> None:
    training = pd.DataFrame({"season": [1, 1, 2, 2], "x": [1.0, 3.0, 4.0, 6.0]})
    scoring = pd.DataFrame({"season": [1, 2], "x": [8.0, 9.0]})
    assert causal_anomaly(training, scoring, "x", "season").tolist() == [6.0, 4.0]
    rows = pd.DataFrame(
        {
            "country_id": ["US", "BR"],
            "frozen_weight": [0.8, 0.2],
            "eligible": [True, False],
            "exclusion_reason": [None, "blocked"],
            "ndvi": [1.0, np.nan],
        }
    )
    with pytest.raises(ConfirmatoryError, match="INELIGIBLE"):
        global_aggregate(rows, ["ndvi"], coverage_gate=0.9)
    assert global_aggregate(rows, ["ndvi"], coverage_gate=0.8)["ndvi"] == 1.0


def test_mae_dm_hac_and_holm_are_frozen() -> None:
    result = diebold_mariano_absolute([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], [1, 2, 3, 4, 5], 2)
    assert result["hac_max_lag"] == 1
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.2])
    assert np.all((adjusted >= 0) & (adjusted <= 1))
    assert adjusted[0] <= adjusted[1]


def test_confirmatory_preflight_fails_closed_without_phase4_authority() -> None:
    with pytest.raises(ConfirmatoryError, match="missing required confirmatory authority"):
        preflight(Path("config/confirmatory_research.yaml").resolve())


def test_amendment_is_preanalysis_and_binds_global_contract() -> None:
    amendment = json.loads(
        Path("artifacts/protocol_freeze/protocol_amendment_v2.1.0.json").read_text()
    )
    aggregation = json.loads(
        Path("artifacts/protocol_freeze/global_aggregation_contract.json").read_text()
    )
    assert amendment["affected_final_outcomes_consulted"] is False
    assert aggregation["country_weight_authority"]["years"] == [2012, 2013, 2014, 2015, 2016]
    assert aggregation["coverage_gate"]["minimum_selected_universe_coverage_fraction"] == 0.9
