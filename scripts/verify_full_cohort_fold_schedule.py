"""Reconcile the successor's exact fitting plan against the frozen M2 row-ID oracle.

Only identity/timing metadata are read. No outcomes, satellite scores or fitted
M3 model are needed, and this is not a certificate of an actual completed fit.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aicrops.full_cohort_training import fold_scopes, sha, write_json  # noqa: E402
from aicrops.m1_m2 import ELASTIC_NET_ALPHA_GRID, ESTIMATORS  # noqa: E402
from aicrops.m3_training import LAGS  # noqa: E402
from aicrops.research_design import FullCohortStudyDesign  # noqa: E402

METADATA_SHA = "c687c082c2d98724e386e8581f0b5006744fdc9c383755215a222a3b2f952da7"
ORACLE_SHA = "e2784be799ae6b35ada0bff600613ab1d7f8ac3423f0d39ab5c8d935c0d71647"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    metadata_path = args.reference / "development_metadata.csv"
    oracle_path = args.reference / "training_membership.json"
    assert sha(metadata_path) == METADATA_SHA and sha(oracle_path) == ORACLE_SHA
    metadata = pd.read_csv(metadata_path)
    assert len(metadata) == metadata.row_id.nunique() == 589
    assert metadata.season.isin(range(2017, 2025)).all()
    for column in ("feature_cutoff", "target_end"):
        metadata[column] = pd.to_datetime(metadata[column], utc=True)
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    assert len(oracle) == 12
    schedule, models, prediction_rows, inner_count = [], 0, 0, 0
    for horizon in (1, 2, 4):
        panel = metadata.loc[metadata.horizon_weeks.eq(horizon)].sort_values(
            ["season", "feature_cutoff", "row_id"]
        ).reset_index(drop=True)
        for year in (2021, 2022, 2023, 2024):
            reference = [r for r in oracle if r["horizon_weeks"] == horizon
                         and r["test_year"] == year]
            assert len(reference) == 1
            reference = reference[0]
            train, score, scopes = fold_scopes(panel, year)
            assert train.row_id.tolist() == reference["train_row_ids"]
            assert score.row_id.tolist() == reference["score_row_ids"]
            inner = [dict(validation_year=y, train_row_ids=t.row_id.tolist(),
                          score_row_ids=v.row_id.tolist()) for y, t, v in scopes]
            assert inner == reference["inner_folds"]
            for lag in LAGS:
                schedule.append(dict(horizon_weeks=horizon, test_year=year, satellite_lag=lag,
                                     train_row_ids=train.row_id.tolist(),
                                     score_row_ids=score.row_id.tolist(), inner_folds=inner))
                models += len(inner) * len(ELASTIC_NET_ALPHA_GRID) + len(ESTIMATORS)
                prediction_rows += len(score) * len(ESTIMATORS)
                inner_count += len(inner)
    assert len(schedule) == 48 and prediction_rows == 2344
    args.output.mkdir(parents=True)
    write_json(args.output / "schedule.json", schedule)
    result = dict(
        status="PASS_EXACT_FULL_COHORT_FOLD_PLAN_VS_FROZEN_M2_MEMBERSHIP",
        study_design=FullCohortStudyDesign(
            ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
        ).provenance(),
        development_metadata_rows=589, original_outer_folds=12,
        declared_horizon_year_lag_folds=len(schedule), inner_scopes_across_lags=inner_count,
        planned_saved_models=models, planned_outer_prediction_rows=prediction_rows,
        actual_M3_models_fitted=False, actual_M3_membership_certified=False,
        targets_read=False, terminal_2025_outcomes_opened=False,
        input_sha256={str(metadata_path): sha(metadata_path), str(oracle_path): sha(oracle_path)},
        output_sha256={"schedule.json": sha(args.output / "schedule.json")},
        code_sha256={str(p): sha(p) for p in (
            Path(__file__), ROOT / "src/aicrops/full_cohort_training.py",
            ROOT / "src/aicrops/m1_m2.py",
        )},
    )
    write_json(args.output / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("sha256")}))


if __name__ == "__main__":
    main()
