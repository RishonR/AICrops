"""Rebuild sealed original development controls/targets before satellite fitting.

No M3 scores are calculated. The output remains private under market-data rights.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aicrops.full_cohort_training import fold_scopes, sha, write_json  # noqa: E402
from aicrops.m1_m2 import M2_FEATURES, M1M2Inputs, load_m1_m2_development_panel  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    pp = args.baseline / "provenance.json"
    assert sha(pp) == "2e5763ec037d040e2566be06419c98048e1d56beb8b331e7d5197a6011b63ce5"
    rp = args.reference / "status.json"
    assert sha(rp) == "0cc31f1505373ed4c146f00842929c0a27edfb42e331d83f64e55c48fbd8ac74"
    provenance = json.loads(pp.read_text(encoding="utf-8"))
    reference = json.loads(rp.read_text(encoding="utf-8"))
    resolved = {}
    for role, name in provenance["input_paths"].items():
        path = Path(name)
        path = path if path.is_absolute() else ROOT / path
        assert sha(path) == provenance["input_sha256"][role], role
        resolved[role] = path
    assert set(
        pq.read_table(resolved["target"], columns=["crop_year"]).column("crop_year").to_pylist()
    ) == set(range(2017, 2025))
    panel = load_m1_m2_development_panel(
        M1M2Inputs(
            target_path=resolved["target"],
            mapping_path=resolved["mapping"],
            market_path=resolved["market"],
            control_path=resolved["control"],
            public_control_path=resolved["public_control"],
            m0_predictions_path=resolved["m0_predictions"],
            phase2_manifest_path=resolved["phase2_manifest"],
            phase3_manifest_path=resolved["phase3_manifest"],
            feature_authority_path=resolved["feature_authority"],
        )
    )
    assert len(panel) == panel.row_id.nunique() == 589
    assert panel.season.isin(range(2017, 2025)).all()
    base_path = args.baseline / "m2_baseline_predictions.csv"
    assert sha(base_path) == "88cfa530dcafe2e1be6f6961449703b6d49592b0d65a406ce1f9247538c2bd1a"
    frozen = pd.read_csv(base_path, float_precision="round_trip")
    folds, reference_inputs = (
        [],
        {str(pp): sha(pp), str(rp): sha(rp), str(base_path): sha(base_path)},
    )
    for horizon in (1, 2, 4):
        selected = (
            panel.loc[panel.horizon_weeks.eq(horizon)]
            .sort_values(["season", "feature_cutoff", "row_id"])
            .reset_index(drop=True)
        )
        for year in (2021, 2022, 2023, 2024):
            train, score, inner = fold_scopes(selected, year)
            for label, data in (("train", train), ("score", score)):
                name = f"h{horizon}_test{year}\\{label}_features.parquet"
                path = args.reference / name
                assert sha(path) == reference["output_sha256"][name]
                expected = pd.read_parquet(path)
                actual = data.set_index("row_id").loc[expected.index, list(M2_FEATURES)]
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
                reference_inputs[str(path)] = sha(path)
            for estimator in ("elastic_net", "hist_gradient_boosting"):
                expected = frozen.loc[
                    frozen.horizon_weeks.eq(horizon)
                    & frozen.season.eq(year)
                    & frozen.estimator.eq(estimator)
                ]
                target = score.set_index("row_id").loc[expected.row_id, "target_return"]
                assert np.array_equal(target.to_numpy(), expected.target_return.to_numpy())
            folds.append(
                dict(
                    horizon_weeks=horizon,
                    test_year=year,
                    train_rows=len(train),
                    score_rows=len(score),
                    inner_scopes=len(inner),
                )
            )
    args.output.mkdir(parents=True)
    panel.to_parquet(args.output / "original_model_ready_development.parquet", index=False)
    for path in (Path(__file__), ROOT / "src/aicrops/m1_m2.py", ROOT / "src/aicrops/m0.py"):
        shutil.copyfile(path, args.output / path.name)
    result = dict(
        status="PASS_ORIGINAL_CONTROL_VALUES_AND_DEVELOPMENT_TARGET_RECONSTRUCTION",
        private_market_data=True,
        public_release="NOT_AUTHORIZED_BY_THIS_CHECKPOINT",
        original_development_rows=589,
        matched_outer_folds=len(folds),
        matched_outer_train_score_matrices=24,
        matched_oos_target_rows=586,
        terminal_2025_outcomes_opened=False,
        actual_M3_models_fitted=False,
        folds=folds,
        baseline_inputs_sha256={str(p): sha(p) for p in resolved.values()},
        reference_inputs_sha256=reference_inputs,
        output_sha256={p.name: sha(p) for p in args.output.iterdir()},
    )
    write_json(args.output / "result.json", result)
    print(
        json.dumps({k: v for k, v in result.items() if not k.endswith("sha256") and k != "folds"})
    )


if __name__ == "__main__":
    main()
