"""TDD coverage for explainability and one-factor robustness contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aicrops.robustness import (
    RobustnessError,
    evaluate_permutation_importance,
    validate_comparison_lineage,
    validate_one_factor_ablations,
)

_DATA_SHA256 = "a" * 64
_FOLD_SHA256 = "b" * 64


def test_permutation_importance_reports_repeatable_feature_metric_deltas() -> None:
    frame = pd.DataFrame(
        {
            "signal": np.linspace(-1.0, 1.0, 24),
            "noise": np.linspace(10.0, 20.0, 24),
        }
    )
    target = frame["signal"].copy()

    result = evaluate_permutation_importance(
        frame,
        target,
        predictor=lambda values: values["signal"].to_numpy(),
        feature_columns=["signal", "noise"],
        repeats=8,
        random_seed=7,
    )

    assert list(result["feature"]) == ["signal", "noise"]
    assert result.loc[0, "mean_mae_delta"] > 0.1
    assert result.loc[1, "mean_mae_delta"] == pytest.approx(0.0)


def test_ablation_variants_change_exactly_one_declared_design_factor() -> None:
    baseline = {"grid": "0.25deg", "mask": "cropland", "model": "ridge"}
    variants = {"grid_half_degree": {"grid": "0.5deg", "mask": "cropland", "model": "ridge"}}

    plan = validate_one_factor_ablations(baseline, variants)

    assert plan.loc[0, "changed_factor"] == "grid"
    assert plan.loc[0, "baseline_value"] == "0.25deg"
    with pytest.raises(RobustnessError, match="exactly one"):
        validate_one_factor_ablations(
            baseline,
            {"invalid": {"grid": "0.5deg", "mask": "all_land", "model": "ridge"}},
        )


def test_comparison_lineage_requires_identical_data_and_fold_plans() -> None:
    manifests = {
        "baseline": {"data_manifest_sha256": _DATA_SHA256, "fold_plan_sha256": _FOLD_SHA256},
        "grid_half_degree": {
            "data_manifest_sha256": _DATA_SHA256,
            "fold_plan_sha256": _FOLD_SHA256,
        },
    }

    result = validate_comparison_lineage(manifests, baseline_run="baseline")

    assert list(result["run_id"]) == ["baseline", "grid_half_degree"]
    manifests["grid_half_degree"]["fold_plan_sha256"] = "c" * 64
    with pytest.raises(RobustnessError, match="fold_plan_sha256"):
        validate_comparison_lineage(manifests, baseline_run="baseline")


def test_permutation_importance_rejects_ambiguous_input_identity_and_seed() -> None:
    frame = pd.DataFrame({"signal": [0.0, 1.0, 2.0]})
    reordered_target = pd.Series([0.0, 1.0, 2.0], index=[2, 1, 0])

    def predictor(values: pd.DataFrame) -> np.ndarray:
        return values["signal"].to_numpy()

    with pytest.raises(RobustnessError, match="indexes"):
        evaluate_permutation_importance(
            frame, reordered_target, predictor, ["signal"], repeats=2, random_seed=1
        )
    with pytest.raises(RobustnessError, match="unique"):
        evaluate_permutation_importance(
            frame, frame["signal"], predictor, ["signal", "signal"], repeats=2, random_seed=1
        )
    with pytest.raises(RobustnessError, match="random_seed"):
        evaluate_permutation_importance(
            frame,
            frame["signal"],
            predictor,
            ["signal"],
            repeats=2,
            random_seed=None,  # type: ignore[arg-type]
        )
    with pytest.raises(RobustnessError, match="random_seed"):
        evaluate_permutation_importance(
            frame, frame["signal"], predictor, ["signal"], repeats=2, random_seed=-1
        )


def test_permutation_importance_rejects_duplicate_dataframe_feature_labels() -> None:
    frame = pd.DataFrame([[0.0, 1.0], [1.0, 2.0]], columns=["signal", "signal"])

    with pytest.raises(RobustnessError, match="duplicate"):
        evaluate_permutation_importance(
            frame,
            pd.Series([0.0, 1.0]),
            predictor=lambda values: values.iloc[:, 0].to_numpy(),
            feature_columns=["signal"],
            repeats=2,
            random_seed=1,
        )


def test_comparison_lineage_rejects_non_sha256_identities() -> None:
    manifests = {
        "baseline": {"data_manifest_sha256": "data", "fold_plan_sha256": _FOLD_SHA256},
        "variant": {"data_manifest_sha256": "data", "fold_plan_sha256": _FOLD_SHA256},
    }

    with pytest.raises(RobustnessError, match="SHA-256"):
        validate_comparison_lineage(manifests, baseline_run="baseline")
