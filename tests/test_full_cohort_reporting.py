"""Full-population descriptive handoff; synthetic values are never empirical findings."""

from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from aicrops.development_inference import InferenceError
from aicrops.full_cohort_reporting import (
    assemble_full_cohort_pairs,
    describe_full_cohort,
    expected_full_cohort,
    load_frozen_baseline,
)
from aicrops.research_design import FullCohortStudyDesign
from test_paired_forecasts import tables as legacy_tables  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(request):
    _, baseline, candidates = request.getfixturevalue("legacy_tables")
    design = FullCohortStudyDesign(
        ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    )
    for column, value in design.provenance().items():
        candidates[column] = value
    return baseline, candidates, design


def test_exact_approved_handoff_and_independent_decimal_errors(inputs):
    baseline, candidates, design = inputs
    pairs, expected = assemble_full_cohort_pairs(baseline, candidates, design=design)
    assert len(pairs) == len(expected) == 96
    pooled, yearly, losses = describe_full_cohort(pairs, expected, design=design)
    assert len(pooled) == 24 and len(yearly) == 96
    assert pooled.research_mode.eq("RETROSPECTIVE_HYBRID_FULL_COHORT").all()
    with localcontext() as context:
        context.prec = 80
        actual, base, candidate = map(Decimal.from_float, [0.2, 0.3, 0.5])
        baseline_error, candidate_error = abs(actual - base), abs(actual - candidate)
        delta = baseline_error - candidate_error
        relative = delta / baseline_error
        r2 = 1 - candidate_error ** 2 / baseline_error ** 2
    for column, value in (
        ("baseline_mae", baseline_error), ("candidate_mae", candidate_error),
        ("delta_mae_improvement", delta), ("relative_mae_improvement", relative),
        ("m2_relative_oos_r2", r2),
    ):
        np.testing.assert_allclose(pooled[column], float(value), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(yearly[column], float(value), rtol=1e-14, atol=1e-14)
    assert losses.absolute_error_improvement.lt(0).all()  # adverse results retained
    assert not any("p_value" in column or "confidence" in column for column in pooled)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "time", "context", "nan", "family"])
def test_full_population_or_design_fault_is_rejected(inputs, fault):
    baseline, candidate, design = inputs
    if fault == "missing":
        candidate = candidate.iloc[1:]
    elif fault == "duplicate":
        import pandas as pd

        candidate = pd.concat([candidate, candidate.iloc[:1]])
    elif fault == "time":
        import pandas as pd

        candidate.loc[0, "feature_cutoff"] += pd.Timedelta(seconds=1)
    elif fault == "context":
        candidate.loc[0, "question_registry_sha256"] = "f" * 64
    elif fault == "nan":
        candidate.loc[0, "prediction"] = np.nan
    else:
        candidate.loc[0, "model_family"] = "M3_US"
    with pytest.raises(InferenceError):
        assemble_full_cohort_pairs(baseline, candidate, design=design)


def test_frozen_real_baseline_enrolls_all_2344_expected_rows_without_fabricating_scores(inputs):
    design = inputs[2]
    baseline = load_frozen_baseline(
        ROOT / "artifacts/phase5/m1-m2-development-real/m2_baseline_predictions.csv"
    )
    expected = expected_full_cohort(baseline, design=design)
    assert len(baseline) == 586
    assert len(expected) == 2344
    assert expected.row_id.nunique() == 293
    assert set(expected.crop_year) == {2021, 2022, 2023, 2024}
    assert "actual_target" not in expected and "candidate_prediction" not in expected


def test_unsealed_baseline_file_is_refused(tmp_path):
    path = tmp_path / "changed.csv"
    path.write_text("row_id,prediction\nSYNTHETIC,0\n")
    with pytest.raises(InferenceError, match="exact frozen M2"):
        load_frozen_baseline(path)
