"""Hand-computed missing-cohort arithmetic and train-only fixed-width checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aicrops.full_cohort_features import (
    FULL_COHORT_FEATURES,
    FullCohortMedianImputer,
    aggregate_full_cohort,
    validate_features,
)
from aicrops.regional_global_features import US, AggregationError
from aicrops.research_design import FullCohortStudyDesign

AUTHORITY = Path(__file__).resolve().parents[1] / (
    "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
)


def matrix(values, *, no_expectations=False):
    result = pd.DataFrame(
        index=pd.Index([f"SYNTHETIC_{i}" for i in range(len(values))], name="row_id")
    )
    for index in ("ndvi", "evi", "ndmi", "nbr2"):
        raw = np.asarray(values, dtype=float)
        unavailable = np.isnan(raw) | no_expectations
        result[f"{index}_global_raw"] = raw
        result[f"{index}_global_expected"] = np.where(unavailable, np.nan, 1)
        result[f"{index}_global_anomaly"] = np.where(unavailable, np.nan, raw - 1)
        result[f"{index}_global_raw_missing"] = np.isnan(raw).astype(int)
        result[f"{index}_global_expected_missing"] = unavailable.astype(int)
        result[f"{index}_global_coverage"] = np.where(np.isnan(raw), 0.4, 1)
    return result.loc[:, FULL_COHORT_FEATURES]


def test_training_only_hand_computed_medians_and_unchanged_raw_table():
    train = matrix([2, 6])
    score = matrix([np.nan])
    original = score.copy(deep=True)
    fitted = FullCohortMedianImputer().fit(train, fit_row_ids=tuple(train.index))
    before = fitted.state()
    actual = fitted.transform(score)
    assert actual.shape == (1, 24)
    assert actual.ndvi_global_raw.iloc[0] == 4
    assert actual.ndvi_global_expected.iloc[0] == 1
    assert actual.ndvi_global_anomaly.iloc[0] == 3
    assert actual.ndvi_global_raw_missing.iloc[0] == 1
    assert actual.ndvi_global_expected_missing.iloc[0] == 1
    pd.testing.assert_frame_equal(score, original)
    fitted.transform(matrix([1e200]))
    assert fitted.state() == before
    assert fitted.transform(score).ndvi_global_raw.iloc[0] == 4


def test_entirely_missing_training_columns_keep_width_and_fixed_model_only_constant():
    train = matrix([2, 6], no_expectations=True)
    fitted = FullCohortMedianImputer().fit(train, fit_row_ids=tuple(train.index))
    actual = fitted.transform(matrix([np.nan]))
    assert list(actual.columns) == list(FULL_COHORT_FEATURES)
    assert actual.ndvi_global_expected.iloc[0] == actual.ndvi_global_anomaly.iloc[0] == 0
    assert len(fitted.state()["entirely_missing_training_columns"]) == 8
    assert train.ndvi_global_expected.isna().all()


def test_entire_raw_training_history_missing_still_keeps_columns_and_observed_score_values():
    train = matrix([np.nan, np.nan])
    original = train.copy(deep=True)
    fitted = FullCohortMedianImputer().fit(train, fit_row_ids=tuple(train.index))
    model_train = fitted.transform(train)
    assert model_train.shape == (2, 24)
    assert model_train.ndvi_global_raw.eq(0).all()
    assert model_train.ndvi_global_raw_missing.eq(1).all()
    assert len(fitted.state()["entirely_missing_training_columns"]) == 12
    before = fitted.state()
    scored = fitted.transform(matrix([20]))
    assert scored.ndvi_global_raw.iloc[0] == 20
    assert fitted.state() == before
    pd.testing.assert_frame_equal(train, original)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([np.finfo(float).max, np.finfo(float).max], np.finfo(float).max),
        ([np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0)], np.nextafter(0.0, 1.0)),
        ([-np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0)], 0.0),
    ],
)
def test_even_median_does_not_overflow_or_lose_equal_subnormals(values, expected):
    train = matrix(values, no_expectations=True)
    fitted = FullCohortMedianImputer().fit(train, fit_row_ids=tuple(train.index))
    assert fitted.state()["fill_values"][0] == expected


@pytest.mark.parametrize(
    "fault", ["extra_target", "raw_flag", "expected_flag", "coverage", "infinity"]
)
def test_invalid_feature_or_outcome_columns_rejected(fault):
    frame = matrix([2, np.nan])
    if fault == "extra_target":
        frame["target_return"] = 1
    elif fault == "raw_flag":
        frame.loc["SYNTHETIC_1", "ndvi_global_raw_missing"] = 0
    elif fault == "expected_flag":
        frame.loc["SYNTHETIC_1", "ndvi_global_expected_missing"] = 0
    elif fault == "coverage":
        frame.loc["SYNTHETIC_0", "ndvi_global_coverage"] = 0.8
    else:
        frame.loc["SYNTHETIC_0", "ndvi_global_raw"] = np.inf
    with pytest.raises(AggregationError):
        validate_features(frame)


def test_wrong_training_membership_and_unfitted_transform_rejected():
    frame = matrix([2, 6])
    with pytest.raises(AggregationError, match="exact training"):
        FullCohortMedianImputer().fit(frame, fit_row_ids=tuple(reversed(frame.index)))
    with pytest.raises(AggregationError, match="fitted"):
        FullCohortMedianImputer().transform(frame)


def aggregation_inputs(us_threshold):
    countries = [US] + [f"SYNTHETIC_FOREIGN_{i}" for i in range(1, 28)]
    weights = pd.DataFrame({"geography": countries, "frozen_weight": [0.6] + [0.4 / 27] * 27})
    support, regional = [], []
    for origin, us_valid in (
        ("SYNTHETIC_COMPLETE", 10),
        ("SYNTHETIC_QA_BAD", 6),
        ("SYNTHETIC_SEVEN", 7),
    ):
        for k, country in enumerate(countries):
            for region in range(10 if k == 0 else 1):
                key = {
                    "row_id": origin,
                    "geography": country,
                    "region_id": f"SYNTHETIC_REGION_{region}",
                    "crop_system": "main",
                }
                support.append(
                    {
                        **key,
                        "represented_weight": 0.1 if k == 0 else 1,
                        "country_coverage_minimum": us_threshold if k == 0 else 0.7,
                    }
                )
                valid = k != 0 or region < us_valid
                for index in ("ndvi", "evi", "ndmi", "nbr2"):
                    regional.append(
                        {
                            **key,
                            "index": index,
                            "value": k + 3 if valid else np.nan,
                            "expected_condition": 2 if valid else np.nan,
                            "condition_anomaly": k + 1 if valid else np.nan,
                            "expected_condition_missing": int(not valid),
                            "reference_crop_year_count": 4 if valid else 0,
                            "source_eligible": valid,
                        }
                    )
    return pd.DataFrame(support), pd.DataFrame(regional), weights


def aggregate(threshold):
    return aggregate_full_cohort(
        *aggregation_inputs(threshold),
        selected_global_production_share=0.9111454041551748,
        design=FullCohortStudyDesign(AUTHORITY),
        us_coverage_minimum=threshold,
    )


def test_failed_coverage_keeps_enrolled_row_and_denominator_with_explicit_missingness():
    features, countries, _ = aggregate(0.7)
    assert features.shape == (3, 24)
    assert features.loc["SYNTHETIC_COMPLETE", "ndvi_global_raw"] == pytest.approx(8.6)
    assert np.isnan(features.loc["SYNTHETIC_QA_BAD", "ndvi_global_raw"])
    assert features.loc["SYNTHETIC_QA_BAD", "ndvi_global_raw_missing"] == 1
    assert features.loc["SYNTHETIC_QA_BAD", "ndvi_global_coverage"] == pytest.approx(0.4)
    failed_us = countries.loc[countries.row_id.eq("SYNTHETIC_QA_BAD") & countries.geography.eq(US)]
    np.testing.assert_allclose(failed_us.coverage_fraction, 0.6, atol=1e-14, rtol=0)


def test_approved_sensitivities_change_missingness_without_changing_cohort():
    primary = aggregate(0.7)[0]
    sensitive = aggregate(0.8)[0]
    assert primary.index.equals(sensitive.index)
    assert primary.loc["SYNTHETIC_SEVEN", "ndvi_global_raw_missing"] == 0
    assert sensitive.loc["SYNTHETIC_SEVEN", "ndvi_global_raw_missing"] == 1
    inputs = aggregation_inputs(0.7)
    with pytest.raises(AggregationError, match="prespecified"):
        aggregate_full_cohort(
            *inputs,
            selected_global_production_share=0.9111454,
            design=FullCohortStudyDesign(AUTHORITY),
            us_coverage_minimum=0.65,
        )
