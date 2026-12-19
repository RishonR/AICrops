"""Full-original-population descriptive handoff for the approved successor.

These functions do not certify source admission, model replay, rights or inference.
Real execution must load the frozen comparator using its exact file seal below.
"""

import hashlib
import io
import math
from pathlib import Path

import pandas as pd

from .descriptive_forecasts import _describe_checked
from .development_inference import (
    IDENTITY,
    STUDY_COLUMNS,
    InferenceError,
    _normalize,
    validate_pairs,
)
from .m3_training import LAGS
from .paired_forecasts import BASE_META, MODEL_META, _model_metadata
from .research_design import FullCohortStudyDesign

FROZEN_M2_SHA256 = "88cfa530dcafe2e1be6f6961449703b6d49592b0d65a406ce1f9247538c2bd1a"


def load_frozen_baseline(path):
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_M2_SHA256:
        raise InferenceError("comparator differs from exact frozen M2 file")
    return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")


def _context(design):
    if not isinstance(design, FullCohortStudyDesign):
        raise InferenceError("approved full-cohort study identity required")
    return design.provenance()


def _validate_context(frame, context):
    for column, value in context.items():
        if column not in frame or not frame[column].eq(value).all():
            raise InferenceError("mixed or missing approved full-cohort identity")


def expected_full_cohort(baseline, *, design):
    """Expand every M2 score identity to four lags, with no source-based selection."""
    context = _context(design)
    base = _model_metadata(baseline, BASE_META)
    if base.duplicated(["row_id", "estimator"]).any():
        raise InferenceError("duplicate frozen comparator identity")
    base = base.rename(columns={"season": "crop_year", "feature_cutoff": "forecast_origin",
                                "contract_symbol": "contract_id"})
    base["target_start"] = base.forecast_origin
    base["baseline_model"], base["candidate_model"] = "M2", "M3_GLOBAL"
    frames = [base.assign(satellite_lag=lag) for lag in LAGS]
    expected = pd.concat(frames, ignore_index=True)[IDENTITY]
    _normalize(expected, predictions=False)  # all years/learners/horizons/lags required
    for column, value in context.items():
        expected[column] = value
    return expected


def validate_full_cohort_pairs(pairs, expected, *, design):
    context = _context(design)
    for frame in (pairs, expected):
        _validate_context(frame, context)
    # Identity was checked against the distinct successor above. Reuse only the
    # legacy validator's value/membership checks, without passing it a new design
    # type or changing the legacy inference activation boundary.
    checked = validate_pairs(
        pairs.drop(columns=STUDY_COLUMNS), expected.drop(columns=STUDY_COLUMNS)
    )
    for column, value in context.items():
        checked[column] = value
    return checked


def assemble_full_cohort_pairs(baseline, candidates, *, design):
    context = _context(design)
    _validate_context(candidates, context)
    expected = expected_full_cohort(baseline, design=design)
    population = expected[IDENTITY]
    metadata = _model_metadata(candidates, [*MODEL_META, "satellite_lag", "model_family"])
    if not metadata.model_family.eq("M3_GLOBAL").all():
        raise InferenceError("primary handoff requires M3_GLOBAL forecasts")
    keys = ["row_id", "estimator", "satellite_lag"]
    if metadata.duplicated(keys).any():
        raise InferenceError("duplicate full-cohort candidate forecast")
    metadata = metadata.rename(columns={"season": "crop_year", "feature_cutoff": "forecast_origin"})
    identity_keys = [*keys, "crop_year", "forecast_origin", "target_end", "horizon_weeks"]
    membership = population.merge(metadata, on=identity_keys, how="outer",
                                  indicator=True, validate="one_to_one")
    if not membership._merge.eq("both").all():
        raise InferenceError("candidate differs from full original M2 score population")
    if {"prediction", "target_return"} - set(baseline) or "prediction" not in candidates:
        raise InferenceError("actual saved targets and forecasts required")
    base_values = baseline[["row_id", "estimator", "target_return", "prediction"]].rename(
        columns={"target_return": "actual_target", "prediction": "baseline_prediction"}
    )
    values = candidates[[*keys, "prediction"]].rename(
        columns={"prediction": "candidate_prediction"}
    )
    pairs = expected.merge(base_values, on=["row_id", "estimator"], validate="many_to_one").merge(
        values, on=keys, validate="one_to_one"
    )
    return validate_full_cohort_pairs(pairs, expected, design=design), expected


def describe_full_cohort(pairs, expected, *, design):
    checked = validate_full_cohort_pairs(pairs, expected, design=design)
    pooled, yearly, losses = _describe_checked(checked, _context(design))
    # SSE ratios compare the models against the frozen M2, rather than a sample
    # target mean. The same paired rows and targets are used in both sums.
    keys = ["estimator", "horizon_weeks", "satellite_lag"]
    for table, group_keys in ((pooled, keys), (yearly, [*keys, "crop_year"])):
        ratios = []
        for identity, group in losses.groupby(group_keys, sort=True):
            base = math.fsum(group.baseline_squared_error)
            candidate = math.fsum(group.candidate_squared_error)
            ratios.append({**dict(zip(group_keys, identity, strict=True)),
                           "m2_relative_oos_r2": 1 - candidate / base if base else None})
        result = table.merge(pd.DataFrame(ratios), on=group_keys, validate="one_to_one")
        if table is pooled:
            pooled = result
        else:
            yearly = result
    return pooled, yearly, losses
