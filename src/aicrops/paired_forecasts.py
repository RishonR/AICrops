"""Exact development forecast handoff; no fitting or inferential activation.

The baseline remains the frozen M2 comparator. Candidate forecasts must already
exist; this module never substitutes baselines or fabricates missing forecasts.
"""

from __future__ import annotations

import pandas as pd

from .development_inference import (
    IDENTITY,
    STUDY_COLUMNS,
    InferenceError,
    _normalize,
    validate_pairs,
    validate_study_identity,
)
from .research_design import StudyDesign, design_provenance

MODEL_META = ["row_id", "season", "feature_cutoff", "target_end", "horizon_weeks", "estimator"]
BASE_META = [*MODEL_META, "contract_symbol"]


def _model_metadata(frame: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    if frame.empty or set(required) - set(frame):
        raise InferenceError("complete nonempty saved forecast metadata required")
    out = frame[required].copy()
    if out.isna().any().any():
        raise InferenceError("missing saved forecast identity")
    for column in ("season", "horizon_weeks"):
        numeric = pd.to_numeric(out[column], errors="raise")
        if not numeric.eq(numeric.astype(int)).all():
            raise InferenceError("fractional saved forecast year/horizon")
        out[column] = numeric.astype(int)
    if not out.season.isin([2021, 2022, 2023, 2024]).all():
        raise InferenceError("only development forecasts permitted; terminal rows refused")
    for column in ("feature_cutoff", "target_end"):
        out[column] = pd.to_datetime(out[column], utc=True, errors="raise")
    return out


def assemble_pairs(
    expected: pd.DataFrame,
    baseline: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    design: StudyDesign | None = None,
) -> pd.DataFrame:
    """Join exact identities first, then attach values; reject any lost/extra row.

    A separately frozen expected table must already encode common-lag admission.
    The caller verifies file hashes and saved-model replay. This function verifies
    table relationships, not scientific quality or target-blind approval itself.
    """
    validate_study_identity(expected, design)
    population = _normalize(expected, predictions=False)[IDENTITY]
    validate_study_identity(candidates, design)
    base = _model_metadata(baseline, BASE_META)
    candidate = _model_metadata(candidates, [*MODEL_META, "satellite_lag", "model_family"])
    if not candidate.model_family.eq("M3_GLOBAL").all():
        raise InferenceError("only M3_GLOBAL candidate forecasts permitted")
    base_keys = ["row_id", "estimator"]
    candidate_keys = [*base_keys, "satellite_lag"]
    if base.duplicated(base_keys).any() or candidate.duplicated(candidate_keys).any():
        raise InferenceError("duplicate saved forecast identity")
    # No implicit exclusion or intersection: the declared expected population is
    # authoritative. Extra baseline rows may exist for separately excluded origins,
    # but their metadata must still be valid development rows.
    expected_base = population.drop_duplicates(base_keys)
    if not set(expected_base.row_id).issubset(set(base.row_id)):
        raise InferenceError("baseline missing declared forecast origins")
    base = base.rename(
        columns={
            "season": "crop_year",
            "feature_cutoff": "forecast_origin",
            "contract_symbol": "contract_id",
        }
    )
    identity_keys = [
        "row_id",
        "estimator",
        "crop_year",
        "forecast_origin",
        "target_end",
        "horizon_weeks",
        "contract_id",
    ]
    checked = population.merge(
        base, on=identity_keys, how="left", indicator=True, validate="many_to_one"
    )
    if not checked._merge.eq("both").all():
        raise InferenceError("baseline identity differs from frozen expected population")
    candidate = candidate.rename(
        columns={"season": "crop_year", "feature_cutoff": "forecast_origin"}
    )
    candidate_identity = [
        "row_id",
        "estimator",
        "satellite_lag",
        "crop_year",
        "forecast_origin",
        "target_end",
        "horizon_weeks",
    ]
    checked = population.merge(
        candidate, on=candidate_identity, how="outer", indicator=True, validate="one_to_one"
    )
    if not checked._merge.eq("both").all():
        raise InferenceError("candidate identity differs from frozen expected population")
    for frame, names in ((baseline, ["target_return", "prediction"]), (candidates, ["prediction"])):
        if set(names) - set(frame):
            raise InferenceError("saved forecast values missing")
    base_values = baseline[base_keys + ["target_return", "prediction"]].rename(
        columns={"target_return": "actual_target", "prediction": "baseline_prediction"}
    )
    candidate_values = candidates[candidate_keys + ["prediction"]].rename(
        columns={"prediction": "candidate_prediction"}
    )
    pairs = population.merge(base_values, on=base_keys, validate="many_to_one").merge(
        candidate_values, on=candidate_keys, validate="one_to_one"
    )
    for column in STUDY_COLUMNS:
        pairs[column] = design_provenance(design)[column]
    validate_pairs(pairs, expected, design)
    return pairs.sort_values(["estimator", "horizon_weeks", "satellite_lag", "forecast_origin"])
