"""Descriptive paired losses only; no resampling, p-values or inference activation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .development_inference import IDENTITY, InferenceError, validate_pairs
from .research_design import StudyDesign, design_provenance

STATUS = "DESCRIPTIVE_PAIRED_FORECAST_ERRORS_NOT_CONFIRMATORY_INFERENCE"


def describe(pairs: pd.DataFrame, expected: pd.DataFrame, design: StudyDesign | None = None):
    """Keep the exact admitted common population and every adverse fold.

    The caller must establish scientific source admission and model replay. Exact
    table identity is checked here; it cannot establish upstream source validity.
    """
    checked = validate_pairs(pairs, expected, design)
    return _describe_checked(checked, design_provenance(design))


def _describe_checked(checked, provenance):
    """Shared arithmetic after the caller's study-specific identity validation."""
    losses = checked[IDENTITY].copy()
    y, base, candidate = (
        checked[n].to_numpy(float)
        for n in ["actual_target", "baseline_prediction", "candidate_prediction"]
    )
    with np.errstate(over="ignore", invalid="ignore"):
        losses["baseline_absolute_error"] = abs(y - base)
        losses["candidate_absolute_error"] = abs(y - candidate)
        losses["baseline_squared_error"] = np.square(y - base)
        losses["candidate_squared_error"] = np.square(y - candidate)
        losses["absolute_error_improvement"] = abs(y - base) - abs(y - candidate)
    numeric = losses.select_dtypes(include=["float"])
    if not np.isfinite(numeric.to_numpy()).all():
        raise InferenceError("derived losses overflowed; cannot report finite error metrics")
    keys = ["estimator", "horizon_weeks", "satellite_lag"]

    def summarize(group, identity):
        n = len(group)
        baseline_mae = math.fsum(v / n for v in group.baseline_absolute_error)
        candidate_mae = math.fsum(v / n for v in group.candidate_absolute_error)
        return dict(
            **identity,
            **provenance,
            classification=STATUS,
            n=n,
            crop_seasons=group.crop_year.nunique(),
            baseline_mae=baseline_mae,
            candidate_mae=candidate_mae,
            delta_mae_improvement=math.fsum(v / n for v in group.absolute_error_improvement),
            relative_mae_improvement=(baseline_mae - candidate_mae) / baseline_mae
            if baseline_mae
            else None,
            baseline_rmse=math.sqrt(math.fsum(v / n for v in group.baseline_squared_error)),
            candidate_rmse=math.sqrt(math.fsum(v / n for v in group.candidate_squared_error)),
        )

    pooled = [
        summarize(g, dict(zip(keys, key, strict=True)))
        for key, g in losses.groupby(keys, sort=True)
    ]
    year_keys = keys + ["crop_year"]
    yearly = [
        summarize(g, dict(zip(year_keys, key, strict=True)))
        for key, g in losses.groupby(year_keys, sort=True)
    ]
    return pd.DataFrame(pooled), pd.DataFrame(yearly), losses
