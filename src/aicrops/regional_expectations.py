"""Fold-local crop-stage expectations before country/global aggregation.

The grouping is an authorized regional crop system and local stage, not a U.S.
stage imposed on foreign regions. This layer consumes an outcome-free canonical
history; it does not choose regions, calendars, masks, support weights, or windows.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .research_design import StudyDesign, design_provenance

GROUP = ["region_id", "crop_system", "crop_stage", "index"]
HISTORY_COLUMNS = [
    *GROUP,
    "local_crop_year",
    "history_id",
    "observation_end",
    "availability_timestamp",
    "value",
]
SCORE_COLUMNS = [*GROUP, "local_crop_year", "score_id", "value"]


class ExpectationError(ValueError):
    """An expected-condition fit cannot respect the frozen history contract."""


def fold_expectations(
    history: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    fit_cutoff: pd.Timestamp,
    minimum_crop_years: int = 3,
    design: StudyDesign | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return regional raw/expected/anomaly and inspectable reference membership.

    The caller supplies the exact purged training history at every outer/inner
    fit. Timestamp admission enforces that all history was available before the
    first scoring cutoff. Same local crop year is always excluded from its own
    expected condition, including cross-calendar crop systems. Missing references
    stay missing with an indicator; no stage fallback or future-year fill occurs.

    Reference mean pools the eligible weekly canonical values within the exact
    region/system/stage/index group, matching the existing pooled-mean convention.
    Minimum-year eligibility counts distinct local crop years, not weekly rows.
    """
    provenance = design_provenance(design)
    retrospective = provenance["research_mode"] == "RETROSPECTIVE_REPROCESSED"
    return _fold_expectations(
        history,
        scores,
        fit_cutoff=fit_cutoff,
        minimum_crop_years=minimum_crop_years,
        provenance=provenance,
        retrospective=retrospective,
    )


def _fold_expectations(
    history,
    scores,
    *,
    fit_cutoff,
    minimum_crop_years,
    provenance,
    retrospective,
    allow_unknown_availability=False,
):
    """Shared numerical engine; public callers validate their design authority."""
    if minimum_crop_years != 3:
        raise ExpectationError("current feature contract requires at least three distinct years")
    if set(history) != set(HISTORY_COLUMNS) or set(scores) != set(SCORE_COLUMNS) or scores.empty:
        raise ExpectationError("exact outcome-free history/scoring schemas required")
    cutoff = pd.Timestamp(fit_cutoff)
    if cutoff.tzinfo is None or pd.isna(cutoff):
        raise ExpectationError("fit cutoff must be a finite timezone-aware timestamp")
    cutoff = cutoff.tz_convert("UTC")
    if not 2017 <= cutoff.year <= 2024:
        raise ExpectationError("development fits only; terminal fit cannot be opened here")
    hist, score = history[HISTORY_COLUMNS].copy(), scores[SCORE_COLUMNS].copy()
    if allow_unknown_availability and (
        not retrospective
        or provenance.get("research_mode") != "RETROSPECTIVE_HYBRID_FULL_COHORT"
        or provenance.get("lag_semantics") != "OBSERVATION_CUTOFF_NOT_HISTORICAL_DELIVERY"
    ):
        raise ExpectationError("unknown delivery requires approved observation-cutoff design")
    required_history = (
        hist.drop(columns="availability_timestamp") if allow_unknown_availability else hist
    )
    if required_history.isna().any().any() or score.drop(columns="value").isna().any().any():
        raise ExpectationError("history and scoring identities must be complete")
    for frame in (hist, score):
        years = pd.to_numeric(frame.local_crop_year, errors="raise")
        if not years.eq(years.round()).all() or not years.between(2016, 2024).all():
            raise ExpectationError("invalid development local crop year")
        frame["local_crop_year"] = years.astype(int)
        frame["value"] = pd.to_numeric(frame.value, errors="raise").astype(float)
        if not frame["index"].isin(["ndvi", "evi", "ndmi", "nbr2"]).all():
            raise ExpectationError("only the four contracted spectral indices are permitted")
    if not np.isfinite(hist.value).all() or np.isinf(score.value).any():
        raise ExpectationError("history must be finite; scoring missing values remain missing")
    if score.score_id.duplicated().any():
        raise ExpectationError("duplicate scoring identity")
    # A history ID denotes one canonical regional index/week, irrespective of how
    # often it was requested at different origins, horizons or satellite lags.
    if hist.history_id.duplicated().any():
        raise ExpectationError("duplicate canonical history; deduplicate in source admission")
    for column in ("observation_end", "availability_timestamp"):
        hist[column] = pd.to_datetime(hist[column], utc=True, errors="raise")
    known = hist.availability_timestamp.notna()
    if (not allow_unknown_availability and not known.all()) or (
        known & hist.availability_timestamp.lt(hist.observation_end)
    ).any():
        raise ExpectationError("historical availability precedes the completed window")
    if not hist.observation_end.lt(cutoff).all():
        raise ExpectationError("history contains observations completed after fit cutoff")
    if not retrospective and not hist.availability_timestamp.lt(cutoff).all():
        raise ExpectationError("history contains observations unavailable before fit cutoff")
    out, ledger = [], []
    grouped = {key: group for key, group in hist.groupby(GROUP, sort=True)}
    for row in score.itertuples(index=False):
        key = tuple(getattr(row, column) for column in GROUP)
        candidate = grouped.get(key, hist.iloc[:0])
        eligible = candidate.loc[candidate.local_crop_year.ne(row.local_crop_year)]
        years = sorted(int(year) for year in eligible.local_crop_year.unique())
        enough = len(years) >= minimum_crop_years
        expected = float(eligible.value.mean()) if enough else np.nan
        out.append(
            {
                **row._asdict(),
                **provenance,
                "expected_condition": expected,
                "condition_anomaly": float(row.value - expected),
                "expected_condition_missing": int(not enough),
                "reference_crop_year_count": len(years),
                "reference_crop_years": json.dumps(years),
                "reference_observation_count": len(eligible),
                "expectation_status": "AVAILABLE" if enough else "INSUFFICIENT_HISTORY",
            }
        )
        ledger.extend(
            {
                "score_id": row.score_id,
                "history_id": record.history_id,
                "reference_local_crop_year": record.local_crop_year,
                "reference_value": record.value,
                "reference_observation_end": record.observation_end.isoformat(),
                "reference_product_available_at": record.availability_timestamp.isoformat()
                if pd.notna(record.availability_timestamp)
                else None,
                **provenance,
                "fit_cutoff": cutoff.isoformat(),
                "used_in_mean": enough,
            }
            for record in eligible.itertuples(index=False)
        )
    return pd.DataFrame(out), pd.DataFrame(
        ledger,
        columns=[
            "score_id",
            "history_id",
            "reference_local_crop_year",
            "reference_value",
            "reference_observation_end",
            "reference_product_available_at",
            *provenance,
            "fit_cutoff",
            "used_in_mean",
        ],
    )
