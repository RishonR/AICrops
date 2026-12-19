"""Outcome-free exact-window admission and frozen-weight GLOBAL aggregation.

Country representations and expected-window requests must come from independently
sealed geographic/calendar/source authorities. This layer cannot establish that
upstream country support is representative or that a reprocessed source existed
historically. It refuses to infer a replacement week or availability timestamp.
"""

from __future__ import annotations

import json
import re
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from .observation_windows import LAG_DAYS, observation_cutoff
from .research_design import StudyDesign, design_provenance

INDICES = ("ndvi", "evi", "ndmi", "nbr2")
REQUEST_KEYS = ["origin_id", "forecast_origin", "satellite_lag", "geography"]


class AdmissionError(ValueError):
    """A causal population or aggregation contract cannot be established."""


def frozen_weights(scope_path: Path) -> tuple[pd.DataFrame, float]:
    """Derive weights directly from the caller's checksum-verified frozen scope."""
    authority = json.loads(scope_path.read_text(encoding="utf-8"))
    rows = authority["countries_selected"]
    weights = pd.DataFrame(
        {
            "geography": [row["country"] for row in rows],
            "production": [row["mean_production_tonnes"] for row in rows],
            "global_share": [row["global_production_share"] for row in rows],
        }
    )
    if (
        len(weights) != 28
        or weights.geography.duplicated().any()
        or not np.isfinite(weights[["production", "global_share"]]).all().all()
        or not weights[["production", "global_share"]].gt(0).all().all()
    ):
        raise AdmissionError("frozen selected universe must contain 28 positive unique countries")
    weights["frozen_weight"] = weights.production / weights.production.sum()
    selected_share = float(weights.global_share.sum())
    if not 0.9 <= selected_share <= 1:
        raise AdmissionError("selected-universe production coverage is invalid")
    implied = weights.global_share / selected_share
    if not np.allclose(implied, weights.frozen_weight, atol=1e-10, rtol=0):
        raise AdmissionError("production/share fields disagree in frozen country authority")
    return weights[["geography", "frozen_weight"]], selected_share


def admit_raw_global(
    requests: pd.DataFrame,
    observations: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    selected_global_production_share: float,
    design: StudyDesign | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Admit exact predeclared country/week records before fixed-weight aggregation.

    Inputs are outcome-free. Requests provide an expected window for every frozen
    country at every origin/lag. Observations are already-authorized country-level
    raw representations of four indices, not individual scenes or country-wide
    bounding-box averages. Output is a raw-feature admission layer, not M3 model
    results or a substitute for fold-local country/stage anomaly construction.
    """
    provenance = design_provenance(design)
    retrospective = provenance["research_mode"] == "RETROSPECTIVE_REPROCESSED"
    req_columns = [*REQUEST_KEYS, "expected_window_id"]
    obs_columns = [
        "geography",
        "window_id",
        "index",
        "value",
        "quality_pass",
        "observation_end",
        "availability_timestamp",
        "source_sha256",
    ]
    if (
        requests.empty
        or set(req_columns) - set(requests)
        or set(obs_columns) - set(observations)
        or set(["geography", "frozen_weight"]) - set(weights)
    ):
        raise AdmissionError("complete requests, country observations and frozen weights required")
    if set(requests) - set(req_columns):
        raise AdmissionError("request schema is outcome-free and exact; unexpected columns")
    if set(observations) - set(obs_columns):
        raise AdmissionError("observation schema is outcome-free and exact; unexpected columns")
    w = weights[["geography", "frozen_weight"]].copy()
    if (
        len(w) != 28
        or w.isna().any().any()
        or w.geography.duplicated().any()
        or not np.isfinite(w.frozen_weight).all()
        or not w.frozen_weight.gt(0).all()
        or not np.isclose(w.frozen_weight.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise AdmissionError("all 28 fixed weights must be positive and sum to one")
    if not 0.9 <= selected_global_production_share <= 1:
        raise AdmissionError("invalid selected-universe share of global production")
    req = requests[req_columns].copy()
    if req.isna().any().any() or req.duplicated(REQUEST_KEYS).any():
        raise AdmissionError("null/duplicate country request")
    req["forecast_origin"] = pd.to_datetime(req.forecast_origin, utc=True, errors="raise")
    if (
        not req.forecast_origin.dt.year.between(2017, 2024).all()
        or not req.satellite_lag.isin(LAG_DAYS).all()
    ):
        raise AdmissionError("development-only years and approved satellite lags required")
    for _, group in req.groupby(["origin_id", "satellite_lag"]):
        if set(group.geography) != set(w.geography) or group.forecast_origin.nunique() != 1:
            raise AdmissionError("every origin/lag must request the entire frozen country universe")
    for _, group in req.groupby("origin_id"):
        if set(group.satellite_lag) != set(LAG_DAYS) or group.forecast_origin.nunique() != 1:
            raise AdmissionError("every origin must preserve all four lags and one cutoff")
    req["information_cutoff"] = [
        observation_cutoff(origin, lag)
        for origin, lag in zip(req.forecast_origin, req.satellite_lag, strict=True)
    ]
    obs = observations[obs_columns].copy()
    if obs[[column for column in obs_columns if column != "value"]].isna().any().any():
        raise AdmissionError("source/timing/identity metadata cannot be missing")
    if (
        obs.duplicated(["geography", "window_id", "index"]).any()
        or not obs.geography.isin(w.geography).all()
        or not obs["index"].isin(INDICES).all()
    ):
        raise AdmissionError("duplicate/unknown country-window-index representation")
    # Strings such as 'False' are truthy in Python: require actual booleans.
    if not obs.quality_pass.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise AdmissionError("quality flags must be actual booleans")
    if not obs.source_sha256.map(
        lambda value: bool(re.fullmatch(r"[a-f0-9]{64}", str(value)))
    ).all():
        raise AdmissionError("source hashes must be full lowercase SHA256")
    for column in ("observation_end", "availability_timestamp"):
        obs[column] = pd.to_datetime(obs[column], utc=True, errors="raise")
    if not obs.availability_timestamp.ge(obs.observation_end).all():
        raise AdmissionError("source availability precedes complete observation window")
    obs["value"] = pd.to_numeric(obs.value, errors="raise")
    expanded = req.merge(pd.DataFrame({"index": INDICES}), how="cross")
    ledger = expanded.merge(
        obs,
        left_on=["geography", "expected_window_id", "index"],
        right_on=["geography", "window_id", "index"],
        how="left",
        validate="many_to_one",
        indicator=True,
    ).merge(w, on="geography", how="left", validate="many_to_one")
    ledger["exclusion_reason"] = ""
    conditions = [
        (ledger._merge.ne("both"), "NO_EXACT_EXPECTED_WINDOW"),
        (ledger.quality_pass.ne(True), "QUALITY_FAILED"),
        (~np.isfinite(ledger.value), "NONFINITE_VALUE"),
        (ledger.observation_end.ge(ledger.information_cutoff), "WINDOW_NOT_COMPLETE_BEFORE_CUTOFF"),
    ]
    if not retrospective:
        conditions.append(
            (
                ledger.availability_timestamp.gt(ledger.information_cutoff),
                "AVAILABLE_AFTER_LAG_CUTOFF",
            )
        )
    for mask, reason in conditions:
        ledger.loc[mask & ledger.exclusion_reason.eq(""), "exclusion_reason"] = reason
    ledger["eligible"] = ledger.exclusion_reason.eq("")
    # Keep actual timestamps even when the approved retrospective study permits
    # later product creation; never rewrite delivery as historical acquisition.
    ledger["product_available_by_cutoff"] = ledger.availability_timestamp.le(
        ledger.information_cutoff
    )
    for column, value in provenance.items():
        ledger[column] = value
    outputs = []
    keys = ["origin_id", "forecast_origin", "satellite_lag", "index"]
    for key, group in ledger.groupby(keys, sort=True):
        valid = group.loc[group.eligible]
        expected_weight = fsum(w.frozen_weight)
        eligible_weight = fsum(valid.frozen_weight)
        coverage = eligible_weight / expected_weight
        passes = coverage >= 0.9
        excluded = group.loc[~group.eligible]
        outputs.append(
            {
                **dict(zip(keys, key, strict=True)),
                **provenance,
                "value": float(np.average(valid.value, weights=valid.frozen_weight))
                if passes
                else np.nan,
                "status": (
                    "ELIGIBLE_RAW_RETROSPECTIVE_ONLY" if retrospective else "ELIGIBLE_RAW_ONLY"
                )
                if passes
                else "INELIGIBLE",
                "frozen_expected_weight": expected_weight,
                "available_eligible_weight": eligible_weight,
                "selected_universe_coverage_fraction": coverage,
                "global_production_coverage_fraction": coverage * selected_global_production_share,
                "excluded_geography_ids": json.dumps(sorted(excluded.geography.tolist())),
                "exclusion_reasons": json.dumps(
                    dict(zip(excluded.geography, excluded.exclusion_reason, strict=True)),
                    sort_keys=True,
                ),
            }
        )
    return pd.DataFrame(outputs), ledger.drop(columns="_merge")
