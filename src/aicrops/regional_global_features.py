"""Country-first aggregation of already admitted fold-local regional features.

This is the arithmetic integration layer, not a source or calendar admission
authority. The expected support must be sealed independently of observed rows;
missing observations never reduce its denominator. No forecast outcomes enter.
"""

from __future__ import annotations

import json
from math import fsum

import numpy as np
import pandas as pd

from .m3_training import INDICES, SATELLITE_FEATURES
from .research_design import StudyDesign, design_provenance

US = "United States of America"
SUPPORT_KEYS = ["row_id", "geography", "region_id", "crop_system"]
SUPPORT_COLUMNS = [*SUPPORT_KEYS, "represented_weight", "country_coverage_minimum"]
REGIONAL_COLUMNS = [
    *SUPPORT_KEYS,
    "index",
    "value",
    "expected_condition",
    "condition_anomaly",
    "expected_condition_missing",
    "reference_crop_year_count",
    "source_eligible",
]


class AggregationError(ValueError):
    """The fixed support, feature identity or coverage contract is inconsistent."""


def aggregate_regional_global(
    support: pd.DataFrame,
    regional: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    selected_global_production_share: float,
    design: StudyDesign | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the 20-column matrix plus per-country and per-feature GLOBAL audits.

    Foreign support uses the approved 70% represented-weight threshold. The US
    threshold must be supplied by its separate admitted representation authority;
    this layer does not invent one. All 28 frozen countries remain in every
    denominator. Expected/anomaly support is measured separately from raw support.
    A failing raw GLOBAL gate remains NaN for target-blind population exclusion;
    this function never silently drops the origin or declares it model-ready.
    """
    provenance = design_provenance(design)
    return _aggregate_regional_global(
        support,
        regional,
        weights,
        selected_global_production_share=selected_global_production_share,
        provenance=provenance,
    )


def _aggregate_regional_global(
    support, regional, weights, *, selected_global_production_share, provenance
):
    """Shared arithmetic only; public entry points enforce their own authority."""
    if (
        support.empty
        or set(support) != set(SUPPORT_COLUMNS)
        or set(regional) != set(REGIONAL_COLUMNS)
        or set(weights) != {"geography", "frozen_weight"}
    ):
        raise AggregationError("exact outcome-free support/regional/weight schemas required")
    sup, reg, w = support.copy(), regional.copy(), weights.copy()
    if (
        sup.isna().any().any()
        or sup.duplicated(SUPPORT_KEYS).any()
        or len(w) != 28
        or w.isna().any().any()
        or w.geography.duplicated().any()
        or US not in set(w.geography)
    ):
        raise AggregationError("complete independent support and fixed 28-country weights required")
    for frame, columns in (
        (sup, ["represented_weight", "country_coverage_minimum"]),
        (w, ["frozen_weight"]),
    ):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[columns]).all().all() or not frame[columns].gt(0).all().all():
            raise AggregationError("coverage thresholds and weights must be finite positive values")
    if (
        not np.isclose(w.frozen_weight.sum(), 1, atol=1e-12, rtol=0)
        or not 0.9 <= selected_global_production_share <= 1
        or not sup.country_coverage_minimum.le(1).all()
    ):
        raise AggregationError("invalid fixed denominator or coverage threshold")
    for _, row_support in sup.groupby("row_id"):
        if set(row_support.geography) != set(w.geography):
            raise AggregationError(
                "each origin must include every frozen country in expected support"
            )
    for (_, country), group in sup.groupby(["row_id", "geography"]):
        if (
            not np.isclose(group.represented_weight.sum(), 1, atol=1e-12, rtol=0)
            or group.country_coverage_minimum.nunique() != 1
            or (
                country != US
                and not np.isclose(group.country_coverage_minimum.iloc[0], 0.7, atol=1e-12, rtol=0)
            )
        ):
            raise AggregationError(
                "fixed within-country support must sum to one with approved threshold"
            )
    reg_keys = [*SUPPORT_KEYS, "index"]
    if (
        reg[
            reg_keys
            + ["source_eligible", "expected_condition_missing", "reference_crop_year_count"]
        ]
        .isna()
        .any()
        .any()
        or reg.duplicated(reg_keys).any()
        or not reg["index"].isin(INDICES).all()
        or not reg.source_eligible.map(lambda x: isinstance(x, (bool, np.bool_))).all()
        or not reg.expected_condition_missing.isin([0, 1]).all()
    ):
        raise AggregationError(
            "unique regional index records and actual boolean admission flags required"
        )
    membership = (
        reg[SUPPORT_KEYS]
        .drop_duplicates()
        .merge(sup[SUPPORT_KEYS], how="left", on=SUPPORT_KEYS, indicator=True)
    )
    if not membership._merge.eq("both").all():
        raise AggregationError("observed region is not in independently frozen support")
    for column in ("value", "expected_condition", "condition_anomaly", "reference_crop_year_count"):
        reg[column] = pd.to_numeric(reg[column], errors="raise")
    if (
        np.isinf(reg[["value", "expected_condition", "condition_anomaly"]]).any().any()
        or not np.isfinite(reg.reference_crop_year_count).all()
        or not reg.reference_crop_year_count.ge(0).all()
        or not reg.reference_crop_year_count.eq(reg.reference_crop_year_count.round()).all()
    ):
        raise AggregationError("invalid regional values or distinct reference-year count")
    available = reg.expected_condition_missing.eq(0)
    absent = ~available
    if (
        not reg.loc[absent, ["expected_condition", "condition_anomaly"]].isna().all().all()
        or not reg.loc[available, "reference_crop_year_count"].ge(3).all()
        or not np.isfinite(reg.loc[available, "expected_condition"]).all()
    ):
        raise AggregationError("expectations need three distinct years or explicit missing values")
    finite_raw = np.isfinite(reg.value)
    check = available & finite_raw
    if not np.allclose(
        reg.loc[check, "condition_anomaly"],
        reg.loc[check, "value"] - reg.loc[check, "expected_condition"],
        atol=1e-12,
        rtol=0,
    ):
        raise AggregationError("regional anomaly differs from raw minus expectation")
    if not reg.loc[available & ~finite_raw, "condition_anomaly"].isna().all():
        raise AggregationError("a missing raw observation cannot have a finite anomaly")
    expanded = sup.merge(pd.DataFrame({"index": INDICES}), how="cross")
    joined = expanded.merge(reg, on=reg_keys, how="left", validate="one_to_one")
    country_rows = []
    for key, group in joined.groupby(["row_id", "index", "geography"], sort=True):
        raw_ok = group.source_eligible.eq(True) & np.isfinite(group.value)
        expected_ok = raw_ok & group.expected_condition_missing.eq(0)
        minimum = float(group.country_coverage_minimum.iloc[0])
        for representation, valid, value_column in (
            ("raw", raw_ok, "value"),
            ("expected", expected_ok, "expected_condition"),
            ("anomaly", expected_ok, "condition_anomaly"),
        ):
            expected_weight = fsum(group.represented_weight)
            eligible = fsum(group.loc[valid, "represented_weight"])
            coverage = eligible / expected_weight
            passes = coverage >= minimum
            country_rows.append(
                {
                    **dict(zip(["row_id", "index", "geography"], key, strict=True)),
                    "representation": representation,
                    "frozen_expected_weight": expected_weight,
                    "available_eligible_weight": eligible,
                    "coverage_fraction": coverage,
                    "required_coverage": minimum,
                    "eligible": passes,
                    "value": float(
                        np.average(
                            group.loc[valid, value_column],
                            weights=group.loc[valid, "represented_weight"],
                        )
                    )
                    if passes
                    else np.nan,
                    "excluded_support_ids": json.dumps(
                        sorted(
                            (
                                group.loc[~valid, "region_id"]
                                + "|"
                                + group.loc[~valid, "crop_system"]
                            ).tolist()
                        )
                    ),
                    **provenance,
                }
            )
    country_audit = pd.DataFrame(country_rows).merge(w, on="geography", validate="many_to_one")
    global_rows = []
    for key, group in country_audit.groupby(["row_id", "index", "representation"], sort=True):
        valid = group.eligible & np.isfinite(group.value)
        expected_weight = fsum(w.frozen_weight)
        eligible = fsum(group.loc[valid, "frozen_weight"])
        coverage = eligible / expected_weight
        passes = coverage >= 0.9
        excluded = group.loc[~valid, "geography"].tolist()
        global_rows.append(
            {
                **dict(zip(["row_id", "index", "representation"], key, strict=True)),
                "value": float(
                    np.average(group.loc[valid, "value"], weights=group.loc[valid, "frozen_weight"])
                )
                if passes
                else np.nan,
                "status": "ELIGIBLE_COMPONENT_ONLY" if passes else "INELIGIBLE",
                "frozen_expected_weight": expected_weight,
                "available_eligible_weight": eligible,
                "selected_universe_coverage_fraction": coverage,
                "global_production_coverage_fraction": coverage * selected_global_production_share,
                "excluded_geography_ids": json.dumps(sorted(excluded)),
                "exclusion_reasons": json.dumps(
                    {
                        country: "INSUFFICIENT_ELIGIBLE_REGIONAL_SUPPORT"
                        for country in sorted(excluded)
                    }
                ),
                **provenance,
            }
        )
    global_audit = pd.DataFrame(global_rows)
    features = pd.DataFrame(index=pd.Index(sorted(sup.row_id.unique()), name="row_id"))
    for index in INDICES:
        for representation in ("raw", "expected", "anomaly"):
            rows = global_audit.loc[
                global_audit["index"].eq(index) & global_audit.representation.eq(representation)
            ].set_index("row_id")
            features[f"{index}_global_{representation}"] = rows.value
            if representation == "raw":
                features[f"{index}_global_coverage"] = rows.selected_universe_coverage_fraction
        missing = (
            features[f"{index}_global_expected"].isna() | features[f"{index}_global_anomaly"].isna()
        )
        features[f"{index}_global_expected_missing"] = missing.astype(int)
        features.loc[missing, [f"{index}_global_expected", f"{index}_global_anomaly"]] = np.nan
    return features[list(SATELLITE_FEATURES)], country_audit, global_audit
