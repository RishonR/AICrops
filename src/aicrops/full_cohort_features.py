"""Approved full-cohort arithmetic and model-only fixed-width fold imputation.

These components do not certify physical source/processing completeness. A
separately admitted source provider remains required before real model fitting.
"""

import hashlib
import json
from fractions import Fraction

import numpy as np
import pandas as pd

from .regional_global_features import US, AggregationError, _aggregate_regional_global
from .research_design import FullCohortStudyDesign

INDICES = ("ndvi", "evi", "ndmi", "nbr2")
SUFFIXES = ("raw", "expected", "anomaly", "raw_missing", "expected_missing", "coverage")
FULL_COHORT_FEATURES = tuple(f"{index}_global_{suffix}" for index in INDICES for suffix in SUFFIXES)


def validate_features(features):
    if (
        not isinstance(features, pd.DataFrame)
        or features.empty
        or tuple(features.columns) != FULL_COHORT_FEATURES
        or features.index.has_duplicates
        or features.index.isna().any()
    ):
        raise AggregationError("exact 24-column, unique-row full-cohort matrix required")
    frame = features.apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(frame.to_numpy()).any():
        raise AggregationError("infinite full-cohort feature")
    for index in INDICES:
        raw, expected, anomaly, raw_missing, expected_missing, coverage = (
            frame[f"{index}_global_{suffix}"] for suffix in SUFFIXES
        )
        if (
            not raw_missing.isin([0, 1]).all()
            or not expected_missing.isin([0, 1]).all()
            or not coverage.between(0, 1).all()
            or not raw_missing.eq(raw.isna().astype(int)).all()
            or not expected_missing.eq((expected.isna() | anomaly.isna()).astype(int)).all()
        ):
            raise AggregationError("missingness flags or fixed-denominator coverage disagree")
        absent = expected_missing.eq(1)
        if (
            not expected.loc[absent].isna().all()
            or not anomaly.loc[absent].isna().all()
            or (raw.notna() & coverage.lt(0.9)).any()
            or (raw.isna() & anomaly.notna()).any()
        ):
            raise AggregationError("raw/expectation admission and missingness are inconsistent")
    # Separately renormalized GLOBAL representations need not obey raw-expected.
    return frame


def aggregate_full_cohort(
    support,
    regional,
    weights,
    *,
    selected_global_production_share,
    design: FullCohortStudyDesign,
    us_coverage_minimum=0.7,
):
    if not isinstance(design, FullCohortStudyDesign):
        raise AggregationError("approved full-cohort authority required")
    context = design.provenance()
    if us_coverage_minimum not in (0.7, 0.8, 0.9):
        raise AggregationError("US gate must be approved primary or prespecified sensitivity")
    if "country_coverage_minimum" not in support or "geography" not in support:
        raise AggregationError("complete sealed support required")
    us = support.loc[support.geography.eq(US)]
    if us.empty or not us.country_coverage_minimum.eq(us_coverage_minimum).all():
        raise AggregationError("US support gate differs from requested approved policy")
    for _, group in us.groupby("row_id"):
        if len(group) != 10 or group.region_id.nunique() != 10:
            raise AggregationError("complete fixed ten-state US denominator required")
    features, countries, audit = _aggregate_regional_global(
        support,
        regional,
        weights,
        selected_global_production_share=selected_global_production_share,
        provenance=context,
    )
    for index in INDICES:
        features[f"{index}_global_raw_missing"] = features[f"{index}_global_raw"].isna().astype(int)
    features = features.loc[:, FULL_COHORT_FEATURES]
    validate_features(features)
    if set(features.index) != set(support.row_id):
        raise AggregationError("aggregation changed original enrolled row identities")
    return features, countries, audit


class FullCohortMedianImputer:
    """Keep all columns, fit only supplied exact training IDs, never fill raw artifacts."""

    def fit(self, features, *, fit_row_ids):
        frame = validate_features(features)
        ids = tuple(fit_row_ids)
        if ids != tuple(frame.index) or len(set(ids)) != len(ids):
            raise AggregationError(
                "imputation fit scope differs from exact training row identities"
            )
        fills, counts, empty = [], [], []
        for column in FULL_COHORT_FEATURES:
            observed = np.sort(frame[column].dropna().to_numpy(dtype=float))
            count = len(observed)
            counts.append(count)
            empty.append(count == 0)
            if count == 0:
                fills.append(0.0)  # model-only fallback, never a scientific measurement
            elif count % 2:
                fills.append(float(observed[count // 2]))
            else:
                lo, hi = map(Fraction.from_float, observed[count // 2 - 1 : count // 2 + 1])
                fills.append(float((lo + hi) / 2))  # no finite-mean overflow or subnormal shortcut
        self._fills = tuple(fills)
        self._counts = tuple(counts)
        self._empty = tuple(empty)
        self._ids = ids
        self._training_sha256 = hashlib.sha256(
            frame.to_csv(index=True, float_format="%.17g").encode()
        ).hexdigest()
        return self

    def transform(self, features):
        if not hasattr(self, "_fills"):
            raise AggregationError("imputer must be fitted on exact training scope first")
        frame = validate_features(features)
        result = frame.fillna(dict(zip(FULL_COHORT_FEATURES, self._fills, strict=True)))
        if result.shape != frame.shape or not np.isfinite(result.to_numpy()).all():
            raise AggregationError("fixed-width imputation failed")
        return result

    def state(self):
        if not hasattr(self, "_fills"):
            raise AggregationError("no fitted imputation state")
        return json.loads(
            json.dumps(
                {
                    "classification": "MODEL_ONLY_FOLD_IMPUTATION_NOT_SOURCE_ADMISSION",
                    "feature_columns": list(FULL_COHORT_FEATURES),
                    "fit_row_ids": list(self._ids),
                    "training_features_sha256": self._training_sha256,
                    "fill_values": list(self._fills),
                    "observed_training_counts": list(self._counts),
                    "entirely_missing_training_columns": [
                        c
                        for c, empty in zip(FULL_COHORT_FEATURES, self._empty, strict=True)
                        if empty
                    ],
                    "all_missing_model_constant": 0.0,
                },
                allow_nan=False,
            )
        )
