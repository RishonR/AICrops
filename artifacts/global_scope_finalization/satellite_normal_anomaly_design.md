# Satellite Absolute, Expected, and Anomaly Design

## Purpose

Satellite models must not receive apparent incremental value merely by identifying location, calendar month, crop stage, normal seasonal greenness, ordinary senescence, or predictable geographic appearance.

## Feature families

- `ABSOLUTE_CONDITION`: current, legally available, lagged observed satellite condition under the applicable mask/support semantics.
- `EXPECTED_CONDITION`: the region x crop-season x crop-stage expectation learned from eligible training years only.
- `CONDITION_ANOMALY`: `ABSOLUTE_CONDITION - EXPECTED_CONDITION` for interpretable scalar features.

Absolute condition remains available; anomalies do not replace raw/current condition. Every feature retains region, crop-season, crop-stage, observation time, availability time, support class, and missingness metadata.

## Fold-safe expectation

For each outer evaluation fold:

1. Use only crop years in the outer training set and observations legally available by each relevant origin.
2. Estimate expectations separately by region, crop-season identity, frozen crop-stage bin, and feature.
3. Require at least three eligible training crop years for a cell.
4. Transform outer-training rows using leave-one-crop-year-out expectations so their residuals do not benefit from their own year.
5. Transform the held-out year using the expectation fitted on all eligible outer-training years.
6. Never pool the held-out year into the expectation or construct one 2017–2025 full-sample climatology.

The primary scalar estimator is a support-weighted training-year mean within frozen region x season x stage bins. If prespecified stage smoothing is required, use a penalized cubic B-spline over growing-season fraction with fixed knots and penalty selected without outcomes; fit it only within the training fold. Crop stage is not calendar week.

## Insufficient history

If fewer than three eligible prior training crop years exist, mark expected condition and anomaly unavailable for that region/stage/fold. Retain absolute condition with an explicit missing-anomaly indicator. A coarser expectation may be used only if preregistered before outcomes and fitted from training years within the same crop-season system; no future-year borrowing is permitted.

## Prithvi representations

Primary M4 uses frozen Prithvi representations; Prithvi is not fine-tuned. Naive elementwise subtraction is not required. A prespecified shortcut-control option is:

1. fit the training-fold region x crop-season x crop-stage embedding expectation;
2. use leave-one-training-year-out centered embeddings for training rows;
3. subtract that fixed expectation from held-out embeddings;
4. fit any PCA, pooling, centering, or other learned low-dimensional transformation inside the training fold only;
5. cap the resulting M4 block at 24 components.

Absolute pooled frozen embeddings remain available alongside centered embeddings for prespecified comparisons. No embedding or satellite feature is calculated in this finalization.
