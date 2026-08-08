# Frozen Satellite Shortcut and Placebo Design

## Common rules

These tests are specified before satellite processing and predictive analysis. They use the same folds, origins, lags, geography, crop-season identity, crop-stage bins, missingness rules, preprocessing, and dimensionality budgets as the real-image specification. Donors are selected without futures outcomes. No placebo is executed during this finalization.

## A. Expected-condition-only placebo

Replace current observed satellite condition with fold-safe `EXPECTED_CONDITION` while retaining the deterministic M2 context.

Purpose: test whether ordinary location, season, crop-stage, and normal appearance account for an apparent satellite increment.

## B. Same-region/same-stage wrong-year placebo

For each held-out observation, substitute features from an eligible outer-training crop year in the same region, crop-season system, and nearest frozen crop-stage bin. Donors must predate or belong to the legally available training pool; the held-out crop year is never a donor. Ties are resolved by smallest absolute stage-fraction difference, then earliest crop year, then stable record identifier.

This preserves geography, stage, and ordinary seasonal appearance while destroying current-year condition.

## C. Within-region/stage year shuffle

Within each outer fold, region, crop-season identity, and stage bin, apply a deterministic permutation of eligible crop-year labels using the frozen seed `1729`. Use a derangement when at least three years are available; with two years, swap; with fewer than two donors, mark unavailable. Training transformations are cross-fitted, and held-out rows receive only training-year donors.

This preserves region/stage distributions while breaking current-year condition.

## Interpretation rule

Only an incremental advantage of real current-year imagery over M2 and the matched placebos supports the interpretation that year-specific observed condition contributes. A result that does not exceed expected-only or wrong-year/shuffled imagery must not be described as evidence of current crop-condition value. Later statistical procedures and reporting remain governed by the frozen protocol; this document does not calculate or prejudge results.
