# Dimensionality budget

## Constraint

Phase 2 provides 242 weekly origins, with fewer valid rows at longer horizons. Country × subregion × week × index × lag matrices with hundreds or thousands of free predictors are rejected.

## Confirmatory budget

| Block | Maximum added predictors | Rule |
|---|---:|---|
| Global M2 balance-sheet/weather controls | 16 | Frozen, release-timed families only. |
| M3 country condition | 24 | Four core condition summaries for six economic geographies; no patch/pixel columns. |
| M3 production/export aggregates and dispersion/coverage | 8 | Separate production and exporter summaries; no blended score. |
| M3 total satellite increment | **32** | Hard confirmatory maximum. |
| M4 pooled embedding components | **24** | At most four fold-fitted components per economic geography. |
| Any one fitted confirmatory model | **48 new non-market variables** | M2 plus either M3 or M4 reduced block; not both full blocks. |

Raw long-form state/subregion/patch data may contain many rows but are not model columns. State and subregion identity is preserved for recomputed aggregates, diagnostics, and leave-one-region-out ablations.

## Feature-family freeze

M3 core: NDVI, EVI, a moisture/water index, and red-edge vegetation condition, each represented as a stage-relative anomaly or level chosen before outcomes. No automatic lag expansion. M4: patch embeddings are pooled then reduced inside each training fold; PCA or supervised reduction may not be fitted globally.

## Country-specific assimilation

Nine crop years do not provide enough independent seasonal shocks to estimate a flexible horizon for every country. Country-specific assimilation is secondary/descriptive, uses frozen 0/1/2/4-week lags, and reports uncertainty. The confirmatory assimilation test should use the global production and exporter innovations, with country analyses treated as limited-power ablations.

## Rejection criteria

Reject any design that exposes individual pixels/patches, creates more than 48 added confirmatory predictors, tunes geography from outcomes, or estimates unrestricted country-by-lag interactions.
