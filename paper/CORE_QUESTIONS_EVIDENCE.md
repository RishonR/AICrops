# Core Research Questions: Evidence Map

This document maps each paper question to the exact immutable artifacts, comparison, interpretation rule, and conclusion. It does not supersede the source tables.

## Scope and claim boundary

- **Primary evidence:** `experiments/final-exploratory-proxy-v8/`, a checksum-verified exploratory proxy analysis.
- **Extension evidence:** `experiments/exploratory-expert-mixture-v3/`, a checksum-verified post-hoc exploratory expert mixture.
- **Price target:** Yahoo Finance `ZC=F`, a provider-managed continuous Corn-futures proxy. It is **not** official CME settlement, contract-specific, or directly executable.
- **Primary geography:** Iowa, Illinois, Nebraska, and Minnesota.
- **Source years:** 2017–2025. Development is 2017–2023. The primary study's 2024–2025 terminal period was sealed; it was already opened before the v3 architecture extension and is therefore retrospective there.

## Question 1 — Does satellite data improve Corn-futures-proxy prediction?

### Primary estimand

Compare identical finance/calendar/weather/USDA controls with the same controls plus only Sentinel spectral indices:

```text
control_feature_set   = conventional_controls
augmented_feature_set = controls_plus_indices
comparison            = primary_indices_increment
```

The added indices are NDVI, EVI, NDWI, and red-edge NDVI. Scene count and valid-pixel count are excluded from the primary spectral estimand because they are observation-process diagnostics, not crop-physiology measurements.

### Exact data and computation

| Item | Exact artifact or rule |
|---|---|
| Common modeled rows | `experiments/final-exploratory-proxy-v8/data/audited_multihorizon_panel.csv` |
| Control features | `experiments/final-exploratory-proxy-v8/data/control_dataset.csv` |
| Satellite-augmented features | `experiments/final-exploratory-proxy-v8/data/satellite_weather_usda_dataset.csv` |
| Development comparison | `experiments/final-exploratory-proxy-v8/tables/development_paired_comparisons.csv` |
| Terminal comparison | `experiments/final-exploratory-proxy-v8/tables/final_2024_2025_paired_comparisons.csv` |
| Models | Ridge, Lasso, Random Forest |
| Horizons | 1, 3, 5, 10, 20 observed trading days |
| Evaluation | expanding walk-forward, train-only preprocessing, identical paired rows/targets/folds/seeds |
| Uncertainty | paired non-circular moving-block bootstrap, constrained within season |

### Interpretation rule

```text
RMSE delta = augmented RMSE − control RMSE
negative delta = spectral indices reduce forecast error
positive delta = spectral indices increase forecast error
95% interval crossing zero = inconclusive
```

### Result

The evidence does **not** show stable incremental satellite value. In development, the primary indices increment had no cross-model/horizon improvement pattern: regularized linear models generally deteriorated, and the only favorable Random Forest development point at 20 days had an interval crossing zero. In the primary terminal period, a few individual model/horizon point estimates were favorable, including 20-day Ridge (−8.61% RMSE; interval narrowly below zero), but these favorable results did not reproduce the development pattern. The defensible conclusion is **null/mixed/inconclusive**, not a general satellite improvement claim.

## Question 2 — At what forecast horizon might satellite information be useful?

### Operational estimand

This study measures forecast performance after 1, 3, 5, 10, and 20 **observed trading days**. It does not observe the public release time of a tradable satellite signal or identify a causal market-efficiency lag.

### Exact comparison

Use the `primary_indices_increment` rows from both fully qualified paired-comparison files above. Read each horizon separately; do not average horizons or select the best terminal horizon after looking at results.

### Result

No robust integration horizon is identified. The 20-trading-day horizon is the most plausible hypothesis-generating signal because some 20-day satellite point estimates and diagnostic rankings are favorable. However, model- and period-specific results disagree, and development uncertainty is not decisive. The paper should say:

> If remotely sensed crop-condition information has predictive value in this design, it may operate over several weeks rather than immediately; the present data do not establish a market-integration lag.

### What would be required for a stronger claim?

1. A timestamped satellite-observation and signal-availability ledger.
2. Official, contract-specific CME settlement or executable next-close data.
3. A prespecified contract-maturity and roll policy.
4. Event-time or non-overlapping position accounting.
5. A design frozen before an untouched future evaluation period.

## Question 3 — Which predictive patterns are associated with better forecasts?

### Exact diagnostic data

| Diagnostic | Artifact |
|---|---|
| Raw held-out permutation importance | `experiments/final-exploratory-proxy-v8/tables/permutation_importance_raw.csv` |
| Importance summary | `experiments/final-exploratory-proxy-v8/tables/permutation_importance_summary.csv` |
| Conventional-versus-satellite metrics | paired-comparison files listed under Question 1 |
| Expert-mixture out-of-fold predictions | `experiments/exploratory-expert-mixture-v3/tables/expert_and_ensemble_predictions.csv` |
| Mixture weights | `experiments/exploratory-expert-mixture-v3/tables/stacking_weights.csv` |
| Mixture uncertainty | `experiments/exploratory-expert-mixture-v3/tables/paired_uncertainty.csv` |

### Method

Permutation importance disrupts one feature in the held-out fold and measures the resulting degradation in the exact evaluated Random Forest realization. It is predictive and model-specific; it is not a causal effect estimate.

### Result

Finance close, temperature, precipitation, and seasonal position recur as important predictive controls. NDVI, NDWI, and EVI are more positively ranked in some 20-day diagnostics, while red-edge NDVI is not consistently useful. USDA variables are conditional and inconsistent. Satellite scene count and valid-pixel count can matter in some folds, which is evidence that observation process must remain separate from crop physiology.

The expert-mixture extension reinforces the lack of stable incremental satellite value: final development-trained stack weights assigned the satellite expert zero weight at all five horizons. It is therefore incorrect to claim that a satellite pattern enabled the system to consistently outperform traditional methods.

## Paper-ready conclusions

1. **Satellite value:** No stable incremental prediction improvement was demonstrated beyond finance, weather, and USDA controls.
2. **Horizon:** No robust incorporation horizon was identified; longer-horizon signals are hypotheses for prospective testing, not established lags.
3. **Patterns:** Financial level/history, weather, and seasonality dominate recurring predictive diagnostics. Some vegetation indices are more favorable at long horizons, but the evidence is model-specific and non-causal.

## Minimum figures and tables for the manuscript

1. Study timeline and information-availability diagram.
2. Data/provenance table: provider, geography, years, availability assumption, and scientific limitation.
3. Primary paired RMSE-delta table by model and horizon with 95% paired intervals.
4. Primary horizon figure with the same paired intervals.
5. Held-out permutation-importance figure, clearly labeled predictive/model-specific.
6. Expert-mixture weights and performance as a post-hoc exploratory extension.
7. Limitations table distinguishing exploratory proxy claims from claims requiring contract-aware prospective data.
