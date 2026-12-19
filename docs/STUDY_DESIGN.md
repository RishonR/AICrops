# Study design

```mermaid
flowchart TD
    A[US HLS imagery and prior-year crop masks] --> C[Validate measurements and source times]
    B[Foreign MODIS observations and fixed site weights] --> C
    C --> D[Build raw indices and training-only anomalies]
    E[Market, weather, calendar and USDA information] --> F[Matched rolling forecast comparison]
    D --> F
    F --> G[Accuracy, signal stability, lead time and uncertainty]
```

## Target and comparisons

The target is the return on the individually identified December CBOT corn contract. The primary comparison pairs the conventional baseline and the hybrid satellite model on the same enrolled forecast origins. Secondary comparisons inspect US and foreign contributions, coverage indicators and index families. Forecast horizons are one, two and four weeks. The satellite information cutoffs are one day and one, two and four weeks before the relevant forecast time.

Train initially on 2017–2020 and perform rolling development evaluation in 2021–2024. Keep the 2025 current-study holdout sealed through development. Learn expectations, imputations, and scaling within training folds. Preserve the full evaluation cohort. Record verified exclusions, missingness, and fallback usage per origin.

## Measurement requirements

| Level | Minimum requirements |
|---|---|
| US state-week | Verified sources and acquisition times, at least 100 valid pixels and at least 50% usable crop support. Each usable index needs a finite value and positive count. |
| US aggregate | At least 70% of the ten-state prior-year production weight per index. Sensitivities use 80% and 90%. |
| Foreign site and country | Four complete MODIS 8-day periods before cutoff, at least 100 finite pixels and 50% nominal site support per index, then at least 70% represented weight within each country. |
| Global aggregate | At least 90% of selected-country production weight per index. |

Record unfinished processing, verified source absence and quality exclusions separately. The historical cutoff enforces the acquisition-time boundary. A real-time availability or trading study also needs product delivery timestamps and a feasible execution rule.

## Interpretation

Report paired forecast errors and effects by season and examine how availability, geographic scope and removal of feature families change the result. Correlated indices may produce several plausible rankings. Dependence and four development evaluation seasons limit precision. Report uncertainty and preserve unfavorable and inconclusive results. Predictive lead time addresses when the available signal helps the model. Market incorporation requires a separate event-time design and timestamped information releases.
