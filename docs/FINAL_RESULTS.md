# Final Results: What the Data and Models Mean

## Bottom line

This exploratory proxy study does **not** provide stable evidence that Sentinel-2 vegetation
indices generally improve Corn-futures-proxy forecasts after financial, calendar, weather, and
USDA controls are included.

During 2017--2023 development evaluation, adding the four spectral indices worsened Ridge and
Lasso RMSE at every tested horizon. Random Forest changes were small: the indices were slightly
worse at 1, 3, 5, and 10 trading days and slightly better at 20 days, with the nonlinear
intervals crossing zero. The separate 2024--2025 terminal test contained some favorable point
estimates at longer horizons, but they were model-dependent and did not reproduce a consistent
cross-model development pattern. The scientifically defensible conclusion is therefore **null
or inconclusive**, not that satellite data reliably predict Corn-futures returns.

## Data used

| Dataset | Location | Meaning |
|---|---|---|
| Audited panel | `experiments/final-exploratory-proxy-v8/data/audited_multihorizon_panel.csv` | Complete common-row research universe with all timing and feature columns. |
| Control dataset | `experiments/final-exploratory-proxy-v8/data/control_dataset.csv` | Finance, calendar, weather, USDA, and outcomes without Sentinel variables. |
| Enriched dataset | `experiments/final-exploratory-proxy-v8/data/satellite_weather_usda_dataset.csv` | The same rows/outcomes plus spectral indices and observation coverage. |
| Raw finance | `data/raw/research_proxy/finance/` | 1,542 Yahoo `ZC=F` daily closes; unofficial exploratory target. |
| Raw weather | `data/raw/research_proxy/weather/` | 8,856 Open-Meteo state-days. |
| Raw USDA | `data/raw/research_proxy/crop_progress/` | 756 state observations from 189 archived ESMIS reports. |
| Sentinel features | `data/features/sentinel_state_weekly/` | 36 prior-year-CDL-masked state-season files. |

The complete common-row panel has 844 horizon-specific rows: 169 each at 1, 3, 5, and
10 trading days and 168 at 20 trading days. Development predictions use 70 held-out rows per
horizon from 2017--2023 expanding folds. The terminal 2024--2025 comparison uses 37 rows per
horizon.

## What each variable means

### Controls

- `finance_close`: latest Yahoo Corn-futures-proxy close available at the Friday cutoff.
- `week_sin`, `week_cos`: annual position without a discontinuity between calendar weeks 52 and 1.
- `weather_tmax_c_mean`: recent four-state maximum-temperature condition.
- `weather_precip_mm_sum`: recent four-state precipitation accumulation.
- `crop_progress_pct_mean`: available USDA Corn Good-plus-Excellent percentage, invalidated
  after 14 days rather than carried across seasons.

### Satellite indices

- `satellite_ndvi_mean`: canopy greenness/vigor proxy.
- `satellite_evi_mean`: vegetation signal with additional atmosphere/background correction.
- `satellite_ndwi_mean`: vegetation/water-status proxy from NIR and SWIR.
- `satellite_red_edge_ndvi_mean`: chlorophyll/canopy sensitivity using Sentinel's red-edge band.

### Observation-process diagnostics

- `satellite_scene_count`: number of source scenes entering the weekly state summaries.
- `satellite_valid_pixel_count`: Corn-mask pixels remaining after quality filtering.

Coverage fields can encode cloudiness, season, orbit/acquisition mechanics, or crop extent. They
are not automatically physiological measurements. The primary estimand excludes them and adds
only spectral indices; coverage-only and all-satellite comparisons are secondary diagnostics.

## How to read the metrics

- **RMSE:** square-root mean squared forecast error; lower is better and larger misses receive
  extra weight.
- **RMSE delta:** augmented RMSE minus control RMSE. Negative favors augmentation; positive
  favors controls.
- **Relative RMSE change:** delta divided by control RMSE. `-5%` means a five-percent reduction
  in error; `+5%` means a five-percent increase.
- **MAE:** average absolute forecast error.
- **Out-of-sample R²:** improvement over a zero-return forecast. Negative values mean worse than
  predicting no price change.
- **Direction accuracy:** fraction of correctly predicted return signs.
- **95% paired interval:** uncertainty from 5,000 non-circular moving blocks constrained within
  seasons. Crossing zero means the data do not distinguish improvement from deterioration.

Intervals are descriptive exploratory uncertainty. They do not correct all comparisons across
five horizons, three fitted model families, and several sensitivities.

## Direct answer to Question 1: does satellite data improve forecasts?

**Not reliably.**

The primary controls-plus-indices comparison shows:

- no development horizon at which all three fitted model families improve;
- clear development deterioration for several regularized linear comparisons;
- only a small, uncertain 20-day Random Forest development improvement;
- mixed terminal-test point estimates that depend on model and horizon;
- no stable pattern that survives both development and the sealed terminal period.

Random Forest, the nonlinear model, provides the clearest horizon summary:

| Horizon | Development RMSE change | Terminal RMSE change | Reading |
|---:|---:|---:|---|
| 1 day | +0.62% | -1.41% | both paired intervals cross zero |
| 3 days | +1.08% | -0.65% | both paired intervals cross zero |
| 5 days | +1.21% | +4.99% | terminal deterioration interval is above zero |
| 10 days | +2.06% | +1.53% | development deterioration interval is above zero; terminal is inconclusive |
| 20 days | -0.83% | -1.19% | favorable points, but both intervals cross zero |

Positive values mean the satellite-index model made larger errors. The table therefore does not
show a reliable nonlinear gain. Terminal 20-day Ridge improves by 8.61% with an interval barely
below zero, but development 20-day Ridge worsens by 5.12% with an interval crossing zero. That
cross-period reversal is why the isolated terminal estimate is not treated as confirmation.

The final terminal table must be read separately from development:

```text
experiments/final-exploratory-proxy-v8/tables/final_2024_2025_paired_comparisons.csv
```

The strongest favorable terminal estimate is not enough to overturn the development evidence,
because it is one model/horizon among many and was not consistently supported before the final
period. A null result is a valid research result.

## Direct answer to Question 2: which patterns matter?

The held-out Random Forest importance analysis suggests:

1. finance close, temperature, precipitation, and seasonal position often dominate short and
   intermediate horizons;
2. spectral indices have weak or negative average importance at many 1--10-day comparisons;
3. NDVI, NDWI, and EVI become more positively ranked at 20 days, while red-edge NDVI does not;
4. scene/valid-pixel coverage can matter in some folds, proving why coverage had to be separated
   from crop physiology;
5. USDA Corn condition contributes inconsistently and is often smaller than weather/finance.

These rankings use the same fold-specific Random Forest realization as evaluation and remain
predictive diagnostics, not causal effects. Correlated indices can divide or
mask each other's permutation importance, and negative importance means the fitted model would
have performed better if that feature's information had been disrupted in those held-out folds.

Leave-one-state-out results do not identify one indispensable state: state-exclusion intervals
mostly cross zero. The statewide equal-weight signal is therefore not demonstrably driven by a
single geography, but the small sample also limits state-level conclusions.

## Direct answer to Question 3: how fast are effects integrated?

**No robust integration horizon is identified.**

The most plausible hint is at 20 trading days:

- satellite indices receive more positive Random Forest importance there;
- the development Random Forest point estimate is slightly favorable;
- some terminal linear/nonlinear estimates are favorable.

However, the evidence is inconsistent across models and periods, and the shorter-horizon results
often favor controls. The result supports only the cautious hypothesis that crop-condition
information, if useful, may operate over several weeks rather than immediately. It does not
establish a 20-day market-integration lag.

## Weather and USDA controls

Weather/USDA controls sometimes improve the nonlinear Random Forest over finance/calendar alone,
particularly around 3--5 development-day horizons, but linear models frequently deteriorate.
The terminal intervals are broadly inconclusive. These variables therefore provide useful
conditional information for some nonlinear folds, not a universal forecasting advantage.

## Models and hardware

The fitted artifacts are under:

```text
experiments/final-exploratory-proxy-v8/models/
```

For each horizon, the repository saves Ridge, Lasso, and Random Forest models for conventional
controls, controls plus indices, and controls plus all satellite fields. Random Forest used all
28 logical processors on the Intel i7-14700KF. The AMD RX 7800 XT was not used because the locked
Torch build is CPU-only and the sample does not justify neural fine-tuning.

Saved all-row models are deployment/reuse artifacts, not evidence of held-out performance.
Scientific metrics come only from saved held-out predictions.

## Limitations

1. Yahoo `ZC=F` is not official CME settlement data and has no verifiable maturity/roll identity.
2. Yahoo, Open-Meteo, and Sentinel availability is retrospectively assumed, not reconstructed
   from historical as-of archives.
3. Sentinel features are equal-weight statewide summaries, not the configured 20/25-km grid.
4. The terminal comparison has only 37 weekly rows per horizon.
5. State-week indices are correlated and can make individual importance unstable.
6. Multiple model/horizon/sensitivity comparisons make isolated favorable intervals vulnerable
   to chance.
7. The study predicts a continuous proxy, not individual nearby/intermediate/December contracts.
8. Provider redistribution terms must be reviewed before data publication.

## Publication wording

A supportable abstract-level result is:

> In an exploratory 2017--2025 study using an unofficial continuous Corn-futures proxy,
> vegetation-index augmentation did not consistently reduce out-of-sample forecast error beyond
> financial, seasonal, weather, and USDA controls. Some longer-horizon and nonlinear estimates
> were favorable, but they were model-dependent and not stable across development and terminal
> seasons. Satellite coverage variables also carried observation-process information, requiring
> separation from biophysical indices. The evidence therefore motivates, but does not establish,
> a multi-week satellite-information effect.

Do not replace “proxy” with “official futures settlement,” claim causality, claim profitability,
or report an isolated favorable comparison as the study-wide conclusion.
