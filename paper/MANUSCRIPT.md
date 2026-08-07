# Satellite Crop Signals and Corn-Futures-Proxy Forecasting

## An exploratory 2017--2025 walk-forward study with a sealed terminal period

### Abstract

This study tests whether Sentinel-2 crop-condition indices improve forecasts of an exploratory
Corn-futures proxy after financial, calendar, weather, and USDA crop-condition controls. The
sample covers Iowa, Illinois, Nebraska, and Minnesota during 2017--2025. Weekly Friday cutoffs
are linked to 1, 3, 5, 10, and 20 observed-trading-day forward returns of Yahoo Finance `ZC=F`.
The target is explicitly not official CME settlement data and its contract identity and roll
policy are unavailable. Sentinel-2 NDVI, EVI, NDWI, and red-edge NDVI are computed from
statewide, prior-year-CDL Corn masks. Development evaluation is confined to 2017--2023 with
embargoed expanding folds; 2024--2025 is a separately sealed terminal period. The principal
comparison holds rows, folds, targets, and conventional controls fixed and adds only spectral
indices. Across development folds, spectral augmentation does not consistently reduce RMSE:
regularized linear models deteriorate across tested horizons and Random Forest changes are
small and mostly unfavorable, with a weak favorable point estimate at 20 days. Terminal-period
results include some favorable longer-horizon estimates but do not reproduce a stable pattern
across models and periods. Permutation diagnostics assign more positive importance to spectral
indices at 20 days than at shorter horizons, while coverage variables also carry observation-
process information. We conclude that statewide satellite indices do not yet demonstrate robust
incremental forecast value for this futures proxy. A multi-week information effect remains a
hypothesis for testing with official contract-specific settlements, historical as-of archives,
and a larger spatially resolved sample.

**Keywords:** corn futures, Sentinel-2, NDVI, remote sensing, commodity forecasting,
walk-forward validation, temporal leakage

## 1. Introduction

Crop condition is economically relevant to expected supply, yet public crop and satellite
observations may be incorporated into futures prices before a weekly model can exploit them.
Remote sensing could add value by measuring canopy vigor, water status, and chlorophyll-related
signals not fully represented by weather or survey reports. It could also fail for at least four
reasons: market participants may already observe related information; statewide aggregation can
dilute local stress; cloud and acquisition mechanics can masquerade as signal; and a small
seasonal sample makes flexible models unstable.

This study asks:

1. Does adding Sentinel-2 spectral information improve out-of-sample forecasts beyond financial,
   calendar, weather, and USDA controls?
2. Which satellite, weather, or crop-condition patterns appear predictively informative?
3. At what forecast horizon, if any, does crop-condition information appear in the futures proxy?

The design prioritizes timing, row-level pairing, source provenance, terminal-period isolation,
and reproducible local execution. Null or adverse augmentation results are treated as valid.

## 2. Data

### 2.1 Financial target

Daily closes are obtained from Yahoo Finance's chart interface for `ZC=F`. The required
provenance is:

```text
provider=yahoo_finance_chart_exploratory
official_settlement=false
price_field=close_not_official_settlement
series_policy=provider_managed_continuous_contract_unverified
contract_identity=not_available_from_continuous_symbol
revision_policy=current_provider_response_unverified
scientific_status=exploratory_until_validated
```

The collected finance cache contains 1,542 daily observations. Forward log returns begin
strictly after each Friday feature cutoff. Horizons comprise 1, 3, 5, 10, and 20 observed
trading days. Targets are rejected when insufficient future observations are available or when
they cross a long unobserved seasonal gap.

### 2.2 Weather

Open-Meteo historical daily maximum temperature and precipitation are collected for the four
states. The cache contains 8,856 state-day records from 288 bounded requests. Weekly features
summarize information available by each cutoff. Historical availability is retrospective and
must not be represented as a reconstructed real-time archive.

### 2.3 USDA crop condition

Archived USDA ESMIS Corn-condition releases contribute 756 state-report observations from 189
reports. Date-only publications are conservatively assigned next-day availability. Good-plus-
Excellent percentages expire after 14 days and may not carry across crop seasons.

### 2.4 Sentinel-2

Sentinel-2 SR Harmonized imagery is processed through Google Earth Engine for four states and
nine crop seasons, yielding 36 state-season artifacts. Corn masks use the prior year's USDA CDL
to avoid applying an end-of-current-year crop map retrospectively. Cloud/snow quality filters
precede weekly calculation of NDVI, EVI, NDWI, and red-edge NDVI. Scene count and valid-pixel
count are retained as observation-process diagnostics.

The executed analysis uses equal-weight statewide summaries. The preregistered 20/25-km grid
was not executed; this is an explicit exploratory amendment. Historical Sentinel values are
current-archive reconstructions rather than historical as-of snapshots. Staleness is measured
from image observation week-end, not from the later assumed availability timestamp.

### 2.5 Common panel

The final complete-case common-row panel contains 844 horizon rows: 169 each for 1, 3, 5, and 10
days and 168 for 20 days. All principal control/augmentation pairs use exactly identical
`fold × cutoff` keys and targets. Any missing, extra, duplicated, or target-mismatched row fails
closed.

## 3. Methods

### 3.1 Feature families

The conventional controls are latest finance close, sine/cosine week position, temperature,
precipitation, and USDA crop condition. The primary augmentation adds only NDVI, EVI, NDWI, and
red-edge NDVI. Separate diagnostics evaluate indices alone, coverage alone, controls plus
coverage, controls plus all satellite fields, controls without weather, and controls without
USDA.

This separation is essential: scene and pixel counts can reflect clouds, orbit/acquisition
mechanics, processing, crop extent, or season rather than plant physiology.

### 3.2 Temporal evaluation

Seasons 2017--2023 form the development period. Expanding walk-forward folds use 14-row test
blocks after at least 60 training rows. Training rows whose target windows overlap the test
cutoff are embargoed. The terminal 2024--2025 period is excluded from development predictions
and permutation importance, then evaluated once using models fitted on development observations.

### 3.3 Models

The benchmark predicts zero return. Fitted models are Ridge, Lasso, and Random Forest. Ridge and
Lasso use `StandardScaler` fitted only on training rows. Random Forest uses 300 trees, minimum
leaf size 3, deterministic seed 1729, and all 28 logical CPU processors. The AMD Radeon RX 7800
XT is not used because the installed Torch backend is CPU-only and the small tabular sample does
not warrant neural fine-tuning.

### 3.4 Metrics and uncertainty

Metrics include MAE, RMSE, out-of-sample R² against zero return, correlation, and sign accuracy.
The principal effect is augmented RMSE minus control RMSE; negative values favor augmentation.
Uncertainty is estimated with 5,000 paired non-circular moving-block bootstrap repetitions.
Eligible blocks cannot cross season boundaries. This preserves prediction-error pairing and
avoids artificial end-to-start wrapping.

Held-out Random Forest permutation importance measures the increase in test RMSE when one
feature is shuffled. It refits the same fold-specific realization and model seed used in forecast
evaluation. It is predictive, not causal, and correlated indices can share importance.
Leave-one-state-out satellite aggregation assesses geographic sensitivity.

## 4. Results

### 4.1 Primary development comparison

Adding spectral indices does not produce a stable development improvement. Ridge and Lasso
worsen at every tested horizon. Random Forest is slightly worse at 1, 3, 5, and 10 days and
slightly better at 20 days; its paired intervals are broadly inconclusive. The absence of a
consistent model/horizon gain rejects a general claim that satellite indices improve the
controls-only forecast.

Exact point estimates and season-aware intervals are reported in:

```text
experiments/final-exploratory-proxy-v8/tables/development_paired_comparisons.csv
```

### 4.2 Sealed terminal comparison

The 2024--2025 terminal period yields mixed model-dependent estimates. Some longer-horizon
linear or nonlinear point estimates favor indices, while other horizons/models worsen or remain
near zero. Favorable terminal comparisons are not interpreted as confirmation because the
corresponding development pattern is absent and multiple comparisons increase false-discovery
risk.

Exact terminal results are reported in:

```text
experiments/final-exploratory-proxy-v8/tables/final_2024_2025_paired_comparisons.csv
```

### 4.3 Patterns and diagnostics

Finance close, seasonal position, temperature, and precipitation frequently dominate importance
at short and intermediate horizons. Spectral indices often have weak or negative average
importance at 1--10 days; at 20 days, NDVI, NDWI, and EVI rank more positively, while red-edge
NDVI does not.
This creates a plausible multi-week hypothesis but not a robust result. Coverage fields can also
rank positively, confirming that acquisition mechanics must remain separate from physiology.
USDA condition contributes inconsistently.

Leave-one-state-out comparisons generally retain intervals crossing zero. No single state is
shown to be indispensable, although the small seasonal sample limits power.

### 4.4 Forecast horizon

No integration horizon is established. The 20-day results are the strongest hint, but they vary
by model and period. The evidence supports only the hypothesis that any useful crop-condition
signal may operate over several weeks rather than immediately.

## 5. Discussion

The null result has substantive meaning. A liquid commodity proxy may assimilate public weather,
crop-report, and visible vegetation information quickly. Alternatively, the executed statewide
features may be too coarse, retrospective availability assumptions may be optimistic, and the
terminal sample may be too small. Linear deterioration indicates that adding correlated indices
can increase estimation variance despite regularization. Random Forest's weak 20-day behavior
suggests nonlinear interactions worth testing, but not with claims of present forecast value.

Coverage diagnostics illustrate a common remote-sensing risk: a model can exploit when and where
imagery is usable rather than crop condition itself. The primary feature separation prevents
such mechanics from silently becoming evidence for vegetation physiology.

## 6. Limitations

1. The target is an unofficial continuous Yahoo proxy, not official CME settlement.
2. Contract identity, maturity, and roll policy are unavailable.
3. Yahoo, Open-Meteo, and Sentinel are not historical as-of archives in this run.
4. Statewide aggregation does not implement the intended spatial grid.
5. Only nine seasons and two terminal seasons are available.
6. Weekly overlapping horizons limit effective sample size.
7. Multiple models, horizons, and diagnostics make isolated favorable estimates fragile.
8. Permutation importance is non-causal and unstable under correlated features.
9. Provider terms require review before redistributing local caches or derivatives.
10. Results do not establish trading profitability after costs or market impact.

## 7. Conclusion

Sentinel-2 spectral indices do not consistently improve forecast accuracy beyond conventional
controls in this exploratory Corn-futures-proxy study. The data provide no stable answer that a
specific crop pattern is tradable or that markets integrate satellite crop information at a
known delay. Longer-horizon behavior motivates further work, but the current answer to the main
question is null/inconclusive.

A confirmatory extension should obtain official contract-specific CME settlements, preserve
nearby/intermediate/December maturity identity, reconstruct historical as-of source availability,
execute the preregistered spatial grid, increase the number of seasons or markets, freeze a
single model/horizon hypothesis from the current development evidence, and test it once on new
data.

## Data and code availability

The reproducible local bundle is under `experiments/final-exploratory-proxy-v8/`; its complete
artifact inventory records path, byte size, and SHA-256 for every dataset, model, table, figure,
log, and manifest. Source locations and file responsibilities are documented in
`docs/REPOSITORY_GUIDE.md`. Local provider data are not approved for redistribution pending a
terms review.
