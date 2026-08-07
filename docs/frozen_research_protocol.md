# AICrops Frozen Empirical Research Protocol

**Protocol version:** 1.0.0-phase0  
**Status:** Frozen before any new confirmatory processing, training, or result review under this design  
**Machine-readable authority:** `configs/research_protocol.yaml`  
**Scope:** Phase 0 only

## 1. Protocol status and purpose

This document freezes the empirical design for the next AICrops study. It governs later data validation, weekly panel construction, feature engineering, model fitting, evaluation, inference, interpretation, robustness analysis, and reproducibility. The null result is admissible: satellite information may improve, fail to improve, or worsen out-of-sample forecasts. Existing code and prior exploratory runs are evidence about implementation history, not permission to alter this protocol after results are viewed.

This protocol supersedes the old Yahoo continuous-proxy design for the new confirmatory workflow. Existing exploratory runs remain immutable audit history. No Phase 1 work is authorized by this document.

## 2. Research questions

1. Does satellite imagery improve out-of-sample prediction of Corn futures returns beyond market, seasonal, and weather information?
2. What satellite-derived spatial, spectral, temporal, and crop-stage patterns contribute to any predictive improvement?
3. Over what horizon do satellite-observed crop-condition innovations appear to become reflected in Corn futures prices?

Question 3 concerns predictive association and an estimated assimilation/price-response horizon. It is not a causal claim.

## 3. Confirmed repository state

The repository inspection covered the maintained documentation, YAML configurations, Python package, runners, tests, data schemas/manifests, and experiment metadata; generated binary/provider payloads were inventoried structurally rather than treated as scientific authority. The detailed mapping is in `docs/phase0_repository_design_audit.md` and `artifacts/phase0/repository_evidence.csv`.

Confirmed decisions and capabilities are:

- The authoritative geography is Iowa (FIPS 19), Illinois (17), Nebraska (31), and Minnesota (27), in that order (`src/aicrops/config.py`, `src/aicrops/geo/__init__.py`).
- The intended study span is crop years 2017–2025 and the main table is weekly (`config/default.yaml`, `docs/DECISIONS.md`).
- Availability records, hard timing checks, chronological embargoes, identical-row comparisons, immutable runs, checksums, and out-of-sample prediction persistence already have reusable implementations.
- Existing satellite work contains Sentinel-2 state-week features, prior-year CDL masking, ordinary indices, coverage diagnostics, strict prior-season anomalies, and state ablations. Statewide aggregation—not the earlier proposed 20/25-km grid—was actually executed.
- Existing baseline code provides zero forecasts, scaled Ridge/Lasso, and Random Forest. RMSE, MAE, correlation, directional accuracy, and an OOS-R2 implementation exist, although that OOS-R2 currently uses the zero forecast rather than the M2 control required here.
- Existing frozen-encoder infrastructure can freeze a generic Hugging Face vision encoder, but no validated Prithvi extraction configuration or leakage-safe patch corpus is confirmed.
- Kinetick/NinjaTrader exported 45 individual Corn contract files with `DoNotMerge`, raw hashes, and provider-specific daily OHLC. Those values are labeled settlement-adjusted daily-close candidates, not validated official CME settlements.
- Prior Yahoo-proxy and post-hoc experiments opened 2024–2025 outcomes. Therefore 2025 can be sealed from the new pipeline, but investigators are not naïve to all information from that period.

## 4. Unresolved questions and assumptions

Execution-material unresolved items are listed in `artifacts/phase0/unresolved_decisions.csv`. The principal blockers are:

1. The independent settlement reference and tick-level agreement rule for validating Kinetick daily Close/session semantics.
2. The exact Kinetick session/field interpretation; observed discrepancies with other chart providers prevent automatic official-settlement language.
3. The exact Prithvi checkpoint, license, preprocessing, patch geometry, band order, temporal inputs, and pooling rule.
4. Whether historical volume and open interest are sufficiently complete, correctly timed, and contract-specific.
5. A historical availability ledger for prior-year state production weights.
6. A truly pristine future confirmation season, because 2025 was opened in earlier proxy studies.
7. Verified CBOT first-notice/last-trade calendars and a liquidity/expiry rule for secondary nearby and intermediate panels.
8. Historical real-time availability and redistribution rights for retrospective weather, satellite, crop-report, and derived provider data.

Chosen design thresholds that lack repository validation—50% cloud-free share, 100 valid pixels per state-week, and five observed weather days—are frozen defaults subject only to a pre-outcome data-availability amendment. They must not be changed after model results are examined.

## 5. Primary hypotheses

### 5.1 Predictive-value hypothesis

**H0:** Adding satellite-index features to the market-and-weather control model does not improve out-of-sample forecast performance.  
**H1:** Adding satellite-index features improves out-of-sample forecast performance.

The principal operational test is M3 versus M2 on identical observations, with RMSE as the ranking metric.

### 5.2 Prithvi incremental-value hypothesis

**H0:** Frozen Prithvi embeddings do not improve performance beyond the M2 control model or ordinary satellite indices.  
**H1:** Frozen Prithvi embeddings provide incremental out-of-sample predictive information.

M4 versus M2 tests incremental value relative to controls; M4 versus M3 is interpretive and asks whether frozen representations add information beyond standard indices.

### 5.3 Assimilation hypothesis

**H0:** Satellite-condition innovations have no predictive association with subsequent cumulative December Corn futures returns at 0, 1, 2, 3, 4, 6, or 8 weeks.  
**H1:** Satellite-condition innovations are associated with subsequent cumulative returns at one or more prespecified horizons after multiplicity and dependence are addressed.

No direction or peak horizon is assumed in advance.

## 6. Data sources and provenance

### 6.1 Finance

The expected source is individual-contract Kinetick/NinjaTrader daily data. Each raw record must retain exact instrument, contract month/year, trade date, provider, request range, bar period, trading-hours template, lookup policy, merge policy, export timestamp, byte size, and SHA-256. `MergePolicy.DoNotMerge` must be verified. Raw files are immutable.

Daily Close may be called a **settlement-adjusted close** only after validation. Until then it is a **Kinetick/NinjaTrader provider-specific daily-close candidate**. Provider OHLC/session fields are not automatically official CME open, high, low, close, or settlement.

Before authoritative modeling, compare a stratified sample of at least 45 December contract-dates against an independent settlement source: all available crop years, early/mid/late crop-season windows, holiday-adjacent weeks, and high/ordinary volatility dates. Preserve both sources, field definitions, tick conversions, discrepancies, and adjudication. The exact independent source and tolerance remain unresolved and are blocking.

### 6.2 Satellite

Sentinel-2 surface-reflectance inputs, scene identifiers, acquisition/processing timestamps, cloud/snow masks, crop masks, bands, scale, projection, state/grid identity, valid pixels, cloud-free share, composite membership, source manifests, and checksums must be retained. The primary crop mask uses only information available before the forecast origin; the current default is prior-year CDL. Same-year final CDL is retrospective only.

### 6.3 Weather and crop controls

Weather records must preserve observation, availability, provider/version, location/aggregation, and revision status. Crop-stage/progress controls require dated first-release content and publication/availability timestamps. Provider-latest revised histories cannot represent real-time inputs.

The current Open-Meteo and Sentinel histories use retrospective availability assumptions, and archived ESMIS reports lack a verified intraday release time. These sources may enter an authoritative real-time analysis only after their availability assumptions are explicitly validated or retained as documented conservative approximations. Provider-data and derivative redistribution rights must be resolved before publication or release.

## 7. Contract selection

The primary instrument for crop year `YYYY` is that year's individual standard CBOT December Corn contract `ZCZYY`: 2017→ZCZ17 through 2025→ZCZ25. No continuous, merged, rolled, or back-adjusted contract is permitted in the primary analysis.

Nearby and intermediate contracts are secondary robustness panels. They must retain maturity role, exact symbol, delivery month, days to expiration, and liquidity fields. A role-selection algorithm must be frozen before outcomes are examined and must avoid first-notice/expiry contamination. Cross-contract returns are prohibited: each target starts and ends on the same contract.

The repository's existing delivery-month buffer is not a verified substitute for exchange first-notice and last-trade dates. Secondary contract panels remain blocked until an authoritative calendar and liquidity/expiry policy are documented.

## 8. Unit of observation

The principal table has one row per `crop year × weekly forecast origin` for each horizon. Forecast weeks are Monday–Friday in `America/Chicago`; the origin is Friday 23:59:59 local time. State features remain separately addressable, plus one regional aggregate.

The primary regional aggregate is weighted using prior-year state Corn production values demonstrably available by the origin. Equal weighting is prespecified sensitivity. If production availability cannot be verified, equal weighting may become primary only through a pre-result amendment.

## 9. Prediction targets

For horizon `h ∈ {1,2,4}` weeks:

`return_t_h = log(settlement_price_t+h / settlement_price_t)`.

Raw price level is not a primary target. The weekly price is the last valid validated settlement on or before Friday within that same Monday–Friday week. For holiday weeks, use the last trading day in the same week. Never carry a price from an earlier week. A week with no trade is excluded as an origin. The endpoint is selected by the identical rule exactly `h` forecast weeks later; a missing endpoint excludes that row/horizon. Duplicate contract-date rows fail validation. The target interval must begin strictly after the forecast origin.

A Thursday-or-prior same-week selection is the single alternative weekly-price robustness rule.

## 10. Feature groups

- **M0, naïve:** zero-return forecast; historical week-of-year seasonal-mean forecast estimated from at least three strictly prior crop years, otherwise zero.
- **M1, market-only:** lagged 1/2/4-week returns; four-week rolling volatility; nearby-to-December and intermediate-to-December spreads; validated volume/open interest; days to expiration; week-of-year seasonal controls.
- **M2, main control:** M1 plus temperature, precipitation, growing degree days, extreme heat, drought/soil moisture where valid, prior-history weather anomalies, and available crop-stage/season controls. M2 is the primary baseline.
- **M3, interpretable satellite-index:** M2 plus NDVI, EVI, NDWI or a frozen moisture index, red-edge measures, SWIR moisture/stress measures, weekly changes, strictly prior-year state-week anomalies, cloud-free share, valid-pixel counts, and explicit coverage/missingness variables. Biophysical and observation-process families remain separately identifiable.
- **M4, Prithvi representation:** M2 plus target-free frozen Prithvi embeddings. Encoder weights remain frozen; no end-to-end fine-tuning is allowed. Dimensionality reduction and all normalization are fitted inside each training fold only. Model/checkpoint identity, license, weight hash, band order, normalization, geometry, timestamps, patch sampling, pooling, and extraction software must be preserved.

## 11. Feature availability and leakage rules

Every source value carries `observation_timestamp`, `availability_timestamp`, and `forecast_origin_timestamp`. A value is usable only if its availability is no later than the origin. Revision status is mandatory.

Primary satellite inputs are shifted by **one complete week**: no image/composite with an observation week ending after the previous complete week may enter the row. Two complete weeks is the frozen robustness lag. Composite membership must be explicit and cannot include future acquisitions.

Preprocessing, imputation, scaling, dimensionality reduction, feature selection, anomaly normals, seasonal means, production weights, and tuning are fit from training data only. Historical anomalies use strictly earlier crop years. Future weather revisions, revised crop reports, post-origin images, labels, and final-test statistics are prohibited. Training rows whose target overlaps a test origin are embargoed. Overlapping labels are retained only with dependence-aware inference.

## 12. Model hierarchy

The principal model is **Ridge regression**, selected because the weekly crop-year sample is small, predictors are correlated, and the repository already has a scaled Ridge pipeline. Each fold uses training-fold median imputation, standardization, and Ridge. Alpha is chosen only by inner expanding-window validation from `[0.01, 0.1, 1, 10, 100]`.

The sole nonlinear specification is a Random Forest with 300 trees, `min_samples_leaf=3`, `max_features=1.0`, and seed 1729. This is secondary. No post-result model-family tournament is permitted. Elastic Net/Lasso, boosting, neural fine-tuning, stacking, and alternative forests are not confirmatory models under this protocol.

M0–M4 use the same eligible rows within each primary comparison and the same fold/tuning budget. M3 versus M2 is primary; M4 versus M2 is secondary; M4 versus M3 is interpretive.

## 13. Training and validation design

Random train/test splits are prohibited. Expanding crop-year folds are:

1. Train 2017–2020; test 2021.
2. Train 2017–2021; test 2022.
3. Train 2017–2022; test 2023.
4. Train 2017–2023; test 2024.
5. Train 2017–2024; final test 2025.

The earliest fold may change only if a pre-model data audit proves insufficient valid history; this requires an amendment and cannot be motivated by performance. All preprocessing and tuning use only pre-test years. Final 2025 cannot influence features, model family, hyperparameters, preprocessing, thresholds, statistical choices, or narrative selection in the new workflow. Every OOS prediction is saved with crop year, origin, horizon, contract, model, feature set, fold, target, prediction, and lineage identities.

**Important limitation:** 2024–2025 proxy outcomes were viewed in earlier exploratory studies. Thus 2025 is an untouched computational test for this newly frozen individual-contract design, but not an investigator-naïve outcome period. Independent confirmation requires a future untouched season.

## 14. Primary and secondary metrics

The primary ranking metric is **RMSE**, fixed before training. Supporting primary metrics are MAE, OOS-R² relative to M2, and predicted-realized correlation. Directional accuracy is secondary.

For satellite model `S` on identical rows:

`OOS-R² = 1 - SSE_S / SSE_M2`.

Positive values favor the satellite model. Report metrics by horizon, test crop year, model, and pooled OOS sample. No metric may be selected after results because it looks favorable.

## 15. Statistical comparison plan

All comparisons are paired on identical crop-year/origin/horizon keys and targets. Report effect sizes, 95% confidence intervals, and p-values.

- Resample **complete crop seasons** as the principal uncertainty blocks; weeks are not independent resampling units.
- Use Clark–West tests for nested M2-versus-M3 and M2-versus-M4 forecast comparisons.
- Address heteroskedasticity and serial correlation. For 1/2/4-week overlapping returns, use horizon-aware HAC lags 0/1/3 as supporting inference; crop-season block inference remains primary.
- Apply Holm correction across the three primary M3-versus-M2 horizon tests. Apply Benjamini–Hochberg FDR within separately labeled secondary/robustness families.
- Do not pool unmatched origins. Do not use conventional independent-week standard errors.
- With few independent crop years, present exact block behavior, leave-year-out sensitivity, and interval width; conventional asymptotic p-values are limited evidence.

No significance is calculated or interpreted in Phase 0.

## 16. Satellite pattern-analysis plan

Prespecified evidence includes standardized Ridge coefficients; held-out permutation importance; SHAP values for the exact predefined Random Forest; feature-family ablations; leave-one-state-out ablations; crop-stage/seasonal-window ablations; stability across test years; and state-by-week/state-by-stage summaries.

Families are vegetation, moisture/SWIR, red-edge, temporal changes, historical anomalies, spatial/state components, and data-quality/cloud coverage. Coverage-only and biophysical-only ablations are mandatory when quality variables rank highly.

A stable pattern requires coherent direction or importance ranking in at least two of the three development test years (2021–2023), no domination by one crop year/state, and corroboration by a family ablation. One large coefficient, SHAP value, or permutation score is insufficient. Attributions are predictive, not causal.

## 17. Market-assimilation analysis

For each state-week/index family:

`satellite innovation = observed satellite condition - expected satellite condition`.

Expected condition is predicted using a Ridge model fitted only on strictly prior crop years from state indicators, week-of-year Fourier controls, prior satellite observations, contemporaneously available weather, and crop-season trend. It cannot use future observations, full-sample normals, or financial targets. State innovations are retained and aggregated using the frozen regional weights.

Estimate direct local-projection-style regressions of cumulative December-contract returns at 0, 1, 2, 3, 4, 6, and 8 weeks on the innovation plus M2 controls available at origin. Use crop-season block uncertainty and horizon-aware HAC support. Report an **estimated market-assimilation horizon**, **estimated price-response horizon**, or **predictive association**. Never say imagery caused a price movement.

## 18. Robustness checks

The finite set is:

1. December contracts only (primary specification).
2. Nearby and intermediate contract panels.
3. One-, two-, and four-week returns.
4. Ridge versus the single predefined Random Forest.
5. One- versus two-complete-week satellite lag.
6. Prior-year-production versus equal-weight regional aggregation.
7. Ordinary indices versus frozen Prithvi embeddings.
8. Leave-one-crop-year-out analysis.
9. With versus without validated volume/open interest.
10. Matched complete case versus training-fold imputation plus missing indicators.
11. Thursday-or-prior alternative weekly price rule.
12. Exclusion of weeks below satellite coverage thresholds.

Other variants are exploratory amendments and cannot replace primary results.

## 19. Missing-data policy

A state-week satellite observation is unusable if cloud-free share is below 50% or fewer than 100 valid crop-masked pixels remain. Primary analysis uses no interpolation or forward fill and compares M2/M3 (and M4 where applicable) on matched complete cases. A regional row requires all four states for primary aggregation.

Weather weeks require at least five observed daily values; otherwise the week is missing. Futures weeks without a valid same-week origin/endpoint are excluded. Crop controls cannot cross crop years and must satisfy their frozen maximum-age/release rules.

The single missing-satellite robustness uses training-fold median imputation plus missingness indicators; an alternative one-week maximum forward fill is allowed only in that labeled sensitivity. Imputers are fit inside training folds. Every exclusion and imputation is counted by source, state, year, and fold.

## 20. Reproducibility requirements

Authoritative runs preserve source-file checksums, raw and processed manifests, exact contract identifiers, feature dictionaries, fold keys, random seeds, package versions, resolved model configurations, every OOS prediction, fitted preprocessing objects, statistical outputs, logs, run manifests, source availability ledgers, and code/Git identity.

Use seed 1729 plus predeclared purpose-specific offsets. Runs are written to unique staging directories, validated, checksum-sealed, and atomically finalized. No manual spreadsheet edit is allowed. Earlier experiments are preserved and never overwritten. Replay must fail on missing, extra, changed, escaping, duplicate, or unlisted authoritative artifacts.

## 21. Decision rules

- **Statistical evidence:** whether prespecified paired intervals/tests distinguish differences from zero under season-block/HAC procedures.
- **Predictive magnitude:** RMSE and M2-relative OOS-R² effect sizes, assessed in domain context rather than p-values alone.
- **Stability:** persistence across crop years, horizons, frozen models, contract panels, states, and crop-stage windows.

The project does not succeed only when `p < 0.05`; a well-supported null is a valid outcome. Strong evidence requires useful magnitude, uncertainty support, and stability. The research question, RMSE ranking metric, final period, M3-versus-M2 comparison, and Ridge primary model cannot change after final results are seen.

## 22. Prohibited post-result changes

After any confirmatory result is opened, it is prohibited to change the primary question, contract, target, horizons, weekly price rule, state scope, M2/M3 definition, satellite lag, matched-sample rule, primary model, alpha grid, final year, primary metric, statistical family, multiplicity rule, or success language to improve the result. It is also prohibited to add model families, select favorable states/windows, redefine coverage thresholds, drop adverse years, or relabel exploratory work as confirmatory.

## 23. Known limitations

There are only nine candidate crop seasons and fewer independent development seasons, limiting inference. Weekly horizons overlap. Market shocks are shared across states, so state rows are not independent replicates. Kinetick fields are provider/session dependent and not yet independently validated as official settlement. Some distant contracts have low/zero volume. Historical first-release/revision ledgers may be incomplete. Satellite clouds, crop masks, state aggregation, and prior-year weighting introduce measurement error. Statewide summaries may hide spatial heterogeneity. Prithvi may be infeasible or uninformative at this sample size. Prior proxy analysis opened 2025, limiting claims of pristine confirmation.

Direct USDA MARS contract curves currently begin only in late July 2020, so they cannot alone validate 2017–2019. Existing downloaded CME/Kinetick manifests establish acquisition and checksum coverage, not economic-field validity or redistribution permission.

## 24. Phase 0 approval checklist

Phase 0 approval requires:

- [x] all 25 required protocol sections and formal hypotheses;
- [x] individual December contracts and provider-field validation gate;
- [x] weekly log-return targets at 1/2/4 weeks;
- [x] four-state and regional design;
- [x] timestamp/one-week-lag leakage rules;
- [x] M0–M4 hierarchy with M3 versus M2 primary;
- [x] Ridge primary and one Random Forest secondary;
- [x] expanding crop-year folds and computationally sealed 2025;
- [x] RMSE ranking and all required supporting metrics;
- [x] paired season-block, Clark–West, overlap, HAC, and multiplicity plan;
- [x] pattern and assimilation plans;
- [x] finite robustness and missing-data rules;
- [x] reproducibility, decision, and prohibition rules;
- [x] unresolved items separated from confirmed decisions;
- [x] machine-readable YAML agreement and automated validation;
- [x] no Phase 1 execution.

User approval is still required later for unresolved blocking source/Prithvi/confirmation decisions; approval does not authorize changing frozen primary choices after results.

## 25. Amendment procedure

Any change creates a new append-only amendment record before affected outputs are inspected. It must record:

- date;
- reason;
- affected section;
- whether any relevant results had already been viewed;
- expected consequence;
- approver;
- protocol version.

Classify each amendment as:

1. **Implementation correction:** code is brought into agreement with the unchanged estimand.
2. **Data-availability correction:** a source/period is impossible or invalid; preserve evidence and make the narrowest change.
3. **Methodological correction:** a documented flaw requires a new version and, if results were viewed, loss of confirmatory status for affected analyses.
4. **Exploratory post hoc analysis:** explicitly labeled exploratory; cannot replace or redefine the frozen primary analysis.

Never overwrite this version. Store amendments with hashes and link every later run to the exact protocol/config identity. Post-result changes cannot restore an already opened period to untouched status.
