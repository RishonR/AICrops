# AICrops Project Specification

## Scientific objective
Determine whether realistically observable satellite-derived crop-condition signals from Iowa, Illinois, Nebraska, and Minnesota improve out-of-sample CME corn-futures forecasts across a documented set of listed maturities beyond financial-market, weather, seasonal, and public USDA information; identify coherent patterns associated with any improvement; and estimate the forecast horizon over which incremental information is greatest.

## Research questions and hypotheses
1. **Incremental value:** H0: satellite features add no statistically meaningful out-of-sample value beyond a strong conventional baseline. H1: they add meaningful value.
2. **Patterns:** H0: apparent importance is unstable or spurious. H1: improvement is associated with stable geographic, spectral, temporal, phenological, or anomaly patterns.
3. **Horizon:** H0: no predictive lead is identifiable. H1: incremental value peaks over a measurable interval after realistic availability.

A horizon peak is conditional predictive evidence, not proof of when the market first observed or processed information.

## Scope
- Geography: Iowa, Illinois, Nebraska, Minnesota, retaining reproducible grid/state attribution.
- Main candidate period: growing seasons 2017–2025, subject to source availability.
- Candidate window: March 15–November 15; primary emphasis April–September.
- Frequency: weekly satellite observations aligned to prediction cutoffs.
- Primary instrument: standard CME Corn futures across selected listed maturities, retaining individual contract identity; December is a sensitivity/anchor maturity rather than the sole target.
- Contract design: evaluate a preregistered maturity panel (nearby, intermediate, and December where available) without merging contracts into an unvalidated continuous series; preserve expiry, days-to-expiry, liquidity, and contract-month fields.
- Primary target: log forward return `log(P[t+h] / P[t])`.
- Horizons: 1, 3, 5, 10, and 20 trading days; a validated MVP may initially use 1, 5, 10, and 20.
- Secondary target: return direction. Other targets remain exploratory and inactive until the primary pipeline works.

## Main comparisons
- Naive/minimal, weather-only, finance-only, and financial + weather + USDA baselines.
- Satellite indices only.
- Strong conventional baseline versus the same rows/folds/model procedure plus satellite indices.
- Frozen embeddings only and incremental embeddings after one encoder is validated.
- Indices + embeddings; USDA sensitivity; horizon, state, stage, weighting, mask-policy, and feature-family ablations.

## Minimum viable research pipeline
A small region and short interval must run through validated configuration, geography, crop-mask policy, Sentinel processing, interpretable indices, minimal weather/finance controls, availability alignment, target generation, temporal split, baseline training, metrics, and provenance. Synthetic or fixture data may test mechanics but must be labeled as smoke-test data.

## Success criteria
Satellite imagery helps only if incremental improvement is out of sample, reasonably stable, uncertainty supports a nontrivial effect, meaningful robustness checks survive, and no major leakage mechanism explains it. Pattern and horizon claims require stable, traceable evidence. Null results are valid.

## Exclusions
No random primary train/test split, sole focus on absolute prices, first-step foundation-model fine-tuning, uncontrolled full-scale downloads, causal market-timing claims, deployable-trading claims, or scientific claims from mocks/smoke tests.

## Known limitations and unresolved items
- Actual source availability and licensing may change the 2017–2025 period.
- Same-year final CDL is retrospective and can reveal planted location; primary real-time policy is unresolved pending implementation. Candidate policies are prior-year CDL or a training-history corn-frequency mask, with same-year CDL only as clearly labeled retrospective sensitivity.
- Contract-maturity panel, individual-contract settlement provider, liquidity filter, and any roll/expiry handling remain unresolved; Yahoo continuous `ZC=F` is not sufficient for the final design.
- First-release USDA histories and release timestamps may be difficult to obtain.
- Windows PyTorch is CPU-only in the audited interpreter; AMD GPU is visible through OpenCL, not PyTorch ROCm.
