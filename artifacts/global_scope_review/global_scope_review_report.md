# Global scope methodological redesign and feasibility review

## Executive decision

**Recommendation: conditional selective-global design.** Replace the four-state-only primary geography only through the proposed, unapproved amendment. The selective design uses an expanded top-10 U.S. Corn Belt plus China, Brazil, Argentina, Ukraine, and spatially explicit EU producing strata. Retain the original four states as a required robustness subset. Reject broad 85–90% global satellite coverage because mask heterogeneity, crop-calendar burden, rights, compute, and 242-origin dimensionality make it less credible.

**Gate:** conditional go for amendment consideration; no go for Phase 3/4 execution until explicit user approval, a checksum-frozen December 2016 PSD selection replay, region rights/mask checks, and a target-blind HLS coverage pilot.

## Governance and timing

The governing sources were read completely: `docs/frozen_research_protocol.md`, `configs/research_protocol.yaml`, the approved Phase 1 settlement amendment, and the Phase 2 readiness/report/manifest. Relevant geography, satellite, weather, crop-mask, weighting, and research-design code/docs were audited.

This concern was formalized on 2026-08-07 after the Phase 2 financial panel but before authoritative weather, authoritative satellite, Prithvi, M0–M4, predictive results, and significance tests. No target-return correlation or model performance selected a country or weight.

## Quantitative agricultural evidence

### U.S. coverage

The strict pre-2017 rule ranks 2015 corn-for-grain production from the USDA NASS Annual Summary released 2016-01-12. Top 4 coverage is 56.17%; top 8, 76.03%; top 10, 82.86%; top 12, 87.73%; top 15, 92.36%. Top 10 balances coverage and feature cost. Exact state rows and source hashes are in `us_corn_state_coverage.csv`.

### Global production and trade

USDA FAS PSD is the preferred supply/use authority. It supplies area harvested (1,000 ha), yield (MT/ha), production, local-MY imports/exports, standardized TY imports/exports, domestic consumption, and ending stocks (1,000 MT). `global_corn_market_inventory.csv` preserves 2017–2025 values for 19 major production/trade/import geographies, source-vintage fields, definitions, units, shares, and the source ZIP hash.

The current revised 2013–2015 feasibility replay shows that the union required for 70% production and 80% standardized exports is United States, China, Brazil, European Union, Argentina, and Ukraine. It covers 78.14% of production, 85.23% of exports, and 14.64% of imports. Import exposure is intentionally not optimized by satellite geography; major import demand belongs in M2 controls. The current replay is not the final timing-safe selection vintage.

Production share, export share, import share, and domestic-use share remain separate. Large domestic producers, export competitors, and import-demand centers affect CBOT through different channels. No arbitrary materiality score is authorized.

## Geography and hierarchy

### Proposed United States

Iowa, Illinois, Nebraska, Minnesota, Indiana, South Dakota, Kansas, Ohio, Wisconsin, and Missouri. Long-form state identity is retained; the model receives low-dimensional fixed aggregates. IA+IL+NE+MN remains the original robustness subset.

### Proposed international scope

- China: Northeast spring maize; North China Plain summer maize; secondary Southwest.
- Brazil: Center-West safrinha; South first/second crop; secondary Southeast.
- Argentina: central early/late core; secondary Littoral and northern expansion.
- Ukraine: north-central and central-west belts, with a post-2022 regime flag and pre-invasion sensitivity.
- EU: no homogeneous EU image. Use frozen producing strata in France and Romania and report incomplete EU representation.

The hierarchy is patch/pixel → producing subregion → administrative region → country → global production/export aggregate.

## Mask feasibility

U.S. CDL is the only reviewed complete national annual maize-mask sequence for 2017–2025. France is the strongest foreign annual-map candidate but needs an exact archive/code/license audit. China and Brazil have bounded annual products; Argentina, Ukraine, and Romania lack verified complete annual sequences. WorldCereal is crop-specific and 10 m but currently documents a 2021 product collection, so it is retrospective for earlier origins. MapSPAM 2010 is crop-specific static allocation at 5 arc-minute resolution under CC BY 4.0; it is a reproducible pre-study density support, not an observed field mask.

Primary foreign sampling is therefore conditional on static MapSPAM-style support and must be interpreted as condition over persistent maize-production zones. Annual/post-origin maps are sensitivities only. Generic cropland cannot substitute for maize.

## Remote sensing

Sentinel-2 nominally offers five-day revisit, but Earth Engine warns that 2017–2018 L2 surface-reflectance coverage is not global. NASA HLS v2 harmonizes Landsat and Sentinel to 30 m with nominal 2–3 day combined observations and is the recommended common-source candidate. This review made only source/metadata feasibility checks; it did not process an authoritative archive.

M3 uses broad server-side crop-support reductions and deterministic stratified sampling only when needed. M4 uses repeated sites stratified by producing region, maize-density quantile, and spatial tile. Corn density governs sampling; production/export weights govern economics.

## Crop calendars

Global features align to crop stage, not calendar week. The design distinguishes Brazil first crop/safrinha, Argentina early/late maize, China spring/summer systems, and cross-year crop seasons. Typical calendars are tasking priors; annual inferred phenology is secondary.

## Weighting

Primary fixed weights use 2013/14–2015/16 means from the December 2016 PSD archive. `GLOBAL_PRODUCTION_CONDITION` and `GLOBAL_EXPORTER_CONDITION` are separate. Final realized 2017–2025 quantities are prohibited as contemporaneous weights. Lagged annual weights require an as-of release ledger.

Learned adjustment is exploratory only: `softmax(log(w0)+delta)`, estimated within training folds, strongly regularized, and bounded to `|delta| <= log(1.5)`. It cannot select countries or replace the fixed primary.

## M2, M3, and M4

M2 retains Phase 2 market/seasonal controls and may add at most 16 release-timed global balance-sheet/weather variables. Dated WASDE/PSD releases must ensure the market-information comparison is fair.

M3 adds no more than 32 satellite predictors: up to 24 country-condition variables and 8 production/export/dispersion/coverage summaries. M4 adds at most 24 fold-fitted pooled embedding components. Any confirmatory fit receives at most 48 new non-market variables. Raw patch/pixel records are never model columns.

## Interpretability and assimilation

Planned analyses are leave-one-country, leave-one-region, production/export aggregate, and crop-stage ablations. Spectral families preserve vegetation versus moisture interpretation. Nine crop seasons are insufficient for flexible country-specific horizons; freeze 0/1/2/4-week lags, treat country horizons as secondary, and emphasize global production/exporter innovations.

## Computational feasibility

Server-side M3 reduction is feasible in batches; local all-pixel storage is not. M4 planning implies roughly 45,000–90,000 patch-times, embedding storage below 0.3 GB before metadata, and tens of GB of chips/caches. Current CPU-only PyTorch and unverified AMD acceleration imply hours-to-days on a compatible GPU or days-to-weeks on CPU. All-pixel Prithvi is rejected.

## Alternative designs

1. Expanded U.S. only: strongest measurement, incomplete economics.
2. Selective global: recommended balance of economics, feasibility, interpretability, and sample discipline.
3. Broad global 85–90%: rejected for confirmatory use.

## Limitations and unresolved gates

- December 2016 PSD archive has not yet been sealed/replayed; named geographies are provisional.
- Foreign annual maize masks are incomplete.
- EU satellite strata do not represent the full EU aggregate without error.
- Ukraine has a major post-2022 structural break.
- National rights/release-time histories vary.
- Sentinel/HLS usable-observation coverage needs a bounded target-blind pilot.
- Static masks create rotation and expansion measurement error.

## Provenance status vocabulary

- **Verified historical fact:** a dated historical source or sealed repository artifact directly supports the claim.
- **Current source state:** describes the currently retrieved/revised source, not what was known at a historical origin.
- **Methodological recommendation:** design choice not inferred from returns.
- **Assumption:** plausible mechanism or planning estimate not empirically tested here.
- **Unresolved feasibility question:** blocks or qualifies later execution.

## Source register

1. USDA FAS PSD: https://apps.fas.usda.gov/psdonline/
2. PSD downloads: https://apps.fas.usda.gov/psdonline/app/index.html#/app/downloads
3. USDA NASS 2015 summary: https://esmis.nal.usda.gov/sites/default/release-files/k3569432s/kh04dr985/70795996r/CropProdSu-01-12-2016.txt
4. WASDE archive: https://esmis.nal.usda.gov/publication/world-agricultural-supply-and-demand-estimates
5. USDA CDL: https://www.nass.usda.gov/Research_and_Science/Cropland/SARS1a.php
6. MapSPAM: https://doi.org/10.7910/DVN/PRFF8V
7. WorldCereal maps/calendars: https://esa-worldcereal.org/en/products/global-maps and https://esa-worldcereal.org/en/products/crop-calendars
8. HLS: https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002
9. Sentinel-2 SR: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
10. National sources and research datasets: preserved per row in the subregion, mask, and feasibility CSVs.

## Final status

This packet proposes an amendment; it does not approve it. User approval remains required. Phase 3 remains blocked.
