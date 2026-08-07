# Global Geography and Weighting Amendment — PROPOSED

**Status:** PROPOSED / UNAPPROVED  
**Base protocol:** `1.0.0-phase0`  
**Approved amendment already in force:** `1.0.1-phase1b-settlement-amendment`  
**This document does not authorize Phase 3, Phase 4, or model training.**

## Affected sections

Geography; crop masks; satellite sampling; crop calendars; weather scope; M2 controls; M3/M4 feature hierarchy; production/export weighting; robustness; interpretability; assimilation analysis; data provenance and phase gates. Financial targets, individual December-contract identity, origin calendar, horizons, and Phase 2 outputs are unchanged.

## Reason and timing

The concern was identified after Phase 2 constructed the 242-origin individual-December-contract financial panel. A U.S.-based CBOT contract may reflect global supply, exports, imports, consumption, and stocks. Four states also captured only 56.17% of 2015 U.S. corn-for-grain production.

This proposal is being made:

- after Phase 2 financial data construction;
- before authoritative weather processing;
- before authoritative satellite processing;
- before M0–M4 training;
- before predictive results;
- before significance testing.

No confirmatory predictive result, country correlation, country weight fit, predictive comparison, or significance result was viewed. Preserved 2024–2025 exploratory proxy results exist elsewhere in the repository and are not confirmatory authority; they were not used for this selection.

## Proposed objective geography

Use a checksum-frozen December 2016 USDA FAS PSD snapshot. Compute 2013/14–2015/16 three-year means. Select descending PSD geographies until at least 70% of production is covered; separately select descending geographies until at least 80% of standardized October–September TY exports is covered; use the union, subject to the mask/subregion gate below. No futures outcome may enter the rule.

The current revised PSD feasibility replay provisionally yields the United States, China, Brazil, European Union, Argentina, and Ukraine, covering 78.14% of production and 85.23% of TY exports. This list is provisional until the December 2016 archive is sealed and replayed. Any different replay result requires updating this proposal before approval or execution.

### United States

Use the top 10 states by 2015 NASS corn-for-grain production published January 12, 2016: Iowa, Illinois, Nebraska, Minnesota, Indiana, South Dakota, Kansas, Ohio, Wisconsin, and Missouri. They captured 82.86% of 2015 U.S. output. Preserve Iowa + Illinois + Nebraska + Minnesota as the original robustness subset.

### International subregions

Use fixed producing macrostrata in `artifacts/global_scope_review/international_subregions.csv`. Do not treat national averages as sufficient. Do not treat the European Union as one homogeneous image region; represent it through frozen producing strata in France and Romania and report incomplete EU spatial representation.

## Sampling hierarchy and masks

`pixel/patch → producing subregion → state/province/oblast/department → country → global aggregate`

Corn density controls spatial sampling and within-region aggregation only. Economic weights are separate.

- U.S. primary mask: prior-year USDA CDL Corn class.
- Foreign primary support: a frozen pre-study crop-specific static maize-density surface, with MapSPAM 2010 as the currently reproducible candidate.
- Generic cropland is not a maize mask.
- Post-origin annual maps, including WorldCereal 2021 for earlier years, are retrospective sensitivities only.
- Every foreign region requires at least two producing strata, explicit mask classification, license/access record, and coverage diagnostics.
- Ordinary indices use broad server-side aggregation when feasible; deterministic probability sampling across subregions, density quantiles, and spatial tiles is the fallback.
- Prithvi uses repeated deterministic stratified patch sites. Patch count is frozen from a target-blind cloud/variance/compute pilot, not futures outcomes.

## Crop calendars

Align features by crop stage, not U.S. calendar week. Preserve `crop_season_id`, days since typical planting, growing-season fraction, and stage bin. Separate Brazil first crop/safrinha, Argentina early/late maize, and China spring/summer systems. Typical calendars are frozen tasking windows; annual phenology is secondary until validated.

## Weighting hierarchy

Primary country summaries use separate fixed priors:

`GLOBAL_PRODUCTION_CONDITION_t = Σ_i w_i,production × condition_i,t`

`GLOBAL_EXPORTER_CONDITION_t = Σ_i w_i,export × condition_i,t`

Weights use December-2016-vintage 2013–2015 means. Production and export weights are never blended into one unexplained score. Final realized 2017–2025 production/trade is prohibited for contemporaneous weighting. Equal weights are a sensitivity; lagged annual weights require an as-of publication ledger.

A constrained learned adjustment `softmax(log(w0)+delta)` is exploratory only, fold-only, strongly regularized, bounded to `|delta| <= log(1.5)`, and may not alter geography. The fixed-weight model remains primary.

## Weather and M2 implications

Expand weather to selected global production regions and align it by crop stage. ERA5-Land is the common feasibility candidate, with retrospective-reanalysis limitations documented. Add no more than 16 release-timed global controls: latest pre-origin WASDE/PSD world production, ending stocks, stocks-to-use, U.S./competitor exports, major-import demand, and selected-region weather. The aim is to test satellite information beyond what the market already knew.

## M3 implications

Preserve six low-dimensional economic-geography condition blocks, separate global production/exporter aggregates, and long-form subregion records. Hard cap the added M3 satellite block at 32 predictors. Leave-one-country/region and stage ablations recompute aggregates from frozen data; they do not select geography.

## M4 implications

Pool Prithvi patches to subregion/country summaries before modeling. Limit the pooled embedding block to 24 fold-fitted components. All-pixel embeddings and unconstrained patch columns are prohibited. Current local CPU-only PyTorch makes M4 conditionally feasible, not guaranteed.

## Robustness and assimilation

Required comparisons: original four states; expanded U.S. top 10; selective global; equal/fixed weights; leave-one-country/region; production/export aggregate ablations; crop-stage ablations. Country-specific 0/1/2/4-week assimilation analyses are secondary and limited-power with nine crop seasons. Primary assimilation focuses on fixed global production/exporter innovations.

## Known limitations

Foreign annual maize masks are incomplete; static support induces rotation/expansion measurement error. Direct Sentinel-2 SR has incomplete global 2017–2018 L2 coverage, so HLS requires a metadata pilot. EU representation is sampled. Ukraine has a post-2022 structural break. National release archives and rights are heterogeneous. Approximately 242 origins impose strict dimensionality limits. The current revised PSD feasibility replay is not a timing-safe selection vintage.

## Confirmatory-status consequence and preconditions

If approved only after the December 2016 replay and source gates pass, this pre-result amendment can preserve confirmatory intent because it precedes authoritative weather/satellite processing and all model results. Until then, Phase 3 and later work remain blocked.

## User approval required

**Explicit user approval is required. This proposal is not self-approved.**
