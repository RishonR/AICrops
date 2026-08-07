# Recommended global design

## Direct recommendation

Adopt a **conditional selective-global confirmatory design** rather than retaining only four U.S. states or expanding to every major producer. The economic geography is the target-blind union of countries required to reach 70% of pre-study global corn production and 80% of standardized corn exports. The current revised 2013–2015 PSD feasibility check yields the United States, China, Brazil, European Union, Argentina, and Ukraine, covering 78.14% of production and 85.23% of TY exports. Exact membership must be recomputed from a checksum-frozen December 2016 PSD snapshot before execution.

## Spatial scope

- **United States:** top 10 states ranked by 2015 NASS corn-for-grain production: Iowa, Illinois, Nebraska, Minnesota, Indiana, South Dakota, Kansas, Ohio, Wisconsin, and Missouri. Coverage is 82.86%.
- **China:** Northeast, North China Plain, and a secondary Southwest stratum.
- **Brazil:** Center-West safrinha, South first/second crop, and secondary Southeast.
- **Argentina:** Central core, Littoral, and secondary Northern expansion.
- **Ukraine:** north-central and central-west belts, with a mandatory post-2022 regime flag and sensitivity ending in 2021.
- **European Union:** do not use a homogeneous EU image average. Represent the economic aggregate through frozen major producing strata in France and Romania; report the gap between sampled strata and EU production explicitly.

## Why this design

It captures the dominant global production/export channels while limiting country count. It preserves country identity, permits economically interpretable production/export aggregates, and stays under a 32-variable M3 increment. It is superior to U.S.-only on economic scope and superior to broad-global coverage on mask feasibility, reproducibility, compute, and statistical complexity.

## Conditional feasibility

The design is not unconditional. The U.S. has annual crop-specific masks; most foreign regions do not. The foreign confirmatory support must therefore be a frozen pre-study static maize-density design, currently MapSPAM 2010, with annual/post-study masks used only as sensitivity analyses. HLS is the preferred consistent reflectance candidate because direct Sentinel-2 SR has incomplete global 2017–2018 coverage. A target-blind metadata pilot must pass before Phase 4.

## Feature hierarchy

1. retain long-form patch/pixel → subregion → country records;
2. form low-dimensional country condition summaries by crop stage;
3. preserve country summaries as model features;
4. add separate fixed production- and export-weighted global summaries;
5. keep raw state/subregion records for deterministic leave-one-region-out recomputation, not unconstrained model columns.

## Timing-safe weighting

Primary weights are fixed 2013/14–2015/16 means from the December 2016 PSD archive. Lagged as-of weights are secondary only after a publication ledger passes. Learned deviations are exploratory, bounded, strongly regularized, and fold-only.

## Required comparisons

- original Iowa/Illinois/Nebraska/Minnesota subset;
- expanded U.S. top-10 benchmark;
- selective global design;
- leave-one-country/region/stage ablations;
- production versus exporter aggregate ablations;
- fixed weights versus equal weights and, if validated, lagged weights.

## Feasibility decision

**CONDITIONAL GO FOR PROTOCOL AMENDMENT; NO GO FOR PHASE 3/4 EXECUTION UNTIL USER APPROVAL AND PRECONDITIONS.** No model or predictive result has been generated.
