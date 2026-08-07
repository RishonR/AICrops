# Satellite sampling framework

## Separation principle

Corn density determines **where imagery is sampled and how spatial summaries are formed**. Production and export statistics determine **economic aggregation across countries**. The two weight families must never be substituted for one another.

## M3: interpretable indices

Primary order of preference:

1. Apply the timing-safe maize support for the region.
2. Partition support by fixed producing subregion and maize-density quantile.
3. Build weekly or stage-window cloud-screened composites.
4. Reduce NDVI, EVI, moisture/water, and red-edge condition over broad feasible support using area/density-weighted means plus robust dispersion/coverage diagnostics.
5. Require frozen valid-observation and spatial-dispersion thresholds.

Do not select a few convenient scenes. Full server-side reductions are preferred where tractable. If full 30 m reduction exceeds quotas, use a deterministic equal-area grid or probability sample that covers every subregion and density quantile; record inclusion probabilities so Horvitz–Thompson-style area estimates remain possible.

## Evaluated alternatives

| Method | Verdict |
|---|---|
| Full corn-masked pixel aggregation | Best statistical coverage; feasible only through server-side reductions, not raw export. |
| Stratified spatial sampling | Recommended fallback and M4 primary; controls dispersion and compute. |
| Fixed grid sampling | Reproducible but inefficient without density stratification. |
| Production-density-weighted patches | Useful within subregions, but must include a dispersion floor. |
| Quantile-based coverage | Required: sample high/medium/low positive-density strata, not only maxima. |

## M4: Prithvi

Use deterministic, target-blind stratified patch sites. Allocate a minimum to every selected macrostratum, then allocate remaining patches proportional to the square root of static maize area, capped so no one region dominates. Within each stratum, sample across maize-density quantiles and spatial tiles with a fixed seed. Revisit the same sites over time to distinguish temporal condition from changing spatial composition.

The patch count is not selected using futures. It is frozen after a target-blind pilot evaluates cloud-free coverage, embedding variance stabilization, and compute. Pool patches to subregion/country summaries before modeling; never expose hundreds of patch embeddings as unconstrained predictors.

## Observation source

HLS v2 provides harmonized Landsat/Sentinel surface reflectance at 30 m and nominal 2–3 day combined observations. Direct Earth Engine Sentinel-2 SR warns that 2017–2018 L2 coverage is not global. The amendment therefore names HLS as the consistency candidate and requires a bounded metadata pilot before Phase 4.

## Sources

- HLS S30: https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002
- Sentinel-2 SR: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- MapSPAM: https://doi.org/10.7910/DVN/PRFF8V
