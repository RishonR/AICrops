# Target-Blind Spatial Sampling Specification

## M3 ordinary indices

Use broad server-side reductions over all eligible crop-support pixels. For U.S. primary
features the support is prior-year annual CDL Corn class 1; same-year CDL is retrospective
measurement only. For foreign regions the support is the checksum-frozen MapSPAM 2010 v2
`MAIZ` all-technologies harvested-area raster and the permitted language is “satellite
condition of historically maize-intensive producing landscapes.”

Within each state/macrostratum retain source tables with mean, median, p10, p25, p75, p90,
interquartile/standard-deviation dispersion, valid count, clear fraction, snow fraction and
explicit failure reason. Model-facing features use only the compact frozen subset. Full
server-side reduction is preferred. If quota-limited, use deterministic equal-area cells
stratified by positive MapSPAM density quartile, seed 1729, known inclusion probabilities,
and a minimum in every macrostratum; never select convenient scenes.

A state/week is usable only with cloud-free share >=0.50 and >=100 valid crop-support
pixels. Missing reasons remain distinct: `missing`, `quality_failure`, `cloud_failure`,
`insufficient_pixels`, `snow_failure`, `no_source_observation`. The primary pipeline does
not impute, interpolate, forward fill or smooth. No later acquisition may fill an earlier
forecast-compatible week.

Corn/maize density controls spatial sampling and within-region aggregation only.
Production and export weights control economic aggregation only. Frozen production and
export weights are preserved exactly as `{"Argentina": 0.0361672248028519, "Brazil": 0.10024846062439235, "China": 0.28465680025926327, "European Union": 0.08609743977530518, "Ukraine": 0.035727773576752726, "United States": 0.4571023009614346}`
and `{"Argentina": 0.1532150987714675, "Brazil": 0.2294842014828014, "China": 0.00011281555813327856, "European Union": 0.024240881465560884, "Ukraine": 0.16274367437380133, "United States": 0.43020332834823566}` respectively; realized future crop
outcomes are prohibited. State/source-level features and IA/IL/NE/MN recoverability are
preserved even when the confirmatory block is aggregated.
