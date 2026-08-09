# Interpretable Satellite Feature Specification

## Common-band primary families

The HLS common-band block supports:

1. NDVI = (NIR-red)/(NIR+red) — vegetation condition;
2. EVI = 2.5(NIR-red)/(NIR+6red-7.5blue+1) — vegetation with soil/atmospheric adjustment;
3. NDMI = (NIR-SWIR1)/(NIR+SWIR1) — canopy moisture;
4. NBR2/SWIR moisture = (SWIR1-SWIR2)/(SWIR1+SWIR2) — moisture/stress contrast;
5. exact lag-safe 1-week condition change where both source weeks pass quality;
6. within-region dispersion (IQR or p90-p10) and lower-tail condition summaries.

Red-edge measures are excluded from the primary common-band block because Landsat HLSL30
has no red-edge equivalent. A Sentinel-2-only red-edge extension must remain separate and
cannot change primary country/time composition. Observation-process variables (clear
share, valid count, source count and missing reason) remain auditable and separately
identifiable from biophysical variables.

## Compact M3 increment budget (30 <= 32)

- U.S. top-10 production-weighted absolute condition: 6;
- U.S. top-10 spatial dispersion/lower-tail: 4;
- required IA/IL/NE/MN robustness aggregate: 4;
- global production-weighted condition: 4;
- global exporter-weighted condition: 4;
- compact country/producing-strata condition block: 6;
- quality/missingness summaries: 2.

Source tables may be richer, but no state x index x stage explosion enters the confirmatory
fit. Production and export weights remain exactly those approved in v3.
