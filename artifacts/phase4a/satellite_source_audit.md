# Phase 4A Satellite Source Audit

## Direct authority decision

`PRIMARY_COMMON_BAND_SOURCE = NASA HLS v2`, specifically the union of
`NASA/HLS/HLSS30/v002` and `NASA/HLS/HLSL30/v002`, restricted to the common blue,
green, red, NIR, SWIR1 and SWIR2 surface-reflectance bands and the common Fmask QA.
HLS supplies harmonized 30 m NBAR surface reflectance, a common grid, atmospheric
correction, co-registration, BRDF/view normalization and spectral bandpass adjustment.
The fully paginated NASA CMR pilot found catalogue observations in every 2017-2025 year
at each frozen top-10 U.S. point and during the study period at every frozen foreign point.

`OPTIONAL_SENTINEL2_SPECIFIC_EXTENSION = COPERNICUS/S2_SR_HARMONIZED` may later add
red-edge measures only as a separately labeled extension on an explicitly supportable
period. It cannot replace or silently mix with the HLS common-band primary block.
Earth Engine explicitly warns that its 2017-2018 Sentinel-2 L2 collection is not yet
global; QA60 also has a documented production gap/regime change. Those facts reject it
as the single common 2017-2025 global authority.

The frozen HLS `Fmask` rule rejects fill 255 and the following flags:

- bit 1: cloud;
- bit 2: adjacent to cloud/shadow;
- bit 3: cloud shadow;
- bit 4: snow/ice;
- bit 5: water.

Aerosol bits 6-7 are retained as a separate quality field (`00` climatology, `10` low,
`01` medium, `11` high), with high aerosol excluded from primary valid pixels. Bit 0 is
reserved but unused in HLS v2.0. Flags are not assumed mutually exclusive after resampling.

## Availability and revision semantics

CMR `time_start` is sufficient for this bounded weekly catalogue pilot but is not treated
as exact tile-center sensing time. Phase 4B must retain HLS `SENSING_TIME` for observation
timing and `HLS_PROCESSING_TIME` for generation timing. CMR `updated` is catalogue record
update time, not observation time or proof of contemporaneous publication. HLS is a
versioned reprocessed archive: pin v2.0, collection concept, producer granule ID, CMR
concept ID, acquisition time, catalogue-updated time, request, Fmask logic and checksum.
The primary protocol therefore uses observation time and the frozen complete-week lag;
it does not infer historical tradable availability from the current catalogue.

NASA reports typical HLS availability within 1-2 days after acquisition, not a guaranteed
historical first-publication SLA. It is not sufficiently tight to replace the lag. One
complete week remains primary and two complete weeks remains robustness.
No image acquired in the current forecast week or later can enter a feature.

## Bounded coverage pilot

The pilot queried public NASA CMR metadata from 2016-01-01 through 2025-12-31 at one
frozen representative point per top-10 state and approved macrostratum (`seed=1729`;
exact points and every paginated request URL are in the raw cache and lineage ledger).
Returned rows were required to equal `CMR-Hits`. It combined HLSS30 v2.0
and HLSL30 v2.0 and classified a week as metadata-cloud-eligible when at least one
granule had CMR tile `cloud_cover <= 50%`. This establishes catalogue feasibility only.
It does **not** establish crop-support pixel validity, Fmask snow behavior or 70% retained
MapSPAM support. Those support-wide reductions remain a Phase 4B pre-extraction blocker
for the conditional global path, so no foreign row is promoted from metadata alone.

## Sources

- NASA HLS Earth Engine catalogue: https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002
- NASA LP DAAC HLSL30 v2: https://lpdaac.usgs.gov/products/hlsl30v002
- NASA LP DAAC HLSS30 v2: https://lpdaac.usgs.gov/products/hlss30v002
- NASA HLS User Guide v2: https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
- NASA CMR API: https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html
- Sentinel-2 SR Harmonized catalogue: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- NASA data-use guidance: https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-use-guidance
