# December 2016 USDA FAS PSD Source Audit

## Decision

**RESOLVED.** A reproducible, genuine pre-study USDA FAS PSD release was obtained. It is not a current-revised extract.

## Canonical source

- Official release inventory: <https://apps.fas.usda.gov/psdonline/DatasetHandler.ashx?returnType=ARCHIVE_DATA_SET&year=2016&month=December>
- Official ZIP: <https://apps.fas.usda.gov/psdonline/downloads/archives/2016/12/psd_grains_pulses_csv.zip>
- Immutable byte-identical fallback: <https://web.archive.org/web/20250217083028id_/https://apps.fas.usda.gov/psdonline/downloads/archives/2016/12/psd_grains_pulses_csv.zip>
- Contemporaneous publication record: <https://esmis.nal.usda.gov/api/v1/release/findByPubId/1678?page=9>
- Contemporaneous report: <https://esmis.nal.usda.gov/sites/default/release-files/zs25x844t/w6634406h/6395w743r/grain-market-12-09-2016.pdf>

The inventory endpoint requires `month=December`; `month=12` is not equivalent and returned HTTP 500 during the audit.

## Identity and vintage

- USDA HTTP Last-Modified: `2016-12-09 17:05:49 GMT`
- ZIP member: `psd_grains_pulses.csv`
- ZIP member timestamp: `2016-12-09 12:04:12` (archive-local timezone unspecified)
- Internet Archive capture: `2025-02-17 08:30:28 UTC`
- CDX digest: `AQWDBVHWDI7RNIZGRTMVF4LN3NNLUOTJ`
- ZIP bytes: `2,483,559`
- ZIP SHA-256: `df2d7f2629168fab415eed516defef402def560465b61cbaa69d13042a19bfaa`
- CSV bytes: `43,211,017`
- CSV CRC32: `99014d75`
- CSV SHA-256: `06235893da544957c2f94a3819f1273e7f7ccb7988a42fa5d04071a863f502d0`
- ZIP integrity: PASS
- USDA and Wayback bytes: identical

The dated path, HTTP/member timestamps, dated publication, and material differences from current PSD prove this is a historical as-of release. A comparison against July 2026 current grains data found 268 differing values among 1,035 common Corn production/TY-export/TY-import keys. Argentina 2013 production, for example, is 26,000 thousand MT in this archive versus 32,500 in the current file.

## Schema used

Columns are `Commodity_Code`, `Commodity_Description`, `Country_Code`, `Country_Name`, `Market_Year`, `Calendar_Year`, `Month`, `Attribute_ID`, `Attribute_Description`, `Unit_ID`, `Unit_Description`, and `Value`.

For `Corn` (`0440000`):

- Production: attribute `028`
- Local-marketing-year imports: attribute `057` (not used for standardized trade ranking)
- TY imports: attribute `081`
- TY exports: attribute `113`
- Unit: `08`, `(1000 MT)`
- Market years 2013, 2014, and 2015 mean 2013/14, 2014/15, and 2015/16.
- TY trade uses the contemporaneous uniform October–September basis for corn/coarse grains.
- All required attributes contain 119 geographies per baseline year, including the EU aggregate.

EU member-state rows must not be combined with the EU aggregate. The PSD Corn table uses the EU aggregate for economic selection; later satellite geography uses separately defined producing strata, not the aggregate as a spatial region.

## Frozen rule replay

The builder used no financial outcomes, weather, imagery, embeddings, model predictions, correlations, or 2017–2025 outcomes. It:

1. computed 2013/14–2015/16 means;
2. required at least two valid baseline years;
3. sorted production and selected the smallest prefix reaching 70%;
4. independently sorted TY exports and selected the smallest prefix reaching 80%;
5. froze the union.

The production prefix is United States, China, Brazil, and European Union, reaching 72.4292%. The export prefix is United States, Brazil, Ukraine, and Argentina, reaching 83.4758%. The exact union is United States, China, Brazil, European Union, Argentina, and Ukraine.

Union coverage is:

- world production: `0.7803987966835623` (78.03987966835623%);
- world TY exports: `0.8555945778048374` (85.55945778048374%).

Imports were computed for control design, not satellite admission. Japan, EU, Mexico, South Korea, Egypt, Vietnam, Iran, Colombia, Taiwan, Algeria, and China are among the largest pre-study TY import exposures. Import relevance remains an M2 demand/balance-sheet concept.

## Reproduction

Run:

`uv run python scripts/build_global_scope_finalization.py --psd-archive <path-to-verified-zip>`

The builder verifies member/schema/unit/duplicate/nonnegative constraints and writes the frozen selection and separate fixed weight tables. The required archive SHA-256 is embedded in every output row.
