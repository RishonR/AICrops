# USDA CDL Authority Audit

USDA NASS CDL is the annual U.S. crop-location authority. The anonymous official
CroplandCROS `CDLS_WM` statistics task verified every 2017-2025 state/year mask. Corn is
class `1` only; Sweet Corn, Pop/Orn Corn and double-crop combination classes are not
silently merged. Native resolution is 30 m through 2023 and 10 m from 2024 (USDA also
distributes a 30 m resample). CDL is public-domain classification data with acknowledgement;
CDL-derived classified area is not an official NASS acreage estimate.

## Timing interpretation

Same-year CDL is a retrospective crop-location measurement, not information available to
a trader at the May-October origins. USDA final annual CDL publication follows the crop
season. Official publication dates are frozen per year in the coverage ledger (2017 CDL:
2018-01-26 through 2025 CDL: 2026-02-27). The base frozen protocol explicitly says
prior-year CDL is the primary timing-safe
mask and same-year final CDL is retrospective only. There is therefore no protocol
conflict: Phase 4B must use prior-year CDL for the primary predictor support; same-year
CDL may be used only for retrospective measurement/audit or a clearly labeled
non-contemporaneous sensitivity. It must never become a future-information predictor.

## Coverage measurement

`us_corn_mask_coverage.csv` contains all 90 state-year rows. Each `valid_pixel_count` is
the exact class-1 count from the official asynchronous CroplandCROS histogram task for the
frozen generalized state polygon. Raw responses, job IDs, response hashes, native
resolution, classified area and spatial fraction are retained. No row is missing and no
non-positive/over-state anomaly was found.

| year | corn_area_hectares | valid_pixel_count |
| --- | --- | --- |
| 2017 | 28215640.17 | 313507113 |
| 2018 | 27603068.49 | 306700761 |
| 2019 | 27707852.34 | 307865026 |
| 2020 | 29080131.75 | 323112575 |
| 2021 | 28852393.23 | 320582147 |
| 2022 | 28016783.46 | 311297594 |
| 2023 | 29308817.88 | 325653532 |
| 2024 | 28494278.61 | 2849427861 |
| 2025 | 29993859.51 | 2999385951 |

Sources: https://www.nass.usda.gov/Research_and_Science/Cropland/ and
https://pdi.scinet.usda.gov/geoprocessing/rest/services/Calculate_Statistics_with_HI/GPServer/Calculate%20Statistics
