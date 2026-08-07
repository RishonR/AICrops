# Global non-satellite control framework

## Principle

Satellite information must be tested against information the market could already know without satellite imagery. Public balance-sheet revisions, crop reports, and weather available before each forecast origin belong in M2; otherwise M3 may receive credit for rediscovering public information.

## Required control families

| Family | Candidate authority | Timing rule |
|---|---|---|
| Global/country weather | ERA5-Land; national weather where historically archived | Use only observations whose acquisition/release time precedes origin; document retrospective-reanalysis limitation. |
| WASDE world corn | USDA WASDE dated TXT/XLS/XML/PDF archive | Last release timestamp strictly before origin. Preserve vintage; never use a current revised table. |
| PSD production, consumption, stocks, trade expectations | USDA FAS monthly historical PSD ZIP | Last archived snapshot before origin; local MY and standardized TY retained separately. |
| Export/import expectations | FAS Grain: World Markets and Trade and PSD | Release-time join; do not forward-fill across undocumented revisions. |
| Stocks-to-use | Derived from same-vintage PSD/WASDE fields | Numerator and denominator must come from one vintage. |
| U.S. crop progress/official estimates | USDA NASS dated releases | Publication timestamp plus documented market-availability lag. |
| Foreign official estimates | IBGE/CONAB, MAGyP, NBS, Ukrstat, Agreste/Eurostat | Include only where dated historical vintages can be reconstructed; otherwise omit primary and document. |

## Proposed M2 change

Retain the Phase 2 market and seasonal controls. Add a compact global balance-sheet block: latest known world production, ending stocks, stocks-to-use, U.S. exports, aggregate competitor exports, and major-importer demand expectations. Add stage-aligned global weather summaries for the same selected production regions, using the same fixed economic weights but not satellite pixels.

Cap new global M2 variables at 16. Freeze definitions before any M3/M4 model run. Region selection and control inclusion must not inspect returns.

## Release-time feasibility

USDA ESMIS exposes dated WASDE releases throughout 2017–2025 in machine-readable TXT/XLS/XML for many months. PSD offers monthly historical downloads back to 2006. This supports an as-of panel in principle, but no panel was built in this review. National foreign archives have uneven revision and release-time accessibility.

## Sources

- WASDE archive/publication: https://esmis.nal.usda.gov/publication/world-agricultural-supply-and-demand-estimates
- Grain: World Markets and Trade: https://esmis.nal.usda.gov/publication/grain-world-markets-and-trade
- PSD downloads: https://apps.fas.usda.gov/psdonline/app/index.html#/app/downloads
- ERA5-Land: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
