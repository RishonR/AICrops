# Data Sources

## Current verified collection status

The repository now contains a complete local exploratory collection for 2017--2025:

- Yahoo Finance `ZC=F`: 1,542 daily provider-close observations in nine bounded season caches;
- Open-Meteo: 8,856 state-day temperature/precipitation observations from 288 requests;
- USDA ESMIS: 756 four-state Corn-condition observations from 189 dated reports;
- Sentinel-2 via Earth Engine: 36 checksum-verified state-season weekly feature files.

These are real provider observations, but source access does not remove scientific limitations.
Yahoo is not official CME settlement data and has no verified contract/roll identity. Open-Meteo
and Sentinel histories are retrospective current-archive responses rather than archived real-time
snapshots. ESMIS report dates are historical releases, but the adapter conservatively assigns
next-day noon UTC because historical intraday publication times are unavailable. Raw provider
artifacts remain local and ignored pending terms and redistribution review.

| Domain | Official source/provider | Access / candidate URL | Variables | Coverage / resolution / cadence | Availability and revisions | License/rate/storage caveats | Planned module/status |
|---|---|---|---|---|---|---|---|
| Satellite | Copernicus Sentinel-2 MSI Level-2A via Google Earth Engine | Earth Engine collection `COPERNICUS/S2_SR_HARMONIZED` | crop-masked NDVI, EVI, NDWI, red-edge NDVI, scenes, valid pixels | 2017–2025; weekly state summaries | conservative week-end plus 1.5-day availability assumption; retrospective archive | EE terms/quotas; generated summaries remain local | `aicrops.sentinel_features` implemented; 36/36 state-season artifacts checksum-verified |
| Cloud/quality | Sentinel-2 Scene Classification Layer (`SCL`) | Included in `COPERNICUS/S2_SR_HARMONIZED` | invalid, cloud/shadow, cirrus, snow/ice classes | pixel aligned | same archive caveat as Sentinel | classification/baseline changes may affect coverage | Implemented in `aicrops.sentinel_features`; coverage counts retained |
| Crop mask | USDA NASS Cropland Data Layer via EE | https://www.nass.usda.gov/Research_and_Science/Cropland/ and `USDA/NASS/CDL/<year>` | Corn class 1 | annual CDL | retrospective annual release | same-year mask would create hindsight | Implemented with mandatory prior-year masks; same/future year rejected |
| Boundaries | U.S. Census TIGER/Line states via EE | `TIGER/2018/States` | state geometry and FIPS | state vector | fixed 2018 collection in current extraction | statewide aggregation is a documented sensitivity, not the configured 20/25-km grid | Implemented for Iowa, Illinois, Nebraska, and Minnesota |
| Weather | Open-Meteo archive (keyless) | https://open-meteo.com/en/docs/historical-weather-api | daily maximum temperature and precipitation | 2017–2025; 288 state/month requests; 8,856 state-days | retrospective current archive with exploratory next-day availability assumption | archive/model revisions and terms must be acknowledged | `aicrops.sources.open_meteo` implemented and collected for four states |
| Futures | Licensed official source: CME DataMine CBOT End of Market Summary - Basic Plus `BASPLS_CBOT`; free operational fallback: Yahoo Finance chart `ZC=F` | CME DataMine official API; detailed audit in `corn_futures_free_data_research.md` | CME: official settlement, individual contract, volume, open interest; Yahoo: provider-managed continuous OHLCV proxy | Exact CME history is entitlement-dependent and must be measured from the OAuth file list; Yahoo daily history was observed from 2000 but is not guaranteed | CME delivery timing and revisions follow the licensed dataset; Yahoo historical revision/roll/availability policy is unverified | CME raw files are licensed, local-only, and ignored; Yahoo is rate-limited/non-open and does not identify individual maturities | `aicrops.sources.cme_datamine` implements OAuth listing, immutable downloads, checksums, validation, manifesting, and standard-Corn extraction; no continuous series is created |

## CME DataMine Basic Plus acquisition

The official adapter is executable as a module and loads only local ignored `.env`
credentials with `python-dotenv`. It uses OAuth client credentials and does not use HTTP
Basic authentication. Passwords and bearer tokens are never written to artifacts or logs.

```text
uv run python -m aicrops.sources.cme_datamine list-accessible-files
uv run python -m aicrops.sources.cme_datamine download-cbot-settlements
uv run python -m aicrops.sources.cme_datamine validate-raw
uv run python -m aicrops.sources.cme_datamine extract-corn
```

Raw licensed files and per-file metadata are stored under
`data/raw/cme/cbot_settlements/YYYY/MM/DD/`. The cumulative local manifest is
`data/manifests/cme_cbot_settlements.csv`, and the individual-contract Corn panel is
`data/processed/cme/cbot_corn_settlements.csv`. All generated data remains ignored.
The manifest distinguishes entitlement-visible, downloadable, downloaded, skipped-valid,
and failed files. The extractor accepts only standard CBOT Corn futures and retains source
file ID and SHA-256 lineage; it does not create nearby, continuous, or roll-adjusted targets.
| USDA weekly | USDA NASS Crop Progress and Condition; public ESMIS archived Crop Progress TXT releases; Quick Stats only where coverage permits | https://esmis.nal.usda.gov/publication/crop-progress ; https://quickstats.nass.usda.gov/api | state Corn condition good-plus-excellent percentage | ESMIS weekly in season, dated reports from at least 1995 | ESMIS report date is first-release archive evidence; historical intraday time remains unverified, so adapter uses next-day 12:00 UTC conservatively | ESMIS TXT requires bounded parsing and no API key; Quick Stats requires a key and remains provider-latest/unverified | `aicrops.sources.esmis_crop_progress` implemented and bounded-live validated; Quick Stats remains secondary |
| USDA reports | WASDE, Crop Production, Acreage, Grain Stocks | https://www.usda.gov/oce/commodity/markets/wasde ; https://www.nass.usda.gov/Publications/ | report values and release-window indicators | monthly/periodic | release timestamp, reference period, first/latest values | historical revisions and archived formats | `agriculture/reports.py`, release calendar; missing |
| Related markets | Provider-dependent soybean/wheat/energy/FX/volatility series | unresolved | lagged returns, vol, spreads where justified | trading days | only observations available before cutoff | provider licensing and symbol continuity | optional finance adapters; not yet selected |

## Storage feasibility gate
Before bulk EE work, estimate scenes, grid-weeks, valid pixels, export/task count, imagery and embedding bytes, runtime, and quotas. Current disk has only 135 GiB free. Sample mode, dry run, bounded concurrency, resumable manifests, checksums, and maximum-download safeguards are mandatory.
