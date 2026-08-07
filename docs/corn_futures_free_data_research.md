# Free historical CME Corn futures data — source assessment

Research date: 2026-07-17; amended 2026-07-26. Target: daily CBOT/CME Corn futures,
explicit contract identity, 2017–2025, no data-license fee, legitimate automation, stable
provenance, and publication/redistribution-compatible licensing. A no-cost personal API key,
subject to verification at registration, is acceptable; anonymous access is not a project
requirement.

## Bottom line

**USDA MyMarketNews is the strongest free candidate and should be tested before retaining a
continuous provider proxy.** Its daily grain reports can publish several separately identified
CBOT Corn settlement maturities on one date, which is sufficient to construct nearby,
intermediate, and December-anchor targets. The remaining empirical gate is whether one report
family is complete and consistently structured across 2017–2025. A reported no-cost API-key
registration is not a disqualifier. Until that coverage, schema, and downstream-use status are
verified, the current Yahoo series remains only an exploratory fallback.

## Candidates

### 1. CME Daily Bulletin / Corn Settlements (official; technically ideal, legally unsuitable for automation)

- URLs:
  - https://www.cmegroup.com/market-data/daily-bulletin.html
  - https://www.cmegroup.com/markets/agriculture/grains/corn/settlements.html
  - https://www.cmegroup.com/market-data/daily-settlements.html
  - Licensing route: https://www.cmegroup.com/market-data/license-data.html
- Content: official daily bulletin agriculture tables identify each expiry month. Bulletin fields include opening range, high, low, closing range, settlement, change, volume and open interest (plus life-of-contract high/low in bulletin layouts). Settlement pages expose contract month and settlement/change/volume/open interest.
- History: Daily Bulletin has date-based previous/final bulletins and is the official archive route; in principle covers the requested years, but bulk historical EOD is sold through DataMine rather than offered as an open dataset.
- Access evidence: a direct test of the settlement JSON endpoint for both 2017 and 2025 returned HTTP 403 with CME's message: scripts/software/spiders/robots/agents/scraping mechanisms are “strictly prohibited” by website Data Terms of Use and automated/commercial users should contact CME for another delivery method. Direct bulletin PDF attempts from this environment returned the same block.
- License: no open-data license; CME has a dedicated “License Data Products” route. Website visibility is not permission to automate or redistribute.
- Verdict: **Fails legitimate automation and clear open/publication license**, despite perfect provenance and fields. Do not scrape.

### 2. USDA AMS MyMarketNews grain reports / ESMIS archive (best free candidate; completeness unproven)

- URLs:
  - MyMarketNews API overview: https://mymarketnews.ams.usda.gov/mymarketnews-api
  - Reports documentation: https://mymarketnews.ams.usda.gov/mymarketnews-api/reports
  - New API getting started: https://mymarketnews.ams.usda.gov/mars-api/getting-started
  - Report landing/current PDFs: https://www.ams.usda.gov/market-news/grain-market-news
  - Long-term publication archive: https://esmis.nal.usda.gov/
  - Example archived PDF URL pattern: https://mymarketnews.ams.usda.gov/filerepo/sites/default/files/2887/2026-05-27/1327304/ams_2887_01460.pdf
- Content evidence: searchable AMS PDFs contain a “Closing Settlement Prices (¢/bu)” table with commodity columns and multiple explicit contract identities, e.g. Corn 452.50 (Jul 26), 459.75 (Sep 26), 477.50 (Dec 26), followed by later maturities. This is exactly the nearby/intermediate/December identity needed, but settlement-only (no OHLC/volume/OI in that table).
- Access/history: individual PDFs have stable public URLs and ESMIS is a government archive. The
  documented structured API requires a **personal API key reported as no-cost**. This is compatible with the
  project if the key stays local. I could not yet verify one unchanged report family providing
  every trading day and all required maturities continuously from 2017 through 2025; report
  templates/IDs and archive systems changed.
- License: U.S. federal works are generally public domain, but the settlement numbers are exchange-originated and the specific dataset pages inspected did not expose a dataset-level CC0/public-domain license URL. Attribution to USDA AMS and report/date is straightforward; rights in republishing a compiled CME settlement panel remain insufficiently explicit for the target.
- Verdict: **Best free implementation candidate, but not yet publication-quality**. Promote it
  only after (a) identifying one report series with complete 2017–2025 daily archives, (b)
  measuring all missing trading days/maturities, (c) parsing contract month/year and settlement
  fields from a representative multi-year sample, (d) cross-checking sampled values against an
  independent display source, and (e) confirming downstream use/republication conditions.

### 3. Nasdaq Data Link CHRIS/CME_C1… rank-continuous series (free legacy; deprecated/incomplete)

- Example URL: https://data.nasdaq.com/data/CHRIS/CME_C1-corn-futures-continuous-contract-1-c1-front-month
- Content: rank-continuous contracts (C1, C2, etc.), not immutable expiry identities. Legacy schema is Date, Open, High, Low, Last, Change, Settle, Volume, Previous Day Open Interest.
- History/access: formerly downloadable by CSV/JSON with anonymous limits, but CHRIS has been deprecated and is no longer updated (public issue quoting Nasdaq Data Link support: https://github.com/PacktPublishing/Python-for-Algorithmic-Trading-Cookbook/issues/5). The tested API was blocked by the site's WAF. It therefore cannot cover through 2025.
- License: no clear open redistribution license was visible for the CHRIS CME-derived data; Nasdaq Data Link terms/provider terms apply.
- Verdict: **Fails 2022–2025, contract identity, stability and clear publication license.**

### 4. Yahoo Finance `ZC=F` (usable fallback only)

- URL: https://finance.yahoo.com/quote/ZC%3DF/history/
- Content: continuous/front Corn future; Date, Open, High, Low, Close, Adjusted Close, Volume. No expiry identity and no official settlement field.
- History/access: broad daily history including 2017–2025. Automated downloads rely on Yahoo's undocumented chart/download endpoints and cookie/crumb behavior rather than a supported open data API.
- License: Yahoo terms do not provide a clear open-data/redistribution license; exchange attribution/third-party rights apply.
- Verdict: **Accept only as analytical fallback**, never as publication-quality contract-level evidence.

### 5. TurtleTrader free contract ZIP (free download, but obsolete and redistribution prohibited)

- Page: https://www.turtletrader.com/hpd/
- Direct Corn ZIP: https://www.turtletrader.com/cddata/c.zip
- Verified content: 219 contract text files; fields `Date, Open, High, Low, Close, Volume, OpenInt`; filenames encode contract year/month. HTTP Last-Modified was 2019-11-06, but inspection showed the newest Corn observation was **2002-10-01**.
- License: site footer says information may not be copied, reprinted, or redistributed without written permission. Provenance statement is generic and not an exchange-quality chain of custody.
- Verdict: **Fails requested period and license.**

### 6. Stooq free historical data (continuous/provider series; unclear license and current gating)

- URLs: https://stooq.com/db/h/ and query/download route https://stooq.com/q/d/l/
- Content: standard daily OHLCV for provider symbols; no verified immutable CME Corn expiry panel was found.
- Access: site labels the database “Free Historical Market Data,” but tested download routes returned a login page rather than CSV.
- License: no explicit dataset-level open license or redistribution grant found.
- Verdict: **Fails contract identity, anonymous stable access and clear license.**

### 7. Barchart / Investing.com (display-oriented; not legitimate free bulk sources)

- URLs:
  - https://www.barchart.com/futures/quotes/ZC*0/historical-prices
  - https://www.investing.com/commodities/us-corn-historical-data
- Content: displayed daily OHLC and related fields; generally continuous/current selected contract views.
- Access/license: Barchart search copy explicitly says expanded historical downloads are for Premier members. Investing.com exposes interactive display/download behavior but no supported anonymous bulk API or clear redistribution license.
- Verdict: **Do not scrape; fails stable legitimate automation, contract panel and publication license.**

## Government sources checked that do not solve price history

- CFTC Commitments of Traders: https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm — weekly position/open-interest breakdowns, not daily prices or settlements.
- USDA NASS Agricultural Prices: https://www.nass.usda.gov/Charts_and_Maps/Agricultural_Prices/pricecn.php — farm/cash price statistics, not futures contracts.
- USDA ERS feed grains data: https://www.ers.usda.gov/topics/crops/corn-and-other-feed-grains/ — cash/market outlook aggregates, not a daily expiry-level futures panel.

## Recommendation

1. Record **“no qualifying free publication-grade source found”** rather than silently treating website access as a data license.
2. Use Yahoo `ZC=F` only for a clearly labeled continuous fallback/exploratory chart.
3. Run an authenticated, bounded MyMarketNews completeness pilot before changing the target:
   identify the report slug, retrieve representative 2017/2020/2024/2025 dates, inspect the
   contract-table schema, then enumerate every 2017–2025 trading date and classify absent days.
   Build the new individual-contract panel only if this passes. Keep licensed CME as a later
   fallback, not the current requirement.

## 2026-07-26 authenticated MARS pilot result

The local personal key successfully authenticated with HTTP Basic authentication using the key
as the username and a blank password. `AMS_3463` (Indiana Grain Bids) was selected for the first
curve pilot because its detail rows referenced July, September, and December Corn futures on the
same 2024 sample date. The implemented adapter reconstructs the referenced futures settlement as
cash price minus signed basis and rejects inconsistent implied values.

The live 2024-06-25 smoke produced `ZCN24=4.255`, `ZCU24=4.3175`, and `ZCZ24=4.43`, supported by
37, 11, and 24 bid-side observations respectively. These are **derived USDA-report settlements**,
not a direct CME settlement field, so the metadata deliberately records
`official_settlement=false` and preserves the derivation policy.

The complete report-history audit failed the study's coverage gate:

- no `AMS_3463` report dates exist in MARS for 2017--2019;
- the earliest report is 2020-11-10;
- only 6 report dates exist in 2020, 52 in 2021, and 133 in 2022;
- 2023--2025 are much denser, but only 12, 46, and 62 dates respectively yielded three or more
  derived Corn contracts under strict consistency validation;
- many earlier rows produced conflicting implied settlements and were rejected rather than
  averaged into a false target.

The machine-readable audit is
`data/metadata/usda_mars_ams_3463_coverage_audit.json`. Consequently, `AMS_3463` alone cannot
replace Yahoo for the frozen 2017--2025 study, and the active target configuration was not
changed. Other MARS report slugs may supplement maturity/date coverage, but the MARS catalog
observed here does not itself establish pre-2020 history. A separate ESMIS/archived-PDF discovery
and rights audit is required before a complete free individual-contract panel can be claimed.
