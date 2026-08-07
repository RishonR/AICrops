# Market relevance framework

## Decision status

**Methodological recommendation, not a research result.** No futures returns, predictive scores, correlations, or significance tests were used. Quantitative values in `global_corn_market_inventory.csv` are current/revised USDA FAS PSD historical estimates used for feasibility; they are not timing-safe historical weights.

## Distinct channels

| Measure | Exact definition | Potential CBOT channel | Non-equivalence |
|---|---|---|---|
| `production_share` | country local-marketing-year production / sum of PSD country production | Changes expected world availability and residual U.S. export demand. | Large domestic producers need not export. |
| `export_share` | country standardized October–September TY exports / sum of TY exports | Measures direct competition with U.S. exports and concentration of tradable supply. | Export share can be high for a producer with modest domestic use. |
| `import_share` | country standardized TY imports / sum of TY imports | Measures demand concentration and exposure to import-policy/feed-demand changes. | Import relevance is generally a control/demand channel, not evidence that local crop imagery is useful. |
| `domestic_use_share` | country domestic consumption / sum of domestic consumption | Captures feed, food, seed, and industrial absorption. | High use can insulate local production from trade or amplify import demand. |
| `ending_stocks_share` | country ending stocks / sum of ending stocks | Indicates buffer capacity and balance-sheet tightness. | Stocks are reported estimates and can be revised; they are not a satellite-sampling weight. |

`Production` and local-MY supply/use fields retain country-specific marketing years. Cross-country export/import shares use `TY Exports` and `TY Imports`, whose PSD corn trade year is October–September. Local-MY trade and synchronized TY trade must not be mixed.

## Required summaries

For country condition `C(i,t)` and fixed, timing-safe priors:

`GLOBAL_PRODUCTION_CONDITION(t) = sum_i w_production(i) * C(i,t)`

`GLOBAL_EXPORTER_CONDITION(t) = sum_i w_export(i) * C(i,t)`

The two summaries remain separate. No production/export/import composite score is authorized. Import and domestic-use relevance enter M2 controls and descriptive coverage, not satellite spatial weights.

## Feasibility evidence

The current revised PSD 2013–2015 check identifies the union of the countries required to reach 70% production and 80% exports as the United States, China, Brazil, European Union, Argentina, and Ukraine. In that revised check, the union covers 78.14% of production, 85.23% of standardized exports, and 14.64% of imports. These values establish feasibility only; the confirmatory list must be rerun from and frozen against the December 2016 PSD archive before approval becomes operational.

## Provenance classifications

- **Verified historical fact:** NASS 2015 state production and PSD field definitions/units are preserved in the CSV artifacts.
- **Current source state:** the local PSD ZIP is a current/revised all-data snapshot and is revision-unsafe for as-of selection.
- **Methodological recommendation:** keep production, export, import, and domestic-use channels separate.
- **Assumption:** a crop-condition shock in a major exporter may affect CBOT through residual export demand.
- **Unresolved:** exact December 2016 vintage membership and shares must be frozen before execution.

## Sources

1. USDA FAS PSD Online: https://apps.fas.usda.gov/psdonline/
2. PSD downloads: https://apps.fas.usda.gov/psdonline/app/index.html#/app/downloads
3. USDA WASDE: https://www.usda.gov/oce/commodity/wasde/
