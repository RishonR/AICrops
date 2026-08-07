# Global historical maize-mask feasibility

## Gate decision

**CONDITIONAL, not fully annual.** The United States is the only reviewed candidate with a verified national crop-specific annual sequence for every 2017–2025 study year. A selective global design is feasible only if its confirmatory foreign sampling support is explicitly static and pre-study, with annual national products used as sensitivity analyses after license/schema checks. A generic cropland mask must never be labeled a maize mask.

## Dataset assessment

| Dataset/category | Coverage and year | Resolution | Maize-specific? | Revision/timing | License/access | Permitted role |
|---|---|---:|---|---|---|---|
| USDA NASS CDL | United States, annual 2017–2025 | 30 m through 2023; 10 m from 2024 with consistency options | Yes, Corn class | Annual final/revised product; primary policy must use prior-year map | Official public download | U.S. annual primary; same-year final retrospective only |
| IFPRI MapSPAM 2010 v2 | Global, modeled around 2010 | 5 arc-minute | Crop-specific allocated maize area, but not observed field boundaries | Static and pre-study; no annual revisions | CC BY 4.0, Dataverse DOI | Foreign static density/sampling support only |
| ESA WorldCereal | Global 2021 product collection | 10 m | Seasonal maize main/second maps | 2021 is post-origin for 2017–2020 | Downloadable product; terms must be recorded | Retrospective mask sensitivity; never primary for earlier origins |
| France RPG | France, official annual parcel declarations | Parcel | Yes after grain/silage code mapping | Exact 2017–2025 inventory, release dates, and code changes unresolved | Open official geodata; annual license audit needed | Candidate annual sensitivity/replication after audit |
| Northeast China research series | Northeast China 2017–2019 | 10 m | Crop type including maize | Bounded region/years | Research dataset; license/access audit | Bounded sensitivity only |
| CONAB maps | Brazil, maize-related mapping documented through 2021 | Field to 250 m depending product | Potentially season-specific maize | 2022–2025 unresolved | Portal and rights audit required | Bounded sensitivity only |
| GeoINTA crop map | Argentina 2018/19 campaign | 30 m | Maize/soy map | Single campaign | Redistribution terms unresolved | Static sensitivity only |
| EUCROPMAP | EU 2018 | 10 m | Includes maize | Single year | Research product | Static sensitivity only |

## Primary rule

1. U.S.: use prior-year CDL for each observation year.
2. Foreign regions: use only a frozen pre-study static maize-density surface, with MapSPAM 2010 as the currently reproducible candidate.
3. Treat MapSPAM as a sampling/aggregation support, not ground-truth field classification. Preserve density uncertainty and test thresholds.
4. Use annual or post-study products only in labeled sensitivity analyses; never backfill them as if known earlier.
5. If a selected region has neither a pre-study static maize distribution nor a crop-specific annual sequence, it fails the primary mask gate.

## Key limitations

MapSPAM allocates administrative crop statistics to grid cells and may mislocate fields. Static support cannot capture rotation, expansion, abandonment, or wartime land-use changes. Heterogeneous U.S./foreign mask quality can induce differential measurement error. Those limitations require coverage diagnostics and a static-mask-only interpretation.

## Sources

- USDA CDL: https://www.nass.usda.gov/Research_and_Science/Cropland/SARS1a.php
- MapSPAM 2010 v2: https://doi.org/10.7910/DVN/PRFF8V
- WorldCereal maps: https://esa-worldcereal.org/en/products/global-maps
- France RPG: https://www.data.gouv.fr/en/datasets/registre-parcellaire-graphique-rpg-contours-des-parcelles-et-ilots-culturaux-et-leur-groupe-de-cultures-majoritaire
- China 2017–2019 data: https://doi.org/10.1038/s41597-021-00827-9
- GEOGLAM BACS assessment: https://www.nature.com/articles/s41597-023-02047-9
- EuroCrops: https://www.nature.com/articles/s41597-023-02517-0
