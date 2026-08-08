# Global Geography, Weighting, and Satellite Shortcut-Control Amendment v2

**Status: PROPOSED_UNAPPROVED**  
**Active: no**  
**User approval required: yes**  
**Supersedes v1 only if approved: yes**

## 1. Purpose and authority

This successor proposal finalizes the remaining pre-outcome geography, weighting, mask-semantics, and satellite shortcut-control rules. It preserves the original proposal as audit history and does not modify the frozen protocol. Until explicit user approval and controlled integration, `docs/frozen_research_protocol.md`, `configs/research_protocol.yaml`, and the approved Phase 1 settlement amendment remain authoritative.

This review did not begin Phase 3, process authoritative weather or imagery, extract Prithvi embeddings, train or score models, calculate predictive performance, or inspect target-return correlations.

## 2. Guaranteed confirmatory primary

The guaranteed primary satellite experiment is the pre-2017 USDA NASS top-10 state geography: Iowa, Illinois, Nebraska, Minnesota, Indiana, South Dakota, Kansas, Ohio, Wisconsin, and Missouri. It captures approximately 82.86% of pre-study U.S. production. Annual USDA CDL corn masks shall be used where available under the frozen annual-mask protocol.

The original Iowa/Illinois/Nebraska/Minnesota experiment remains a required prespecified robustness subset.

## 3. Required global M2 controls

The U.S.-focused primary does not imply that CBOT corn is a U.S.-only economic system. Subject to source and release-time verification, M2 shall add no more than 16 compact global variables covering the latest legally available pre-origin world corn balance sheet, major exporter production/export expectations, major importer demand expectations, world/competitor stocks or stocks-to-use, selected-region weather after its separate authoritative-data gate, and the latest pre-origin WASDE/PSD information.

Every value requires publication/release timestamp, vintage ID, as-of join, and missingness rule. Same-release, post-origin, and later-revised leakage are prohibited.

## 4. Frozen pre-study global economic union

The official USDA FAS December 2016 PSD grains archive, SHA-256 `df2d7f2629168fab415eed516defef402def560465b61cbaa69d13042a19bfaa`, freezes the selection. Three-year 2013/14–2015/16 means and at least two valid years were required. The smallest production prefix reaching 70% and TY-export prefix reaching 80% were unioned without outcomes.

The exact union is United States, China, Brazil, European Union, Argentina, and Ukraine. It covers 78.03987966835623% of world production and 85.55945778048374% of standardized TY exports in the archived release.

`GLOBAL_PRODUCTION_CONDITION` and `GLOBAL_EXPORTER_CONDITION` remain separate. Fixed weights in the sealed finalization packet are primary. Corn density governs spatial sampling/exposure, not CBOT economic importance.

Optional learned reweighting is exploratory only: `w_i = softmax(log(w_i^0) + delta_i)`, with fixed membership, training-fold-only estimation, strong shrinkage, and `|delta_i| <= log(1.5)`.

## 5. High-priority secondary global satellite extension

Foreign satellite geography is prespecified high-priority secondary, not confirmatory primary. No foreign macrostratum is admitted until every target-blind mask, catalogue, cloud/snow, spatial, temporal, reproducibility, legal/access, and bounded-compute gate passes. Failed regions may retain defensible release-timed M2 controls. No favorable return association may override failure.

The required comparisons are: original four-state U.S.; primary U.S. top-10; and the gate-passing selective-global extension. The EU economic aggregate is never treated as one satellite region; only frozen member-state producing strata may qualify.

## 6. Foreign mask semantics

Each region is classified before authoritative processing as `ANNUAL_CORN_MASK`, `PRESTUDY_STATIC_MAIZE_SUPPORT`, `GENERIC_CROPLAND_ONLY`, or `UNUSABLE`.

MapSPAM 2010 or equivalent verified pre-study static maize support may define spatial sampling probability, maize-density exposure, and producing macrostrata. It does not identify exact fields planted in 2017–2025. Such features must be described as “satellite condition of historically maize-intensive producing landscapes,” never as condition of that year's observed corn fields. Future crop maps shall not backfill historical field identity.

## 7. Deterministic foreign admission rule

Every admitted macrostratum must have reproducible crop-map identity and rights; prespecified spatial representation; usable catalogue coverage over at least 80% of active-stage weeks in every analyzed season; no more than four consecutive missing vegetative/reproductive weeks; retained composites representing at least 70% of frozen static-maize-support weight; documented quality flags and request manifests; lawful reproducible access; and a target-blind metadata compute pilot within budget. Missing data remain missing and are not repaired from future observations.

The pilot may inspect only catalogue and quality metadata. It may not calculate vegetation features, embeddings, returns, predictive scores, correlations, or significance.

## 8. Absolute, expected, and anomalous condition

Later satellite work shall preserve `ABSOLUTE_CONDITION`, `EXPECTED_CONDITION`, and `CONDITION_ANOMALY`. For scalar features, anomaly is observed current condition minus the region x crop-season x crop-stage expectation. Absolute current condition remains available.

For each outer fold, expectations use outer-training crop years only. Training rows use leave-one-crop-year-out expectations; held-out rows use all eligible outer-training years. At least three training years are required. A full-sample 2017–2025 climatology is prohibited. Optional crop-stage smoothing uses fixed, target-blind penalized cubic splines fitted only within the training fold. If history is insufficient, anomaly is missing and absolute condition remains.

## 9. M2 context and incremental-value interpretation

M2 may know deterministic week/season, crop stage, crop-season identity, country/region identity where structurally appropriate, market information, gated weather, and release-timed global public agricultural information, subject to dimensionality limits.

`M3 = M2 + interpretable current satellite information`  
`M4 = M2 + frozen learned satellite representations`

The research question remains whether legally available current imagery adds information beyond what is available without imagery, not whether imagery can recognize place or season.

## 10. Frozen shortcut/placebo tests

Later execution must include:

1. expected-condition-only imagery replacement;
2. same-region/same-stage wrong-year replacement from eligible training years;
3. deterministic within-region/stage crop-year shuffle using seed 1729.

These preserve geography/stage while destroying current-year condition. Real imagery must be interpreted against these matched placebos. The tests are not executed here.

## 11. Prithvi shortcut control

Primary M4 uses frozen Prithvi representations; end-to-end fine-tuning is prohibited. Naive elementwise subtraction is not required. A prespecified option estimates a training-fold region x crop-season x crop-stage embedding expectation, applies leave-one-training-year-out centering to training rows and fixed training expectation to held-out rows, then performs any PCA/pooling/reduction within the training fold only. Absolute pooled representations remain available.

## 12. Dimensions and calendars

Limits remain: global M2 additions <=16; M3 satellite increment <=32; M4 reduced embeddings <=24; and no more than 48 new non-market variables in a confirmatory fit. Country x band x stage x week explosions are prohibited.

Crop stage is distinct from calendar week. Brazil first crop and safrinha, Argentina early/late cohorts, China regional systems, Ukraine, EU producing strata, and cross-calendar-year seasons retain separate identities.

## 13. Design status if approved

- **Guaranteed primary:** expanded U.S. top-10 satellite experiment with annual CDL masks and global non-satellite M2 controls.
- **Required robustness:** original IA/IL/NE/MN experiment.
- **High-priority secondary:** only gate-passing selective-global satellite strata.
- **Exploratory:** constrained learned economic-weight adjustment.

No global satellite analysis based only on static maize support may be called a clean annual corn-field analysis.

## 14. Approval gate

This document remains `PROPOSED_UNAPPROVED`. Approval must be explicit. Approval would authorize controlled protocol integration and subsequent phase planning, not retroactively authorize any processing or analysis performed before approval.
