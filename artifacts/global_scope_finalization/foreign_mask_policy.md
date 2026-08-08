# Foreign Maize-Mask and Feasibility Policy

## Frozen classification vocabulary

Exactly one classification is assigned before authoritative imagery processing:

- `ANNUAL_CORN_MASK`: contemporaneous, crop-specific map for each analyzed crop year with verified class semantics, publication timing, coverage, rights, and reproducibility.
- `PRESTUDY_STATIC_MAIZE_SUPPORT`: maize-specific support created before the study period; valid for sampling probabilities, exposure weights, and producing macrostrata, but not annual field identity.
- `GENERIC_CROPLAND_ONLY`: contemporaneous or static cropland support without maize specificity; insufficient for a clean corn-field claim.
- `UNUSABLE`: inadequate spatial, temporal, semantic, legal, or reproducibility support.

The frozen initial classifications are in `foreign_mask_gate.csv`. All named foreign macrostrata currently use `PRESTUDY_STATIC_MAIZE_SUPPORT` based on MapSPAM 2010 v2 pending exact checksum/overlap/license verification. The EU aggregate is `UNUSABLE` as a satellite geography.

## Required semantics

Where static support is used, the exact permitted interpretation is:

> satellite condition of historically maize-intensive producing landscapes

It must never be labeled “satellite condition of that year's observed corn fields.” MapSPAM 2010 may define spatial sampling probability, maize-density exposure, and macrostrata. It may not identify fields planted in 2017–2025. WorldCereal 2021 or any later crop map may not be used retrospectively to choose historical fields; this prohibits land-use look-ahead.

## Deterministic admission gate

A foreign macrostratum enters the high-priority secondary satellite extension only if all conditions pass before outcome inspection:

1. **Crop-map quality:** classification is `ANNUAL_CORN_MASK` or verified `PRESTUDY_STATIC_MAIZE_SUPPORT`; generic cropland and unusable support fail.
2. **Source identity:** source/version/checksum, class mapping, coordinate reference system, resolution, publication timing, and transformations are recorded.
3. **Spatial representation:** at least two prespecified producing macrostrata per economic geography are retained where defined; static-maize-support sampling covers all prespecified positive-density quartiles, with deterministic inclusion probabilities.
4. **Temporal coverage:** each 2017–2025 crop season has usable catalogue coverage over at least 80% of prespecified active-stage weeks; no more than four consecutive active-stage weeks are missing during vegetative/reproductive stages.
5. **Cloud/snow support:** at least 70% of frozen maize-support weight is represented in a retained regional composite, and each retained cell meets the protocol's minimum valid-pixel requirement. Failures remain missing rather than imputed from future observations.
6. **Reproducibility:** catalogue IDs, request geometry, temporal windows, masks, quality flags, inclusion probabilities, and code/version hashes can be replayed.
7. **Legal/access status:** public lawful access and rights for the intended derived analysis are documented; access that cannot be reproduced by reviewers fails.
8. **Compute feasibility:** a bounded metadata-only pilot demonstrates that the prespecified extraction fits storage/time budgets without outcome-dependent down-selection.

The metadata pilot is target blind and may inspect catalogue availability and quality metadata only. It may not calculate vegetation features, embeddings, returns, predictive scores, correlations, or significance. Thresholds cannot be relaxed because a region appears predictive.

## Gate outcomes

- `PASS`: admitted as prespecified high-priority secondary satellite geography with its frozen mask language.
- `FAIL`: excluded from satellite extension; economic information may remain in release-timed M2 controls.
- `PENDING_NOT_ADMITTED`: default before the metadata/source/legal/compute audits complete.

No partial or favorable-outcome override is allowed. Gate records and exclusions are sealed before predictive modeling.
