# Global Geography and Weighting Amendment v3 — PROPOSED

- **Protocol version:** `1.0.2-global-scope-v3`
- **Status:** `PROPOSED`
- **Proposal date:** 2026-08-07
- **Base protocol:** `docs/frozen_research_protocol.md` and `configs/research_protocol.yaml`
- **Immediate predecessor:** `global_geography_and_weighting_amendment_v2_PROPOSED.md`
- **Amendment class:** methodological classification
- **Phase 3 authorization:** none

## Audit-trail purpose

This append-only proposal preserves v1 and v2. It changes one classification from v2: the selective-global satellite experiment is no longer necessarily a high-priority secondary analysis. It is a **conditional co-primary global satellite specification** when, and only when, the frozen foreign feasibility gate passes before any M3/M4 outcome modeling. All other finalized v2 decisions remain in force through the approved successor if adopted.

## Timing and outcome-blind status

This proposal was made:

- after Phase 2 financial target construction;
- after target-blind global-scope feasibility research;
- before authoritative weather processing;
- before authoritative satellite processing;
- before foreign feasibility-gate execution;
- before M0/M1/M2/M3/M4 training;
- before predictive results; and
- before significance testing.

No futures return, target correlation, RMSE, significance result, directional accuracy, or other predictive result informed the classification.

## Preserved financial target and economic universe

The target remains each crop year's individual December CBOT Corn futures contract supplied historically through Kinetick/NinjaTrader. Continuous, merged, rolled, or back-adjusted substitution remains prohibited.

The checksum-frozen December 2016 USDA FAS PSD universe remains United States, China, Brazil, European Union, Argentina, and Ukraine. Production coverage remains `78.03987966835623%`; standardized TY-export coverage remains `85.55945778048374%`. The fixed production/export tables and archive SHA-256 `df2d7f2629168fab415eed516defef402def560465b61cbaa69d13042a19bfaa` remain unchanged. Production and export weights remain separate; current/revised PSD recomputation is prohibited.

## Two potentially primary satellite experiments

### Primary Test A — expanded United States

`U.S. top-10 satellite condition → December Corn futures`

Test A is unconditionally primary confirmatory. Its geography remains Iowa, Illinois, Nebraska, Minnesota, Indiana, South Dakota, Kansas, Ohio, Wisconsin, and Missouri. This captures approximately 82.86% of pre-study U.S. corn production. Annual USDA CDL Corn is the preferred annual field-identification authority where the governing timing protocol permits it.

### Primary Test B — selective global

`U.S. + China + Brazil + Argentina + Ukraine + approved EU producing strata → December Corn futures`

Test B is a **conditional co-primary confirmatory** specification. It activates only if the prespecified foreign satellite feasibility gate passes and the activation record is sealed before any M3/M4 outcome modeling. The EU remains an economic aggregate; it is never one homogeneous satellite image region.

## Conditional activation rule

```text
IF the prespecified foreign satellite feasibility gate passes
BEFORE any M3/M4 outcome modeling:

    Primary Test A = U.S. top-10
    Primary Test B = selective-global

ELSE:

    Primary Test A = U.S. top-10
    selective-global analysis = secondary/exploratory only
```

The gate decision may use only data-quality, legal-access, reproducibility, coverage, and compute feasibility. It may not use futures returns, correlations, RMSE, significance, directional accuracy, or any predictive result. Failure automatically downgrades Test B and cannot be overridden by a favorable outcome.

## Foreign feasibility gate

Every admitted macrostratum must pass crop-map quality; exact map identity/checksum; reproducibility; satellite catalogue availability; 2017–2025 temporal coverage; active-stage usable-observation coverage; cloud and snow coverage; spatial representation; legal/access status; and bounded compute feasibility.

The frozen quantitative thresholds remain:

- at least 80% active-stage-week coverage;
- no more than four consecutive missing vegetative/reproductive weeks; and
- at least 70% representation of frozen static-maize-support weight in retained composites.

Every admitted macrostratum must pass every criterion. Every selected foreign economic geography must have prespecified qualifying representation, including at least two approved producing macrostrata where defined. The exact admitted set and exclusions must be sealed before outcome modeling. No outcome can relax a threshold.

## Foreign mask semantics

The classes remain `ANNUAL_CORN_MASK`, `PRESTUDY_STATIC_MAIZE_SUPPORT`, `GENERIC_CROPLAND_ONLY`, and `UNUSABLE`. MapSPAM-style static support permits only:

> satellite condition of historically maize-intensive producing landscapes

It does not support a claim about that year's observed corn fields. Future crop maps cannot backfill historical field identity. Approved EU member-state producing strata must be represented separately.

## Economic rationale for conditional co-primary status

CBOT Corn is U.S.-based but operates within a global corn market. Foreign production and exporter shocks may affect world supply, export competition, import demand, expected ending stocks, global balance sheets, U.S. export demand, and CBOT price expectations. Foreign satellite information is therefore economically material enough for co-primary testing when its measurement quality is sufficient. This status follows prespecified economic scope and data quality, not observed predictive performance.

## Conditional multiplicity plan

M3-versus-M2 remains the primary satellite-value comparison at horizons 1, 2, and 4 weeks. If Test B activates, the primary geography family contains six comparisons:

- U.S. top-10 M3 vs M2 at 1, 2, and 4 weeks; and
- selective-global M3 vs M2 at 1, 2, and 4 weeks.

Holm family-wise correction applies across the six-comparison family. Testing both geographies and reporting the more favorable one without adjustment is prohibited. If the gate fails, only the three U.S. top-10 horizon comparisons remain primary and Holm correction applies to that family. No p-value is calculated by this amendment.

## Preserved model and information hierarchy

`M0` is naïve; `M1` is market-only; `M2` contains market, weather, seasonality, crop stage, and historically available global public agricultural information; `M3` adds interpretable satellite information; `M4` adds frozen Prithvi representations. M3 versus M2 remains primary. M4 versus M2 remains secondary unless separately authorized.

Even Test A requires the compact, release-timed global M2 block: world production expectations, ending stocks, stocks-to-use, exporter production/export expectations, importer demand, gated selected-region weather, and latest pre-origin WASDE/PSD. Revised hindsight values remain prohibited.

## Preserved condition, normal, and placebo rules

`ABSOLUTE_CONDITION`, `EXPECTED_CONDITION`, and `CONDITION_ANOMALY` remain separate. Absolute current imagery remains available. Expected condition is region × crop-season × crop-stage and outer-training-only. Training rows use leave-one-crop-year-out expectations; held-out rows use eligible training years; at least three training years are required; full-sample 2017–2025 climatologies are prohibited. Any smoothing is target-blind and fold-only.

Mandatory later placebos remain expected-condition-only, same-region/same-stage wrong-year, and within-region/stage crop-year shuffle with seed `1729`. They are not executed now.

## Preserved Prithvi and calendar rules

Prithvi remains frozen with no end-to-end fine-tuning. Optional embedding centering and dimensionality reduction are training-fold-only; training expectations are leave-one-training-year-out. No embeddings are extracted now.

The design retains the U.S. crop season, Chinese regional systems, Brazil first crop and safrinha, Argentina early and late crop, Ukraine, EU producing strata, and cross-calendar-year identities. U.S. May–October timing cannot be imposed globally.

## Preserved weights and dimensionality

Fixed production/export weights are confirmatory primary. Learned `softmax(log(w_i^0)+delta_i)` adjustments remain exploratory, fold-only, strongly regularized, fixed-membership, and bounded by `|delta_i| <= log(1.5)`.

Limits remain: global M2 additions `<=16`; M3 satellite increment `<=32`; M4 reduced embedding block `<=24`; maximum new non-market variables in a confirmatory fit `<=48`.

## Required robustness

The original Iowa, Illinois, Nebraska, and Minnesota system remains a required prespecified robustness analysis.

## Approval consequence

Approval activates this methodological authority but does not itself start or authorize Phase 3, waive authoritative-data gates, execute the foreign feasibility gate, process weather or imagery, extract embeddings, train models, inspect target correlations, or calculate performance or significance.
