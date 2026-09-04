# AICrops Authoritative Pre-Analysis Protocol Freeze v2.0.0

**Status:** FROZEN — confirmatory scientific design, before final predictive results.

- Freeze timestamp: 2026-09-04T02:36:00Z
- Protocol worktree branch: `protocol-freeze`
- Source HEAD: `47ab8fbd143b983af8defe305fb103b3e30752f7`
- Top-level bundle SHA-256: recorded in `artifacts/protocol_freeze/protocol.sha256`
- Canonical machine-readable authority: `artifacts/protocol_freeze/protocol.json`

## Purpose and scope

This is the authoritative preregistration-style design for the AICrops question: whether satellite-derived crop signals add out-of-sample forecasting information for CBOT Corn beyond point-in-time market and USDA/control information. It covers 2017–2025 crop years; no unavailable observation is fabricated. 2025 is the terminal final holdout. Final predictive outcomes were not consulted to choose this freeze.

### Legacy-exposure limitation

The predecessor protocol records that superseded Yahoo-proxy/post-hoc work opened 2024–2025 outcomes. This freeze did not read or use those proxy results, and the individual-contract confirmatory panel remains computationally sealed; however, the project must not claim investigators are naïve to all legacy information from those calendar years. Any final paper must disclose this limitation and reserve an untouched future season for independent confirmation when feasible.

## Target, information timing, and rows

The confirmatory target is the existing validated Phase 2 individual December CBOT Corn settlement construction (`ZCZ17`–`ZCZ25`), with next-week return/change primary and 2-/4-week targets secondary. A row identifies forecast origin, information cutoff, contract identity, target start/end, and evaluation partition. Continuous, merged, or hindsight-rolled contracts are prohibited. An unvalidated nearby panel is kept separate and cannot be replaced by a continuous proxy.

All market/control/satellite values must have a documented availability timestamp no later than the cutoff. Satellite observations are complete-week causal observations, never future composites. Same-year retrospective CDL cannot become a predictor; U.S. support follows the validated prior-year CDL policy. Foreign maps are fail-closed until the frozen availability ledger supplies product, authority, semantics, release-time, geography, and checksum evidence.

## Global country universe

The target-blind theoretical global universe uses the five-year 2012–2016 FAOSTAT QCL Maize (corn) production average. Countries are ranked by production share divided by a harvested-maize-area HLS-burden proxy (with a transparent 1 Mha equivalent setup floor), not national land area. Countries through the first crossing of 90% are included.

**Frozen selected country count:** 28  
**Cumulative production coverage:** 91.1145%  
**Countries:** United States of America, Canada, France, Italy, Egypt, Argentina, Hungary, Serbia, Ukraine, China, mainland, Türkiye, Brazil, Indonesia, Russian Federation, Germany, Spain, Viet Nam, Pakistan, Thailand, South Africa, Paraguay, Poland, Romania, Mexico, Philippines, Ethiopia, Zambia, India

Within a selected country, future execution must use authoritative subnational production/crop-support units, ranked target-blind through 90% of country production; a country-wide fallback is not silently allowed. The full coverage-cost curve and the machine-readable global crop-mask ledger are in the package. On 2026-09-13, only engineering/data eligibility can narrow the achieved claim; theoretical membership cannot be changed from predictive outcomes.

## Feature and model hierarchy

M0 is naive; M1 is market-only; M2 is market plus the frozen Phase 3B USDA/control contract; M3 is M2 plus exactly NDVI, EVI, NDMI, and NBR2 weekly features and causal lags 0/1/2/4; M4 is M2 plus Prithvi; and M5 is M3 plus Prithvi. The primary estimand is matched M2 versus M3. Prithvi is secondary and cannot block the core handcrafted analysis. Raw conditions and fold-safe anomalies are permitted; no full-sample climatology, future imagery, or outcome-informed imputation is permitted.

M0/M1/M2 reject satellite variables. M3 includes the complete matched M2 controls. All preprocessing, imputation, anomaly reference fitting, selection, and tuning is training-fold only. Elastic Net/regularized linear is the primary learner and one approved nonlinear learner is robustness; no final-holdout model tournament is allowed.

## OOS, inference, and reporting

The OOS design is strict expanding-window: train 2017–2020 then test 2021, expand through development 2024, and reserve 2025 as final. Target-overlap purge is mandatory. Primary loss is MAE; RMSE, M2-relative OOS R², and directional accuracy are secondary. The primary paired test is absolute-loss Diebold–Mariano with HAC/appropriate small-sample correction. A paired non-circular within-season moving-block 95% interval is required. Holm correction applies to the four pre-specified lags 0/1/2/4. Alpha is 0.05; 0.05–0.10 is only suggestive/marginal/weak evidence.

All primary comparisons and every lag are reported regardless of sign or significance. Permutation importance is descriptive OOS/fold-level; SHAP is only technically appropriate support and never causal. New analyses after this freeze are exploratory unless a documented, append-only protocol amendment declares why it was made and whether affected final results were consulted.

## Final-holdout governance and artifacts

Before unsealing 2025, protocol, feature/model/lag/statistical specifications, and development review must be closed. A final rerun is only for a documented correctness defect and requires affected-comparison rerun. Each final experiment records Git identity, dirty status, protocol/config/input hashes, environment, panel, predictions, metrics, DM/interval/lag/robustness/interpretation outputs, timestamps, and explicit status. No completed run is mutated in place.

## Schedule reality

The hard submission deadline is 2026-09-30; the internal release candidate is 2026-09-25. Current Phase 4B telemetry projected a 2026-12-27 completion at the then-observed rate, so the schedule is **BEHIND**. The protocol requires optional scope to be cut before any scientific validity safeguard. See `docs/PROJECT_TIMELINE.md`.

## Authority reconciliation

The package records every relevant existing authority as MATCHES, SUPERSEDED, CONFLICT, or ABSENT in `reconciliation.json`. Superseded rules are explicitly recorded: prior conditional six-economy global scope; primary horizon framing; RMSE/Clark–West/horizon-Holm inference; and less strict existing site-stability thresholds. No unresolved conflict requiring a human decision was found.

## Append-only amendment v2.1.0-amendment-1

The original v2.0.0 candidate remains immutable audit history.  Before confirmatory
outcomes were consulted, `protocol_amendment_v2.1.0.json` closed an independent
review's executable-conformance findings.  It binds the authoritative
`global_aggregation_contract.json`, confirmatory target/configuration/runner, and
fail-closed validation suite.  The amendment makes **M3-GLOBAL = M2 + GLOBAL
handcrafted representation** the primary geographic realization.  M3-US,
M3-FOREIGN, and M3-US+FOREIGN are secondary geographic ablations; a M3-US versus
M3-US+FOREIGN comparison is secondary and cannot change the primary conclusion.

For every origin, fixed 2012–2016 production weights are applied independently to
each approved handcrafted feature and element-wise to all 192 Prithvi dimensions.
US uses its authorized subnational representation; FOREIGN excludes the US;
GLOBAL includes the selected countries.  Eligible-country renormalization is
allowed only at or above the frozen 90% selected-universe coverage gate.  Persisted
coverage fields include expected and eligible weight, selected/global coverage,
excluded IDs, and reasons.  Below the gate an aggregate is INELIGIBLE—not global.

The only confirmatory entry point is `scripts/run_confirmatory_research.py` with
`config/confirmatory_research.yaml`.  It requires the Phase 2 individual December
contract authority (`ZCZ17`–`ZCZ25`) and fails closed rather than substituting
Yahoo `ZC=F`, continuous, merged, back-adjusted, or missing-identity targets.
Legacy Yahoo paths remain historical exploratory code and are no longer a default
publication/final execution route.  Final predictive results were not used to
choose or repair the frozen scientific protocol.
