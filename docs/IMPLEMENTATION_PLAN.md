# Ordered Implementation Plan

All phases preserve user changes, update `CURRENT_STATE.md`, and require verified acceptance criteria before dependent scale-up. Rollback means restoring only phase-owned files from the preceding Git/checkpoint manifest—never resetting the whole dirty tree.

## 0. Recovery and audit
- **Objective/prerequisites:** establish truth with repository/shell read access.
- **Files/tasks:** docs only; inventory files/Git/environment, inspect all text source, detect secrets/large artifacts, compile/import/test safely, record contradictions.
- **Outputs/acceptance/tests:** control docs and exact audit; all major areas inventoried; compile/import/test results recorded.
- **Risks/recovery/docs:** avoid credentials, generated data, expensive calls; recover tracked baseline from `c7ab817` file-by-file; all control docs updated.

## 1. Requirements reconciliation
- **Objective/prerequisites:** one consistent scientific specification after Phase 0.
- **Files/tasks:** `PROJECT_SPEC`, `DECISIONS`, README later; classify confirmed/proposed/abandoned/unresolved ideas; define four-state MVP/full matrix, targets/horizons, availability and CDL policies.
- **Outputs/acceptance/tests:** internally consistent spec, no silent Illinois-era final assumptions; documentation review/search.
- **Risks/recovery/docs:** over-resolving unavailable-provider choices; mark unresolved and retain evidence.

## 2. Architecture and phase design
- **Objective/prerequisites:** stable boundaries before migration.
- **Files/tasks:** `ARCHITECTURE`, this plan; define package/adapters/contracts/encoder/runner/artifacts.
- **Outputs/acceptance/tests:** interfaces and data flow map to intended code; architecture lint/link review.
- **Risks/recovery/docs:** premature rewrite; implement compatibility adapters incrementally.

## 3. Environment and configuration
- **Objective/prerequisites:** reproducible Windows-compatible core environment.
- **Files/tasks:** `pyproject.toml`, lock, config YAML, typed config, `.env.example`, `.gitignore`; separate optional groups, diagnose Torch/Transformers, remove import-time side effects/eager optional imports.
- **Outputs/acceptance/tests:** `uv` core sync, validated sample/default config, secret/artifact exclusions; config/unit/import tests, lint/type checks.
- **Risks/recovery/docs:** binary dependency conflicts; keep core minimal and revert group pins independently; update environment/reproducibility docs.

## 4. Data-source interfaces
- **Objective/prerequisites:** testable source boundaries and metadata before downloads.
- **Files/tasks:** source protocols, requests/artifacts, retries/cache/manifests; boundary, CDL, Sentinel, one weather, finance, Crop Progress/release-calendar adapters.
- **Outputs/acceptance/tests:** fixture parsing and bounded sample/dry-run; explicit errors and deterministic names; unit/contract/mocked integration tests.
- **Risks/recovery/docs:** API/license uncertainty; swap adapter behind protocol; update data sources/decisions.

## 5. Small end-to-end sample
- **Objective/prerequisites:** Phases 3–4 pass; credentials only for optional network path.
- **Files/tasks:** sample CLI/config/fixtures; region→mask→imagery/indices→controls→availability→target→fold→baseline→artifacts.
- **Outputs/acceptance/tests:** one verified command, manifest, validation, model metrics labeled smoke; offline and optional network smoke tests.
- **Risks/recovery/docs:** mocks mistaken for research; hard labels/source types and delete only run directory on rollback.

## 6. Validation and provenance
- **Objective/prerequisites:** sample artifacts expose contracts.
- **Files/tasks:** schemas, checksums, row-change/missingness logs, source-to-row lineage and domain exceptions.
- **Outputs/acceptance/tests:** invalid artifacts stop pipeline; row trace reaches source IDs; intentional corruption tests.
- **Risks/recovery/docs:** overstrict evolving schema; version contracts; document migrations.

## 7. Four-state geography and masks
- **Objective/prerequisites:** source/provenance framework.
- **Files/tasks:** boundaries, stable FIPS, configurable 20/25 km candidate grids, corn intersection/coverage, state/four-state aggregation and non-hindsight weights/mask policies.
- **Outputs/acceptance/tests:** reproducible coverage/maps for four states; geometry/CRS/weight/leakage tests.
- **Risks/recovery/docs:** CDL hindsight and boundary artifacts; preserve alternative policy configs and record decision.

## 8. Satellite indices
- **Objective/prerequisites:** bounded EE sample and masks.
- **Files/tasks:** verified SR/cloud joins, shadows/snow, weekly composites, coverage, NDVI/EVI/NDWI/red-edge/stress statistics, fold-safe anomalies.
- **Outputs/acceptance/tests:** grid/state/aggregate weekly features plus scene provenance and diagnostics; formula, missingness, duplicate-scene and future-normal tests.
- **Risks/recovery/docs:** quota/cloud gaps; dry-run/bounded exports and versioned preprocessing.

## 9. Multimodal availability alignment
- **Objective/prerequisites:** validated weather/finance/agriculture adapters.
- **Files/tasks:** selected weather controls, Crop Progress/stages/releases, justified finance lags, observation/publication/availability/cutoff/target ledger.
- **Outputs/acceptance/tests:** aligned multimodal table with strict post-cutoff targets; timestamp/revision/contract tests.
- **Risks/recovery/docs:** revised-only histories/licensing; label limitations and retain adapter substitution.

## 10. Executable leakage framework
- **Objective/prerequisites:** alignment and fold contracts.
- **Files/tasks:** guards for future availability, release timing, target overlap, temporal split, fold-fitted transforms/normals/weights/masks, final-test isolation.
- **Outputs/acceptance/tests:** every injected leakage case fails loudly.
- **Risks/recovery/docs:** false positives at market cutoffs; policy fixtures and decision log.

## 11–13. Baselines, temporal evaluation, satellite incremental models
- **Objective/prerequisites:** leakage suite passes.
- **Files/tasks:** naive/ridge/lasso/tree baselines; expanding folds; MAE/RMSE/OOS-R2/correlation/direction metrics; bootstrap/DM-aware comparisons; indices-only and conventional+indices.
- **Outputs/acceptance/tests:** identical rows/folds/tuning across comparisons, predictions and uncertainty saved; deterministic fold/model/metric tests.
- **Risks/recovery/docs:** small samples, overlapping horizons, tuning leakage; simpler models and block-aware inference; experiment docs.

## 14. Frozen encoder
- **Objective/prerequisites:** complete index baseline and separately validated optional environment.
- **Files/tasks:** generic encoder, one licensed implementation, exact preprocessing, batching/CPU fallback/cache/provenance/PCA within folds.
- **Outputs/acceptance/tests:** bounded sample embeddings or precise blocker without breaking core; shape/cache/backend tests.
- **Risks/recovery/docs:** Windows/AMD and model incompatibility; disable adapter, retain interface, document implications.

## 15–16. Growth-stage interactions and lead–lag
- **Objective/prerequisites:** aligned stage data and stable models.
- **Files/tasks:** contemporaneous stage/GDD interactions; all horizons; distributed lags; USDA report-window exclusions/interactions.
- **Outputs/acceptance/tests:** uncertainty-aware horizon curves and conditional wording; timing/design-matrix tests.
- **Risks/recovery/docs:** multiple testing/causal overclaim; preregister comparisons and label exploratory analyses.

## 17–19. Explainability, ablations, robustness
- **Objective/prerequisites:** frozen main experiment design.
- **Files/tasks:** permutation/SHAP stability, spatial/temporal maps, embedding probes; component/state/window/grid/mask/weight/contract/model ablations and robustness configs.
- **Outputs/acceptance/tests:** traceable explanations and identical-fold comparisons; artifact lineage and one-factor-change tests.
- **Risks/recovery/docs:** selective reporting/unstable SHAP; save all configured runs and limitations.

## 20–21. Full automation and experiment tracking
- **Objective/prerequisites:** all core paths implemented.
- **Files/tasks:** complete unit/integration/contract/leakage/smoke/static suite; unique runner directories with config/environment/manifests/folds/predictions/metrics/logs.
- **Outputs/acceptance/tests:** documented core suite passes, optional tests skip explicitly, rerun from saved config, no overwrite.
- **Risks/recovery/docs:** flaky networks and artifact drift; offline fixtures/checksums/versioning.

## 22. Paper outputs
- **Objective/prerequisites:** validated experiments only.
- **Files/tasks:** scripts for required 12 figures/12 tables and paper skeleton; map every claim to run IDs.
- **Outputs/acceptance/tests:** publication-ready generated artifacts and consistent captions; clean regeneration and provenance checks.
- **Risks/recovery/docs:** unsupported claims/manual edits; fail generation on missing artifacts.

## 23. Final audit
- **Objective/prerequisites:** applicable prior phases accepted.
- **Files/tasks:** run documented sample/core workflow, verify docs/paths/secrets/ignores/stale assumptions/logging/errors/reproducibility and claims.
- **Outputs/acceptance/tests:** final report and honest definition-of-done checklist; exact command outcomes.
- **Risks/recovery/docs:** hiding blockers; unresolved items remain explicit and recover from last accepted run/checkpoint.
