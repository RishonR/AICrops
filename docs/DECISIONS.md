# Decision Log

## 2026-07-16 — Repository location
- **Status:** Accepted
- **Decision:** Use `C:\Users\Agents\AICrops`, the Git root reported by the live environment.
- **Context:** Handoff stated `C:\Users\risho\AICrops`; current working tree and Git root are under `Agents`.
- **Alternatives:** Move or copy to the previously stated path.
- **Rationale:** The actual repository is authoritative; moving risks divergence.
- **Consequences:** Commands and documentation use the actual root.
- **Supersedes:** Previously stated local path for this execution environment.

## 2026-07-16 — Scientific scope
- **Status:** Accepted
- **Decision:** Four-state scope (Iowa, Illinois, Nebraska, Minnesota), candidate 2017–2025 seasons, weekly observations, and forward log returns at 1/3/5/10/20 trading-day horizons.
- **Context:** Repository is Illinois-only, 2019–2021, with a 30-day simple return.
- **Alternatives:** Preserve prototype scope as final scope.
- **Rationale:** The handoff is authoritative for newest scientific intent.
- **Consequences:** Illinois-only behavior is obsolete but may be generalized rather than deleted.
- **Supersedes:** Illinois-only final scope and sole 30-day target.

## 2026-07-16 — Validation before scale
- **Status:** Accepted
- **Decision:** Require a bounded sample pipeline before multi-state/multi-year acquisition.
- **Context:** Current satellite/weather code is mock-only and disk has 135 GiB free at 93% utilization.
- **Alternatives:** Begin bulk export immediately.
- **Rationale:** Controls cost, storage, rate limits, and scientific validity.
- **Consequences:** Full acquisition remains blocked until estimates and acceptance tests pass.

## 2026-07-16 — CDL hindsight policy
- **Status:** Proposed; unresolved until source/experiment implementation
- **Decision:** Do not use same-year final CDL in the primary real-time simulation. Prefer prior-year CDL or a training-history corn-frequency mask; retain same-year CDL only as explicitly retrospective sensitivity.
- **Context:** Final CDL can reveal crop location unavailable at prediction time.
- **Alternatives:** Same-year final CDL, pre-season acreage approximation.
- **Rationale:** Prevent hindsight leakage while preserving sensitivity analysis.
- **Consequences:** Mask policy must be configuration-driven and tested.

## 2026-07-16 — Environment and embeddings
- **Status:** Accepted for current audit
- **Decision:** Keep embeddings optional and keep core code CPU-capable. Do not claim ROCm or Prithvi support.
- **Context:** AMD RX 7800 XT is visible through OpenCL; audited Torch 2.13.0 is CPU-only, and Transformers import fails due to a `huggingface-hub` version conflict.
- **Alternatives:** Force CUDA/ROCm assumptions or block all work on embeddings.
- **Rationale:** Windows does not provide the assumed PyTorch ROCm path; interpretable indices and classical baselines must remain usable.
- **Consequences:** A frozen encoder requires separate validation and exact preprocessing metadata.

## 2026-07-16 — User working tree preservation
- **Status:** Accepted
- **Decision:** Do not create a branch/tag/commit or revert current changes during audit.
- **Context:** `config.py` is modified, `src/__init__.py` is untracked, and tracked bytecode deletions/modification exist. Ownership is not inferable.
- **Alternatives:** Commit or stash automatically.
- **Rationale:** Avoid capturing or discarding unreviewed user changes.
- **Consequences:** Recovery point is commit `c7ab817`; audit documents are additive and working tree remains dirty.

## 2026-07-17 — Core environment and configuration boundary
- **Status:** Accepted
- **Decision:** Use a project-local `uv` environment pinned by `uv.lock`, CPython 3.11, and a side-effect-free YAML configuration package. Keep Earth Engine/geospatial, gradient-boosting, embedding, and visualization stacks as extras.
- **Context:** The Hermes/global environment has interpreter ambiguity, missing optional packages, a broken Transformers/huggingface-hub combination, and CPU-only Torch.
- **Alternatives:** Retain broad unpinned `requirements.txt`; make all optional dependencies mandatory; use Torch during configuration import.
- **Rationale:** A minimal locked core can test configuration and future tabular research components on Windows while optional stacks are validated independently.
- **Consequences:** `pyproject.toml`/`uv.lock` are authoritative for new work. `requirements.txt` is legacy and will be retired or reconciled only in a later explicitly scoped task.

## 2026-07-17 — Legacy prototype test handling
- **Status:** Accepted
- **Decision:** Explicitly module-skip `tests/test_modules.py` pending replacement by adapter and pipeline-contract tests.
- **Context:** It hard-codes a nonexistent `/c/AICrops/src` path, assumes Illinois-era constants, imports optional services during collection, and contains placeholders.
- **Alternatives:** Install all optional packages just to collect it; silently delete it; leave the full suite broken.
- **Rationale:** The skip is visible in test output and prevents obsolete prototype checks from being reported as valid coverage.
- **Consequences:** The full core suite reports one explicit skip; Phase 4+ must replace this test with credible coverage before a final audit.

## 2026-07-17 — Offline fixture-first source adapters
- **Status:** Accepted
- **Decision:** Implement source contracts and all Phase-4 domain adapters first as bounded JSON-fixture adapters, with deterministic request cache keys and payload/metadata artifacts. Do not use these fixtures as research observations.
- **Context:** No provider, license, authentication, release-time history, or Earth Engine workload estimate has been validated. Bulk downloads are prohibited by the storage and scientific-risk gates.
- **Alternatives:** Directly connect legacy modules to public endpoints; generate random mock data; defer interfaces until providers are selected.
- **Rationale:** Fixture contracts make cache, provenance, validation, failure, and retry behavior testable without credentials or network ambiguity.
- **Consequences:** Phase 4 is accepted only as interface infrastructure. Real adapters must retain this contract and add provider/version/release-time details before Phase 5 can use external data.

## 2026-07-17 — Fixture-only sample baseline is an infrastructure test
- **Status:** Accepted
- **Decision:** Use versioned offline fixtures and a chronological linear regression only to prove the Phase-5 pipeline boundary. Label every resulting artifact `fixture_smoke_test_not_scientific` and prohibit overwrite of a nonempty output directory.
- **Context:** No real source, market contract, crop mask, or release-time dataset is validated. A numerical metric could otherwise be misread as a research result.
- **Alternatives:** Wait for real adapters before testing the pipeline; use raw legacy mock modules; present the sample metric as an early result.
- **Rationale:** A small fully traceable run discovers integration defects early while minimizing storage, credentials, and scientific overclaim risk.
- **Consequences:** The fixture smoke command is reproducible but cannot contribute to the paper, ablation matrix, lead-lag conclusions, or claims of satellite value.

## 2026-07-17 — Real-time-safe geography and weighting contracts
- **Status:** Accepted for fixture contract scope
- **Decision:** Four-state identities use stable FIPS codes; candidate grid spacing is constrained to 20 or 25 km; primary mask and aggregation policies require prior-year information. Same-year masks are available only as explicitly named retrospective policy types.
- **Context:** Final CDL and final production information can leak crop location or crop outcome unavailable at the forecast cutoff.
- **Consequences:** `aicrops.geo` proves availability-policy mechanics but remains non-geospatial until real boundary/CDL adapters, CRS checks, and raster intersections are validated.

## 2026-07-17 — Free-budget Earth Engine smoke boundary
- **Status:** Accepted
- **Decision:** Earth Engine access is limited to authenticated metadata and future tiny reducers: point/small geometry, at most 31 days, at most three scenes, cloud-property filtering, local artifact provenance, and no automatic exports.
- **Context:** The project is intended to remain free and locally reproducible; large exports and paid cloud services are unnecessary for interface validation.
- **Consequences:** The Phase-8 live result proves access and bounded query mechanics only. It is not a satellite feature result or scientific finding.

## 2026-07-17 — Availability-first multimodal alignment
- **Status:** Accepted for fixture contract scope
- **Decision:** Every feature source must record observation, publication, availability, and revision status; model inputs include only first-release records available no later than the feature cutoff. Finance targets must begin strictly after cutoff and identify the contract.
- **Consequences:** Fixture contracts prove timing mechanics only. Real weather, USDA, and market providers still require documented publication/revision/contract policies.

## 2026-07-17 — Leakage failures must be executable
- **Status:** Accepted
- **Decision:** Future availability, invalid target windows, and training-target overlap with final-test inputs are hard failures rather than warnings. The fixture runner invokes the same guard before baseline fitting.
- **Consequences:** Future model code must use chronological splits with embargoes and cannot bypass the timing ledger.

## 2026-07-17 — Free-provider development stack
- **Status:** Provisional, pending real-adapter and license validation
- **Decision:** Use authenticated Earth Engine for bounded Sentinel/CDL access, keyless Open-Meteo as the initial weather-adapter candidate, USDA NASS Quick Stats/Crop Progress for agricultural controls, and optionally NOAA CDO/FRED for cross-check or control variables. Treat no-key market feeds such as Stooq as exploratory only; retain the requirement for an authorized official CME settlement provider, individual-contract maturity panel, liquidity policy, and explicit expiry/roll handling before research conclusions.
- **Consequences:** `.env.example` contains only placeholders and provider selectors. The local `.env` remains ignored and is not read or overwritten by the agent.

## 2026-07-17 — Classical models precede geospatial fine-tuning
- **Status:** Accepted for fixture baseline scope
- **Decision:** Compare naive-zero, Ridge, Lasso, and deterministic Random Forest models on identical embargoed chronological rows before introducing pretrained encoders or fine-tuning.
- **Consequences:** Metrics are persisted per model but remain fixture-only until real provider data and a valid study panel are available.

## 2026-07-17 — Identical-fold satellite increment testing
- **Status:** Accepted for fixture framework scope
- **Decision:** Conventional-only, indices-only, and conventional-plus-indices feature sets must be evaluated with identical expanding chronological folds and embargo rules; outputs retain feature-set and fold labels.
- **Consequences:** Any future satellite-value claim must compare saved predictions from identical rows, folds, and baseline models.

## 2026-07-17 — Open-Meteo as initial weather adapter
- **Status:** Implemented and bounded-smoke verified
- **Decision:** Use Open-Meteo archive as the first keyless weather adapter for daily maximum temperature and precipitation, bounded to 31 days and a point request until aggregation and revision policy are validated.
- **Consequences:** Open-Meteo artifacts retain provider/request/checksum provenance but do not yet establish a real-time availability or historical-revision policy for research claims.

## 2026-07-17 — NASS Quick Stats revision boundary
- **Status:** Adapter implemented and bounded-live verified
- **Decision:** The NASS adapter normalizes bounded weekly crop-condition values but labels Quick Stats results `provider_latest_unverified`. It must not substitute for a first-release historical archive in real-time analysis.
- **Consequences:** The allowlisted local loader enables a local `.env` key without logging it; explicit shell values still take priority. Future historical analyses must retain release timestamps and either identify an archived first-release route or explicitly report retrospective/latest-data limitations.

## 2026-07-17 — Safe local provider environment loading
- **Status:** Implemented and integration-verified
- **Decision:** AICrops reads only an allowlist of provider variables from local `.env`, performs no shell expansion or mutation, ignores unknown keys, and gives explicitly exported process variables precedence.
- **Consequences:** Provider adapters can be constructed through their local-environment factory methods without users manually exporting each key. Secret values must never enter logs, artifacts, tracked files, or chat.

## 2026-07-17 — Exploratory Stooq finance boundary
- **Status:** Adapter implemented; live CSV response unavailable from this environment
- **Decision:** Stooq is a development-only adapter. Every artifact is explicitly non-official, uses a caller-supplied symbol label only, and has no CME contract/roll/settlement authorization.
- **Consequences:** It may exercise mechanics if valid CSV becomes available but cannot serve as the research target. An authorized provider, concrete maturity-panel mapping, settlement timestamp, liquidity policy, and expiry/roll handling remain required.

## 2026-07-17 — Phase 14 frozen encoder boundary
- **Status:** Bounded CPU smoke verified
- **Decision:** Use a lazy Hugging Face frozen-encoder interface that defaults to local-files-only operation and freezes parameters. `microsoft/resnet-50` was metadata-checked as Apache-2.0 and cached with only configuration, preprocessor, and safetensors weights.
- **Consequences:** Missing optional dependencies still yield an explicit blocker rather than breaking core imports. The encoder now returns tabular `(batch, features)` output, but no real satellite patch pipeline exists and the synthetic smoke output cannot be interpreted as a research result.

## 2026-07-17 — Phase 15–16 phenology and report-window design
- **Status:** Reusable leakage-safe design layer implemented; empirical analysis blocked.
- **Decision:** Require caller-supplied, provenance-bearing stage labels and USDA release timestamps. Do not infer stage thresholds from GDD or invent a report schedule. Lag columns are strictly prior-cutoff values with no backfill.
- **Consequences:** The project can form valid exploratory design matrices once real data exist, but it cannot responsibly generate horizon curves or timing claims until aligned feature/target panels and authorized settlement targets are available.

## 2026-07-17 — Phase 17–19 explainability and robustness contracts
- **Status:** Reusable contracts implemented; empirical outputs blocked.
- **Decision:** Require held-out caller-supplied inputs with identical indexes and unique labels, non-negative non-boolean deterministic seeds, exactly one declared change per ablation, and matching valid SHA-256 data/fold hashes for every comparison. Do not generate SHAP or importance artifacts from fixtures.
- **Consequences:** Future feature-importance and robustness reports are mechanically constrained against fold/data drift, but no empirical ranking, map, or stability claim is valid until the main real experiment is frozen.

## 2026-07-17 — Yahoo Finance fallback and Phase 20–21 tracking
- **Status:** Development fallback and reusable tracking contracts implemented; no empirical claim.
- **Decision:** Use keyless Yahoo `ZC=F` only as an explicit opt-in provider-managed continuous close proxy when a free publication-ready contract-level source is unavailable. Require explicit daily granularity and preserve Yahoo's unit code. Never redistribute raw extracts, label it an official settlement, or infer individual maturity/roll identity. Persist each run under a unique ID with resolved config, non-secret environment metadata, source manifests, folds, predictions, metrics, logs, and SHA-256 checksums.
- **Consequences:** Engineering and real-data panel work can continue without buying CME DataMine, but official-settlement and maturity-panel claims remain blocked. Finalized runs reject external/symlinked artifacts and resealing, and replay verifies every SHA-256 identity. Tracking smoke artifacts contain no fitted model or scientific metric.

## 2026-07-18 — Weekly proxy-panel availability gate
- **Status:** Engineering contract complete; no empirical panel claim.
- **Decision:** Construct weekly Friday-ending Yahoo proxy rows only from caller-supplied `first_release` availability ledgers. Finance, weather, and crop-progress observations with later availability or revised/provider-latest status are excluded rather than backfilled or assigned guessed release times.
- **Consequences:** The contract can create leakage-safe exploratory rows once real first-release ledgers are supplied. Existing Yahoo and Open-Meteo source smokes establish access only; NASS Quick Stats remains unsuitable for historical real-time crop-progress features until a first-release source and release-time policy are validated.

## 2026-07-18 — Public ESMIS Crop Progress and exploratory assumed-availability panel
- **Status:** Implemented, explicitly exploratory
- **Decision:** Use the public ESMIS archived NASS Crop Progress TXT route as the keyless source of first-release report content for the four target states. Normalize only the report's Corn Condition good-plus-excellent percentage. Treat a report with only a date as conservatively available at 12:00 UTC the following day. Permit Yahoo and Open-Meteo only under an explicit `exploratory_assumed_next_day` availability mode, never as verified historical availability.
- **Context:** ESMIS provides dated weekly report archives without a Quick Stats key. Yahoo and Open-Meteo provide useful free retrospective records but not a verified as-of archive/revision ledger.
- **Consequences:** The project can build and test a bounded real-source proxy panel, but its status is `exploratory_proxy_assumed_next_day_availability_not_realtime`. It must not support real-time, tradable, official-settlement, or maturity-specific claims.

## 2026-07-18 — Stale USDA controls prohibited across seasons
- **Status:** Accepted and regression-tested
- **Decision:** A Crop Progress observation may be used for at most 14 days and only within its own season/year.
- **Context:** The first publication analysis exposed previous-autumn Corn-condition values carried into the following spring. This was not future leakage, but it was invalid seasonal alignment.
- **Consequences:** The affected v1 publication analysis is superseded. Final analysis filters and regression-tests crop-report age before fitting any model.

## 2026-07-18 — Final-season isolation
- **Status:** Accepted and regression-tested
- **Decision:** Use 2017--2023 only for expanding walk-forward analysis, permutation importance, feature-family comparisons, and narrative development. Keep 2024--2025 as a separate terminal holdout.
- **Context:** Earlier v2 exploratory output allowed final seasons into aggregate walk-forward and importance calculations.
- **Consequences:** v2 is retained only as audit history. The authoritative final runner reports development and final evidence separately and checks exact final cutoff identity.

## 2026-07-18 — Separate biophysical indices from observation coverage
- **Status:** Accepted
- **Decision:** The preregistered primary comparison is conventional controls versus the same controls plus NDVI/EVI/NDWI/red-edge NDVI. Scene count and valid-pixel count are evaluated in separate coverage-only and all-satellite sensitivities.
- **Context:** Coverage fields can encode acquisition/cloud/season mechanics and must not silently become evidence of crop health.
- **Consequences:** Any claim about satellite mechanisms must distinguish indices from coverage. Held-out permutation importance remains predictive, not causal.

## 2026-07-18 — Hardware-aware classical training
- **Status:** Accepted and executed
- **Decision:** Train scaled Ridge, scaled Lasso, and 300-tree Random Forest models locally. Random Forest uses all available logical CPU processors (`n_jobs=-1`).
- **Context:** The live host has an Intel i7-14700KF, 32 GB RAM, and AMD RX 7800 XT, but the locked PyTorch build is CPU-only and exposes no CUDA/HIP device. The weekly sample is too small to justify neural/foundation-model fine-tuning.
- **Consequences:** The CPU is used efficiently and deterministically. The GPU is not falsely represented as used; forcing a neural model would add backend and overfitting risk without adding credible evidence.

## 2026-07-18 — Statewide satellite aggregation is a documented sensitivity
- **Status:** Accepted as exploratory design amendment
- **Decision:** Use equal-weight means of the four prior-year-CDL-masked statewide Sentinel summaries for the final free-budget proxy analysis, with leave-one-state-out sensitivity.
- **Context:** The frozen configuration lists candidate 20/25-km grids, but the completed Earth Engine artifacts are statewide 500-m reducer summaries rather than a persisted grid-cell panel.
- **Consequences:** The run cannot claim that the preregistered grid analysis was executed. State exclusion is reported, and grid-level replication remains future work rather than being silently inferred.
