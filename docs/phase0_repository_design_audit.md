# Phase 0 Repository Design Audit

## Scope and method

The repository was inspected before freezing the new protocol. The inspection covered the complete non-environment structure (6,365 files excluding `.git`, `.venv`, Python/tool caches), then deeply reviewed all maintained research-facing documentation, YAML/JSON configurations, 58 package/source modules, 11 runners, 47 primary test modules, data schemas/manifests, NinjaTrader exporter sources, and experiment metadata/guides. Raw provider payloads and binary model artifacts were structurally inventoried and traced through manifests; they were not reopened to derive or interpret results. The ignored local `.env` was not read.

Repository identity at inspection: branch `research`, HEAD `c7ab8176c8f9f921cedaf9b09cb4a7ccdb256e1b`, dirty working tree. Phase 0 did not revert, overwrite, train, or rerun existing experiments.

## Representative files inspected

- Authority/orientation: `README.md`, `docs/REPOSITORY_GUIDE.md`, `docs/CURRENT_STATE.md`, `docs/DECISIONS.md`, `docs/PROJECT_SPEC.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/PREREGISTRATION.json`, `docs/ARCHITECTURE.md`, `docs/DATA_SOURCES.md`, `docs/REPRODUCIBILITY.md`, `docs/INDEPENDENT_REVIEW.md`, `docs/TRAINING_GUIDE.md`, `docs/SATELLITE_FEATURE_RESULTS.md`.
- Configuration: `config/default.yaml`, `config/research_proxy.yaml`, `config/ensemble_research.yaml`, `config/satellite_feature_research_v4.yaml`, `pyproject.toml`, `uv.lock` metadata.
- Core design code: `src/aicrops/config.py`, `research_config.py`, `geo/__init__.py`, `availability.py`, `leakage.py`, `aligned_panel.py`, `multi_horizon.py`, `satellite_panel.py`, `satellite_features.py`, `publication.py`, `baselines.py`, `walk_forward.py`, `uncertainty.py`, `importance.py`, `robustness.py`, `encoders.py`, `experiments.py`, `final_validation.py`, `contract_ledger.py`, `contract_targets.py`.
- Provider/financial evidence: `ninjatrader/AddOns/AICropsKinetickCornExporter.cs`, `data/manifests/kinetick_corn_contracts.csv`, `data/manifests/kinetick_corn_contract_coverage.csv`, `data/processed/kinetick/corn_contract_panel.csv`, USDA contract-ledger code/manifests, and source adapter modules.
- Execution/tests: all files under `scripts/*.py` and `tests/test_*.py` were included in structure/symbol review; targeted design evidence came especially from tests for configuration, geography, availability, leakage, aligned panel, multi-horizon targets, satellite panel, baselines, walk-forward, uncertainty, importance, publication, final validation, contracts, and NinjaTrader export.
- Experiment evidence: all experiment directories were inventoried. Metadata/guides/configs for final proxy v1–v8, USDA contract exploration, expert-mixture extensions, and post-hoc satellite-feature v1–v4 were reviewed without rerunning or interpreting metrics.

The machine-readable decision-to-evidence map is `artifacts/phase0/repository_evidence.csv`.

## Existing design decisions found

### Confirmed and retained

1. Four-state scope: Iowa, Illinois, Nebraska, Minnesota with FIPS 19/17/31/27.
2. Candidate crop years 2017–2025 and weekly analysis.
3. Forward log returns, not raw prices, as the intended target class.
4. Strict observation/publication/availability timing, first-release status, cutoff filtering, and target-after-cutoff checks.
5. Chronological evaluation, embargoes, identical-row comparisons, saved OOS predictions, and training-only preprocessing.
6. Primary incremental satellite question compares conventional controls with the same controls plus ordinary indices; coverage fields must remain distinguishable.
7. RMSE as the previously frozen ranking metric.
8. Classical regularized linear models before neural fine-tuning; Random Forest is already the deterministic nonlinear comparator.
9. Prior-year crop-mask policy as the real-time-safe default; same-year final CDL is retrospective.
10. Immutable artifact directories, manifests, checksums, code/input/environment identity, and fail-closed replay.
11. Null findings are valid and feature importance is predictive, not causal.
12. Exact individual contract identity and `DoNotMerge` are available in the Kinetick export.

### Partially implemented, not scientifically validated

- Weekly Friday panel and timing ledgers exist, but the maintained implementation targets Yahoo `ZC=F`, not the new individual December contract.
- 1/3/5/10/20 trading-day targets exist; 1/2/4-week targets do not yet exist as the frozen primary contract.
- Ordinary Sentinel indices, coverage variables, weekly changes, prior-season anomalies, and statewide aggregations exist; all requested SWIR/stress/crop-stage features and explicit one-complete-week lag require implementation review.
- Ridge and Random Forest exist, but the frozen M0–M4 hierarchy, seasonal-mean benchmark, fold-specific tuning, M2-relative OOS-R², and Clark–West tests do not.
- Generic frozen-encoder mechanics exist, but not validated Prithvi identity/preprocessing or a target-free leakage-safe extraction corpus.
- Kinetick individual-contract data/manifests exist, but provider/session OHLC semantics have not been independently validated as official settlements.
- Season-aware moving-block intervals exist, but complete-season cluster resampling and the exact multiplicity plan are new requirements.

### Proposed ideas now resolved by this protocol

- December is now the primary crop-year contract rather than merely an anchor/sensitivity.
- Primary horizons are 1/2/4 weeks, replacing 1/3/5/10/20 trading-day proxy horizons.
- Ridge is the principal model; one Random Forest is secondary.
- M3 versus M2 is the principal satellite test.
- The primary regional aggregate is prior-year-production weighted; equal weighting is sensitivity, conditional on a valid availability ledger.
- Weekly price selection, holiday handling, matched samples, missingness thresholds, multiplicity, and assimilation horizons are now explicit.

## Conflicts between documents/code and the new frozen design

1. `docs/PROJECT_SPEC.md` says December is only an anchor and a maturity panel is primary; the new instruction makes individual crop-year December contracts primary. This Phase 0 protocol is the newest authority for future work.
2. `config/research_proxy.yaml`, `docs/PREREGISTRATION.json`, and `src/aicrops/research_config.py` freeze Yahoo continuous `ZC=F`, 1/3/5/10/20 trading-day horizons, and final seasons 2024–2025. They remain authoritative only for their preserved exploratory proxy run, not this protocol.
3. Existing final/post-hoc outputs opened 2024–2025. The new protocol calls 2025 final and computationally untouched by the new pipeline, but it cannot honestly be called investigator-naïve.
4. `docs/REPOSITORY_GUIDE.md` describes statewide equal-weight satellite aggregation; the old project spec proposed 20/25-km grids. The actual statewide implementation is a prior exploratory sensitivity, not silent evidence that either spatial design is scientifically optimal.
5. Existing OOS-R² in `src/aicrops/baselines.py` is relative to zero forecast; this protocol requires satellite-model SSE relative to M2 SSE.
6. Existing uncertainty uses within-season moving blocks; this protocol makes complete crop seasons the principal resampling blocks.
7. Existing Kinetick README language references an older trading-hours choice while exporter implementation evolved. Provider/export settings must be captured from each authoritative run rather than inferred from stale prose.
8. Earlier docs and outputs contain scientific result interpretations. They are prior exploratory history and cannot be imported as conclusions under the new design.
9. `pyproject.toml` declares MIT while `README.md` states that no redistribution license is supplied and no root license file is identified. Software and provider-data redistribution status must not be inferred from package metadata alone.
10. `docs/DATA_SOURCES.md` presents licensed CME DataMine as the official route, while newer local evidence includes USDA MARS direct settlements and downloaded CME/Kinetick manifests. Acquisition does not by itself establish field validity, licensing, or authority.
11. `docs/PREREGISTRATION.json` historically records `results_opened=false`; newer ensemble and satellite-feature configurations correctly record that 2024–2025 were opened. The historical flag is not current status.
12. `docs/REPOSITORY_GUIDE.md` omits newer ensemble, satellite-feature, and contract-panel configurations and is not a complete current experiment index.

## Obsolete approaches

- Flat legacy modules under `src/`, `pipeline.py`, `requirements.txt` as authority, Illinois-only 2019–2021 design, simple 30-day price target, random splitting, and mock/fixture scientific claims.
- Yahoo `ZC=F` or Stooq continuous/provider-managed proxies as the primary financial instrument.
- Continuous, merged, rolled, or back-adjusted contracts for the primary estimand.
- Same-year final CDL in a real-time primary analysis.
- Lasso/model tournaments, post-hoc expert stacking, and engineered-satellite searches as confirmatory specifications.
- Previously opened 2024–2025 periods as pristine confirmatory evidence.
- Treating coverage importance as crop-health evidence or one coefficient/SHAP value as a stable mechanism.
- Calling provider OHLC official CME settlement without field validation.

## Design assumptions not yet implemented

- Crop-year December contract weekly ledger with exact holiday/end-point rules.
- 1/2/4-week same-contract log settlement targets.
- M0 seasonal mean and complete M0–M4 feature-family enforcement.
- Nearby/intermediate spreads aligned to each origin without maturity leakage.
- Primary one-complete-week satellite shift and two-week robustness lag across all features.
- Training-fold Ridge alpha selection and M2-relative OOS-R².
- Complete-season resampling, Clark–West, HAC support, and multiplicity correction.
- Frozen Prithvi extraction and fold-only dimensionality reduction.
- Local-projection assimilation analysis at 0/1/2/3/4/6/8 weeks.
- Protocol-specific immutable runner and replay checks.
- Verified first-notice/last-trade calendar and deterministic liquidity/expiry handling for secondary contract panels.
- Historical real-time availability validation for retrospective weather/Sentinel inputs and ESMIS intraday release assumptions.
- Provider-data, derived-data, and software redistribution-rights resolution.

## Decisions requiring later approval

User/methodological approval is required before Phase 1 for the independent settlement reference/tolerance, Prithvi checkpoint/preprocessing/license, volume/open-interest admission rule, production-weight availability source, handling of 2025's prior investigator exposure, verified exchange calendars/liquidity rules, and historical availability/redistribution rights. These are recorded in `artifacts/phase0/unresolved_decisions.csv`. Approval cannot be based on model performance and cannot silently amend frozen primary decisions.

## Phase boundary

This audit and its companion protocol are documentation/configuration artifacts only. No model was trained, no embedding was extracted, no experiment was rerun, no significance was calculated, and no finding was interpreted during Phase 0.
