# Testing Strategy

## Current verified final baseline (2026-07-18)

The authoritative offline command is:

```bash
env -u PYTHONPATH uv run pytest -m "not network" -q
```

It returns **124 passed, 1 explicit legacy skip, 3 network tests deselected**. The skip is
`tests/test_modules.py`, which covers the obsolete flat prototype and is not counted as
validated research behavior. Final-analysis regressions now cover sealed-season isolation,
feature-family separation, exact paired row/target equality, season-aware non-circular
bootstrap blocks, observation-end satellite staleness, trained-model reuse, source-cache
integrity, final artifact checksum/inventory replay, external source/code hash replay, exact
package coverage, and required Git identity metadata. Adversarial tests alter source files, omit
collection-derived identities, fabricate kind/path coverage, change code hashes and package
identities, and remove Git fields; every case requires fail-closed rejection.
The suite also verifies that replay refuses a missing Git checkout and duplicate executable paths.
An upstream-omission regression removes a collection artifact and matching source row while leaving
the frozen source scope unchanged; verification must reject the incomplete collection.

The authenticated network group returns **3 passed** after
Sentinel season queries were bounded to four-week Earth Engine aggregation batches.

Static and build gates are:

```bash
env -u PYTHONPATH uv run ruff check src/aicrops tests scripts --exclude tests/test_modules.py
env -u PYTHONPATH uv run mypy src/aicrops scripts/run_final_research.py
env -u PYTHONPATH uv run python -m compileall -q src/aicrops tests scripts
uv lock --check
git diff --check
```

The chronological history below documents how coverage was built; its older cumulative test
counts are retained as provenance rather than current totals.

## Principles
Tests must be deterministic, offline by default, explicit about optional services/hardware, and incapable of presenting mock data as real observations. Primary financial evaluation uses temporal splits only.

## Categories
- **Unit:** config/date/target/index/aggregation/contract-selection/availability/missingness/weighting/provenance functions.
- **Integration:** small adapter parses, dataset assembly, baseline fit, and experiment artifacts. External services are mocked unless marked network.
- **Data contract:** schemas, dtypes, unique keys, bounds/CRS, feature dimensions, source metadata, row-count changes, and checksums.
- **Leakage:** reject future feature timestamps, post-cutoff releases, target overlap with cutoff, random primary split, global preprocessing, future seasonal normals, and hindsight weights/masks.
- **Smoke:** one-command fixture pipeline; authenticated bounded Earth Engine sample separately; small baseline and satellite-index comparisons labeled smoke tests.
- **Determinism:** fixed seeds, stable folds/artifact hashes where expected, and tolerance-aware numerical assertions.
- **Hardware:** optional markers for encoder/backend tests; CPU is mandatory for core tests.

## Intended commands
Once Phase 3 creates the project environment and markers:
- `uv run pytest -m "not network and not hardware"`
- `uv run pytest tests/unit`
- `uv run pytest tests/integration -m "not network"`
- `uv run pytest tests/data_contract`
- `uv run pytest tests/leakage`
- `uv run pytest tests/smoke -m "not network"`
- `uv run pytest -m network` only after explicit credentials/network setup
- `uv run ruff check .` and `uv run mypy src/aicrops` after tooling is configured

These commands are targets, not currently verified commands.

## Current verified baseline (2026-07-17)
- Project-local test environment: `uv sync --extra dev`, CPython 3.11.15.
- Core suite: `uv run pytest -q` returns **9 passed, 1 skipped**. The skip is `tests/test_modules.py`, an explicit legacy-prototype quarantine—not a pass.
- Static checks: `uv run ruff check config.py src/aicrops tests/test_project_config.py tests/test_legacy_config.py` and `uv run mypy src/aicrops` pass.
- Configuration smoke: `config/default.yaml` and `config/sample.yaml` load through `aicrops.config.load_config` offline.
- Source-contract suite: `tests/test_source_contract.py`, `tests/test_source_catalog.py`, and `tests/test_source_retry.py` validate deterministic request keys, bounded fixture payload/metadata/cache behavior, all seven Phase-4 domains, request validation, source mismatch rejection, and retry bounds. The verified full suite is now **9 passed, 1 explicit legacy skip**.
- Fixture sample suite: `tests/test_sample_pipeline.py` and `tests/test_sample_cli.py` verify traceable feature/target/prediction/metric/manifest artifacts, strict post-cutoff target starts, chronological test predictions, module CLI operation, and no silent output overwrite. The verified full suite is now **12 passed, 1 explicit legacy skip**.
- Validation suite: `tests/test_validation.py` verifies checksum/row/missingness summaries, seven-source lineage, and rejection of corrupted prediction schemas. The verified full suite is now **14 passed, 1 explicit legacy skip**.
- Geography suite: `tests/test_geography.py` verifies stable four-state FIPS IDs, supported grid settings, prior-year mask enforcement, fixture coverage, and non-hindsight weighting. The verified full suite is now **17 passed, 1 explicit legacy skip**.
- Satellite suite: `tests/test_satellite.py` verifies NDVI/EVI/NDWI/red-edge formulas, weekly compositing, duplicate-scene and missing-band failures, and future-normal rejection. The verified full suite is now **20 passed, 1 explicit legacy skip**.
- Availability suite: `tests/test_availability.py` verifies first-release cutoff filtering, impossible revision ordering, strict post-cutoff finance targets, and DataFrame alignment. The verified full suite is now **24 passed, 1 explicit legacy skip**.
- Leakage suite: `tests/test_leakage.py` verifies future-availability, target-overlap, and embargoed chronological-holdout failures. The verified full suite is now **27 passed, 1 explicit legacy skip**.
- Baseline suite: `tests/test_baselines.py` verifies identical embargoed test rows across naive-zero/Ridge/Lasso/Random-Forest price-return baselines, metric schema, leakage rejection, and no-overwrite artifacts.
- Walk-forward suite: `tests/test_walk_forward.py` verifies identical expanding-window folds across conventional, indices-only, and combined feature sets, plus no-overwrite fold artifact persistence. The verified full suite is now **32 passed, 1 explicit legacy skip**.
- Open-Meteo suite: `tests/test_open_meteo.py` verifies bounded normalized daily weather artifacts, provider metadata, coordinate validation, and malformed-response rejection. One seven-day Iowa-point live smoke request completed successfully.
- Environment suite: `tests/test_environment.py` verifies that only allowlisted provider settings are read, `.env` lines are never executed, and explicit shell settings override local-file values.
- NASS suite: `tests/test_nass.py` verifies normalized weekly crop-condition artifacts, explicit latest-revision labeling, API-key requirement, malformed-response rejection, and safe `.env`-based construction. A bounded Iowa Corn Good-condition live smoke request returned two records without exposing a key.
- Stooq suite: `tests/test_stooq.py` verifies bounded normalized close records, explicit exploratory/non-official metadata, malformed-CSV rejection, and a provider user-agent. Live CSV delivery returned an HTML interstitial in this environment and was safely rejected.
- Yahoo Finance suite: `tests/test_yahoo_finance.py` verifies bounded keyless chart normalization, exchange-timezone trade dates, canonical daily dates and non-empty unit/timezone metadata, strict timestamps/numeric values/provider identity, explicit continuous-close/non-settlement provenance, and full cache checksum/request/provider/record revalidation. It does not validate individual CME contracts or official settlements.
- Encoder suite: `tests/test_encoders.py` verifies the optional frozen-encoder environment blocker, configuration validation, and flattening to tabular embeddings. The bounded CPU smoke initializes cached Apache-2.0 ResNet-50 and writes one synthetic `(1, 2048)` embedding; it is not a satellite result.
- Phenology suite: `tests/test_phenology.py` verifies caller-supplied growth-stage interactions, strictly prior temporal lags, availability-ledger enforcement, and caller-supplied USDA report-window exclusion. It intentionally does not infer biological GDD stage thresholds or generate empirical financial conclusions.
- Robustness suite: `tests/test_robustness.py` verifies deterministic non-negative integer seeds, exact frame/target index alignment, unique frame labels and feature names, exactly-one-factor ablations, and valid identical 64-character data/fold SHA-256 lineage required for comparative runs. No fixture output is represented as feature importance or robustness evidence.
- Experiment suite: `tests/test_experiments.py` verifies exclusive run directories, exact name-to-canonical-path bindings for non-empty artifact inventories, owned non-symlink artifact paths, immutable finalization, checksum-verified replay, SHA-256 sealing, and recursive rejection of secret-like persisted fields. The bounded integrity smoke re-verified seven artifacts and computes no metrics.

## Audit baseline (2026-07-16)
- Compileall passed for existing Python files.
- `validate_structure.py` failed: 7/10 imports; missing Earth Engine, broken Transformers dependency versions, missing CatBoost.
- Pytest could not start because pytest is absent from the active Hermes interpreter.
- Existing `tests/test_modules.py` is stale: hard-coded `/c/AICrops/src`, Illinois-era assertions, nonexistent `MODEL_NAME`, and placeholder assertions. It is not credible coverage.

## External-service behavior
Offline unit tests must never launch Earth Engine authentication. Network tests detect missing package/auth and skip with an actionable reason. Adapters use recorded small fixtures where licensing permits and assert source metadata.

## Required leakage injection tests
Each guard must have a failing fixture: feature availability after cutoff; USDA release after prediction timestamp; target start at/before cutoff; random split requested; preprocessor fitted outside training fold; final-season production weights used earlier; seasonal normal using future years; same-year retrospective CDL represented as real-time.
