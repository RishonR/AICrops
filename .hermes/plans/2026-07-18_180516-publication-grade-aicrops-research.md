# Publication-Grade AICrops Research Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build, locally train, evaluate, and audit a reproducible research system that uses 2017–2025 Corn-growing-season data to answer whether satellite features improve out-of-sample Yahoo Corn-futures proxy forecasts, which satellite patterns are associated with any improvement, and over what forecast horizons those effects appear.

**Architecture:** Extend the existing `src/aicrops` contracts into a resumable real-data CLI. Immutable source artifacts flow through validated four-state geography, prior-information crop masks, weekly Sentinel/weather/USDA features, cutoff-aware Yahoo proxy targets, frozen walk-forward folds, classical and locally trained incremental models, uncertainty/robustness analyses, and checksum-bound paper outputs. Every stage is gated; engineering or bounded integration output cannot be promoted to empirical evidence.

**Tech Stack:** Python 3.11, `uv`, pandas, NumPy, scikit-learn, Earth Engine, GeoPandas/Rasterio, optional XGBoost/LightGBM, optional PyTorch/Transformers frozen encoders, pytest, Ruff, mypy, Matplotlib/Seaborn, SHA-256 experiment manifests.

---

## Scientific contract

### Question 1 — Does satellite data improve Corn-futures forecasting?

Primary estimand: paired out-of-sample metric difference between an identical-row conventional model and that model plus cutoff-safe satellite indices.

Primary models:

1. zero-return benchmark;
2. finance + calendar;
3. finance + calendar + weather;
4. finance + calendar + weather + USDA;
5. satellite indices only;
6. conventional controls + satellite indices.

Primary evidence:

- identical rows, folds, targets, and tuning budgets;
- MAE, RMSE, out-of-sample R², correlation, and directional accuracy;
- fold/year-level paired effects;
- moving-block bootstrap confidence intervals;
- overlap-aware forecast comparison where defensible;
- null result accepted as the scientific result.

Decision rule: report improvement only if the preregistered satellite increment has a consistent favorable sign, a nontrivial effect size, uncertainty excluding materially adverse performance, and reasonable stability across held-out seasons and robustness variants. Do not equate in-sample fit or isolated significance with improvement.

### Question 2 — If yes, what patterns are associated with improvement?

Use only held-out predictions and training-fold-fitted transformations. Characterize:

- index family: NDVI, EVI, NDWI, red-edge, stress/coverage;
- geography: Iowa, Illinois, Nebraska, Minnesota, grid/state aggregation;
- timing: week of season and crop stage;
- condition: anomalies, levels, changes, precipitation/heat interactions;
- persistence: strict prior lags;
- stability: fold/year importance and state/feature ablations.

Evidence methods: held-out permutation importance, one-factor ablations, stage interactions, state exclusion, temporal stability, and maps. SHAP is optional and secondary. Describe predictive associations, not causal mechanisms.

### Question 3 — How long until effects appear in futures prices?

Train/evaluate the same frozen design at 1, 3, 5, 10, and 20 trading-day forward-return horizons. Estimate the incremental satellite effect by horizon with block-aware confidence intervals, report the entire preregistered curve, and define any peak as a conditional predictive horizon—not proof of when the market first observed or incorporated information.

### Target limitation

The operational target is Yahoo `ZC=F`, labeled in every artifact as an unofficial provider-managed continuous close proxy with unverified roll/revision policy and no individual maturity identity. The first paper must be titled and written as an exploratory Corn-futures-proxy study. A maturity-specific official-CME paper requires a separately authorized contract-level source and is not silently substituted into this plan.

---

## Gate A — Freeze design before final results

### Task 1: Create the research configuration schema

**Objective:** Encode every choice that could otherwise be changed after seeing results.

**Files:**
- Create: `config/research_proxy.yaml`
- Create: `src/aicrops/research_config.py`
- Test: `tests/test_research_config.py`
- Modify: `docs/PROJECT_SPEC.md`
- Modify: `docs/DECISIONS.md`

**Configuration fields:**

- seasons `2017..2025`;
- window `03-15` through `11-15`, primary `04-01` through `09-30`;
- states and FIPS;
- Friday cutoff and timezone;
- horizons `[1, 3, 5, 10, 20]` trading days;
- Yahoo symbol/series labels and limitations;
- weather variables and coordinates/grid;
- ESMIS metrics;
- grid sizes `[20, 25]` km;
- primary mask `prior_year`, sensitivity `training_history_frequency`;
- minimum valid-pixel/scene thresholds;
- feature groups;
- fold seasons and embargo rules;
- model families, seeds, tuning grids;
- primary metric/comparison;
- bootstrap block/repetition settings;
- ablation matrix;
- final-test lock;
- local storage/request/task limits.

**TDD:**

1. Add tests rejecting missing horizons, duplicate states, non-Friday policy, same-year primary masks, unbounded downloads, Yahoo mislabeled as official, negative seeds, and overlapping final-test/training seasons.
2. Run `uv run pytest tests/test_research_config.py -q`; expect RED because module is absent.
3. Implement immutable typed configuration and resolution.
4. Rerun; expect GREEN.
5. Run Ruff/mypy and save the resolved config hash in a fixture assertion.

**Acceptance:** One frozen YAML fully determines source collection, folds, models, comparisons, and paper outputs. No final result is opened before this file and its hash are recorded.

### Task 2: Register the preregistration artifact

**Objective:** Make the three questions, primary comparisons, exclusions, and interpretation rules immutable before full execution.

**Files:**
- Create: `docs/PREREGISTRATION.md`
- Create: `src/aicrops/preregistration.py`
- Test: `tests/test_preregistration.py`

**Steps:**

1. Test that a run cannot be marked `main_confirmatory` without matching config/preregistration SHA-256 values.
2. Implement schema and hash verification.
3. Record all primary/secondary/exploratory analyses and stopping rules.
4. Verify mutation changes the identity and blocks confirmatory execution.

**Acceptance:** All non-preregistered analyses are automatically labeled exploratory.

---

## Gate B — Reproducible real-data collection

### Task 3: Build the resumable research CLI

**Objective:** Replace the one-off 12-row script with a tested orchestration command.

**Files:**
- Create: `src/aicrops/research_pipeline.py`
- Create: `src/aicrops/cli.py`
- Test: `tests/test_research_pipeline.py`
- Test: `tests/test_research_cli.py`
- Modify: `pyproject.toml` to add a console entry point if appropriate

**Interfaces:**

```python
def collect_sources(config_path: Path, output_root: Path, *, dry_run: bool) -> CollectionResult: ...
def build_research_dataset(run: ExperimentRun) -> DatasetResult: ...
def train_research_models(run: ExperimentRun) -> ModelResult: ...
def generate_research_outputs(run: ExperimentRun) -> PaperOutputResult: ...
```

**Required CLI stages:** `dry-run`, `collect`, `validate`, `build-panel`, `freeze-folds`, `train`, `evaluate`, `explain`, `paper`, `verify`, `all`.

**TDD:** Test unique runs, resume after simulated failure, checksum cache replay, no overwrite, no partial success manifest, bounded requests, stage dependency rejection, and secrets rejection.

**Acceptance command:**

```text
uv run aicrops-research all --config config/research_proxy.yaml --output experiments/<run-id>
```

A fixture-backed integration test must execute every stage offline before real collection.

### Task 4: Harden and scale Yahoo collection

**Objective:** Collect the complete bounded 2017–2025 target proxy history reproducibly.

**Files:**
- Modify: `src/aicrops/sources/yahoo_finance.py`
- Create: `src/aicrops/finance/targets.py`
- Test: `tests/test_finance_targets.py`
- Test: `tests/test_yahoo_finance.py`

**Steps:**

1. Add request-window planning tests and daily-granularity/unit/identity assertions.
2. Add cross-window duplicate and continuity validation.
3. Persist raw response, normalized records, retrieval timestamp, and both checksums.
4. Build trading-calendar index and 1/3/5/10/20-day target dates.
5. Reject calendar-row targets and missing/non-forward target intervals.
6. Create provider-snapshot drift report without overwriting earlier snapshots.

**Acceptance:** Complete requested date coverage subject to actual provider trading dates; every target resolves to a future observed trading date; every artifact retains Yahoo limitations.

### Task 5: Scale ESMIS Crop Progress collection

**Objective:** Build a complete keyless first-release four-state USDA report archive for the selected seasons.

**Files:**
- Modify: `src/aicrops/sources/esmis_crop_progress.py`
- Create: `src/aicrops/agriculture/crop_progress.py`
- Create: `tests/fixtures/esmis/` with multiple historical layouts
- Test: `tests/test_esmis_crop_progress_history.py`

**Steps:**

1. Add fixtures from multiple years/layouts and holiday-shifted releases.
2. Parse all five condition categories plus good+excellent and available phenology tables.
3. Validate percentages, state completeness, week-ending/release order, duplicates, and report identity.
4. Generate expected weekly report dates from archive discovery rather than guessed Mondays.
5. Distinguish missing report, format change, and network failure.
6. Collect 2017–2025 bounded releases and emit completeness/missingness reports.

**Acceptance:** Every used crop feature traces to an archived TXT URL/checksum and a conservative availability timestamp; unresolved parser years stop the main run.

### Task 6: Build four-state weather collection

**Objective:** Replace the single Iowa-point smoke with spatially representative four-state weather controls.

**Files:**
- Modify: `src/aicrops/sources/open_meteo.py`
- Create: `src/aicrops/weather/features.py`
- Test: `tests/test_weather_features.py`

**Steps:**

1. Define versioned representative points/grid cells from Task 8 geography.
2. Plan requests in <=31-day windows.
3. Fetch temperature and precipitation for every configured point/season.
4. Add GDD, heat days, dry spells, cumulative precipitation/GDD.
5. Aggregate by state and four-state weights.
6. Fit seasonal normals inside each training fold only.
7. Preserve explicit retrospective/assumed-availability status.

**Acceptance:** Coverage and missingness are reported by day/state/year; no future season contributes to a training-fold anomaly normal.

### Task 7: Add release-calendar controls

**Objective:** Build date-only conservative USDA report-window indicators without inventing intraday history.

**Files:**
- Create: `src/aicrops/agriculture/release_calendar.py`
- Test: `tests/test_release_calendar.py`

**Acceptance:** Report indicators use archived release evidence, are available only after conservative availability, and can be excluded in a preregistered sensitivity run.

---

## Gate C — Real geography, masks, and satellite indices

### Task 8: Implement real four-state geography

**Objective:** Create deterministic state boundaries and 20/25 km grids.

**Files:**
- Create: `src/aicrops/geo/boundaries.py`
- Create: `src/aicrops/geo/grids.py`
- Test: `tests/test_geo_boundaries.py`
- Test: `tests/test_geo_grids.py`

**Steps:**

1. Add failing CRS, invalid geometry, unstable ID, and state-attribution tests.
2. Load/version TIGER/Line boundaries.
3. Project to an area-appropriate CRS.
4. Generate, clip, and identify grids deterministically.
5. Persist boundary/grid manifests and maps.

**Acceptance:** Repeated construction yields identical geometry IDs/checksums and valid four-state coverage.

### Task 9: Implement non-hindsight Corn masks

**Objective:** Restrict satellite aggregation using information plausibly available before the prediction season.

**Files:**
- Create: `src/aicrops/geo/cdl.py`
- Create: `src/aicrops/geo/masks.py`
- Test: `tests/test_cdl_masks.py`

**Policies:** primary prior-year CDL; sensitivity training-history Corn frequency; same-year final CDL only retrospective.

**TDD:** Reject same-year primary masks, future-year rasters, wrong class IDs, invalid CRS, empty coverage, and fold-fitted frequency masks using validation/test years.

**Acceptance:** Every grid-week records mask year/policy/coverage/checksum; primary runs contain no same-year final CDL.

### Task 10: Implement bounded Sentinel collection and quality masks

**Objective:** Query and preprocess real Sentinel-2 Surface Reflectance safely.

**Files:**
- Create: `src/aicrops/satellite/earth_engine.py`
- Create: `src/aicrops/satellite/quality.py`
- Test: `tests/test_earth_engine_queries.py`
- Test: `tests/test_satellite_quality.py`

**Steps:**

1. Validate collection IDs and band schemas.
2. Join quality/cloud layers by stable scene identity.
3. Mask clouds, shadows, snow, saturation, and invalid reflectance.
4. Deduplicate scenes and preserve processing-baseline metadata.
5. Enforce geometry/date/scene/export/task/byte limits.
6. Implement dry-run and resumable task manifests.

**Acceptance:** A tiny real grid/date smoke returns validated masked-pixel diagnostics before any scale-up.

### Task 11: Compute weekly interpretable satellite features

**Objective:** Produce state/grid weekly index features with provenance.

**Files:**
- Create: `src/aicrops/satellite/features.py`
- Create: `src/aicrops/satellite/exports.py`
- Modify: `src/aicrops/satellite.py`
- Test: `tests/test_satellite_features.py`

**Features:** NDVI, EVI, NDWI, red-edge NDVI, stress summaries, mean/quantiles/dispersion, valid-pixel fraction, scene count, cloud-free coverage, strict prior changes, fold-safe anomalies.

**Acceptance:** Every feature row traces to scene IDs, bands, masks, grid IDs, crop-mask policy, week, reducer, coverage, and checksum. Below-threshold coverage becomes missing with a reason, never zero.

### Task 12: Execute staged satellite acquisition

**Objective:** Scale only after bounded acceptance.

**Stages:**

1. one grid × four weeks;
2. one state × one season;
3. four states × one season;
4. four states × 2017–2025.

At each stage run data-volume/task estimates, inspect coverage maps, verify caches, and stop on quota/storage/schema anomalies.

**Acceptance:** A complete weekly satellite-feature table for the configured panel with documented gaps; no raw full imagery download unless required.

---

## Gate D — Dataset and leakage freeze

### Task 13: Build multi-horizon targets

**Objective:** Add 1/3/5/10/20 trading-day forward returns and direction.

**Files:**
- Create: `src/aicrops/datasets/targets.py`
- Test: `tests/test_targets.py`

**Acceptance:** Target start is strictly after cutoff; horizon counts trading observations; target overlap metadata is retained; missing future dates do not shift silently.

### Task 14: Assemble the multimodal panel

**Objective:** Join finance, calendar, weather, ESMIS, and satellite data without date-only leakage.

**Files:**
- Create: `src/aicrops/datasets/assembly.py`
- Create: `src/aicrops/datasets/contracts.py`
- Modify: `src/aicrops/aligned_panel.py`
- Test: `tests/test_dataset_assembly.py`

**Required columns:** cutoff, observation/publication/availability timestamps, revision status, horizon, target interval, target identity, source artifact IDs, state/grid lineage, mask policy, and feature family.

**Acceptance:** Intentional late, revised, duplicate, many-to-many, missing-lineage, and non-forward-target cases fail loudly.

### Task 15: Add conventional and satellite feature groups

**Objective:** Build exact comparison matrices.

**Files:**
- Create: `src/aicrops/features/conventional.py`
- Create: `src/aicrops/features/satellite.py`
- Create: `src/aicrops/features/groups.py`
- Test: `tests/test_feature_groups.py`

**Groups:** finance/calendar, weather, USDA, indices, conventional, conventional+indices. Lags are strict prior-cutoff; no backfill. Scaling/anomalies/selection are pipeline steps fitted only on training data.

### Task 16: Freeze temporal folds

**Objective:** Save deterministic expanding-season folds and isolate final test seasons.

**Files:**
- Create: `src/aicrops/evaluation/folds.py`
- Test: `tests/test_research_folds.py`

**Acceptance:** All feature sets share identical row/data/fold hashes; embargo covers the longest target; final-test years cannot affect preprocessing, tuning, masks, or selection.

### Task 17: Run an independent leakage review

**Objective:** Adversarially inspect assembly, targets, folds, masks, and anomaly fitting.

Convert every material finding into a RED regression test, repair it, rerun targeted/full validation, and require follow-up approval before opening final-test results.

---

## Gate E — Local model training and evaluation

### Task 18: Implement model pipelines and bounded tuning

**Objective:** Train credible local tabular models without tuning leakage.

**Files:**
- Create: `src/aicrops/models/factories.py`
- Create: `src/aicrops/models/training.py`
- Modify: `src/aicrops/baselines.py`
- Test: `tests/test_model_training.py`

**Models:** zero, Ridge, Lasso, Random Forest; optional XGBoost/LightGBM only after baseline completion. Every preprocessing object lives inside the fold/model pipeline. Tuning uses training/validation history only and identical budgets across feature-set comparisons.

**Acceptance:** Deterministic predictions for fixed seeds; no final-test tuning; fitted objects and metadata persisted locally.

### Task 19: Execute the primary model matrix

**Objective:** Produce row-level out-of-sample predictions for every preregistered feature set and horizon.

**Output:** `predictions.csv`, `metrics.json`, fold files, fitted-model metadata, logs, and sealed manifest per run.

**Acceptance:** No metric comparison unless data/fold identities match; no partial failed run published as complete.

### Task 20: Add overlap-aware uncertainty

**Objective:** Estimate uncertainty for paired satellite increments.

**Files:**
- Create: `src/aicrops/evaluation/uncertainty.py`
- Create: `src/aicrops/evaluation/comparisons.py`
- Test: `tests/test_uncertainty.py`

**Methods:** moving-block bootstrap over time/season blocks, paired metric deltas, year/fold summaries, optional DM-style test only with documented assumptions, preregistered multiple-comparison handling.

**Acceptance:** Synthetic calibration tests verify pairing, reproducibility, block preservation, and failure on unequal rows/folds.

### Task 21: Answer Question 1 mechanically

**Objective:** Generate a machine-readable satellite-increment verdict from preregistered evidence.

**Files:**
- Create: `src/aicrops/analysis/incremental_value.py`
- Test: `tests/test_incremental_value.py`

**Output:** effect sizes and uncertainty for conventional versus conventional+indices at each horizon, overall/fold/year stability, and status `supports_increment`, `does_not_support_increment`, or `inconclusive`. The code cannot force a positive answer.

### Task 22: Answer Question 2 with stable pattern analysis

**Objective:** Characterize held-out predictive patterns only if model comparison is valid.

**Files:**
- Create: `src/aicrops/analysis/patterns.py`
- Modify: `src/aicrops/robustness.py`
- Test: `tests/test_pattern_analysis.py`

**Analyses:** held-out permutation importance, feature-family ablation, state exclusion, week/stage interaction, anomaly/change/persistence comparisons, fold/year stability, maps. Require exact held-out index alignment and one-factor changes.

### Task 23: Answer Question 3 with a horizon curve

**Objective:** Estimate when satellite incremental predictive value is largest.

**Files:**
- Create: `src/aicrops/analysis/horizons.py`
- Test: `tests/test_horizon_analysis.py`

**Output:** incremental effect and confidence interval at 1/3/5/10/20 trading days, peak/plateau classification only when uncertainty supports it, and mandatory non-causal wording.

### Task 24: Run robustness matrix

**Objective:** Test whether conclusions survive reasonable alternatives.

**Variants:** state exclusions, grid size, mask policy, weights, coverage threshold, weather/USDA inclusion, report windows, season window, feature families, model class, seeds, Yahoo snapshot sensitivity, and same-year CDL retrospective sensitivity.

**Acceptance:** Every variant changes exactly one declared factor; all configured runs, including null/adverse/failed ones, are retained.

### Task 25: Evaluate frozen embeddings only after indices

**Objective:** Determine whether locally generated frozen image embeddings add value beyond indices.

**Files:**
- Create: `src/aicrops/embeddings/pipeline.py`
- Modify: `src/aicrops/encoders.py`
- Test: `tests/test_embedding_pipeline.py`

Use a licensed frozen encoder, exact preprocessing, CPU fallback, checksum cache, and fold-fitted PCA. Do not fine-tune a large foundation model unless sample-size and baseline evidence justify a separately preregistered phase.

---

## Gate F — Paper and reproducibility

### Task 26: Produce data-quality reports

**Objective:** Audit coverage before interpretation.

**Files:**
- Create: `src/aicrops/reporting/data_quality.py`
- Test: `tests/test_data_quality_report.py`

**Outputs:** observations by source/year/state, missingness, scene/cloud/crop coverage, target counts, Yahoo gaps/drift, USDA completeness, weather completeness, join exclusions, and availability assumptions.

### Task 27: Generate publication figures

**Objective:** Deterministically generate the 12 planned figures from verified run IDs.

**Files:**
- Create: `src/aicrops/reporting/figures.py`
- Test: `tests/test_figures.py`

Figures: study area, data timeline, source coverage, satellite coverage, target distribution, folds, baseline metrics, satellite increment, uncertainty, horizon curve, geographic/pattern stability, robustness.

### Task 28: Generate publication tables

**Objective:** Deterministically generate the 12 planned tables.

**Files:**
- Create: `src/aicrops/reporting/tables.py`
- Test: `tests/test_tables.py`

Tables: sources, assumptions, sample counts, features, folds, baseline results, incremental results, uncertainty, state ablations, feature ablations, grid/mask sensitivity, limitations.

### Task 29: Write the manuscript skeleton and bind claims

**Objective:** Ensure every empirical sentence maps to verified artifacts.

**Files:**
- Create: `paper/manuscript.md`
- Create: `paper/references.bib`
- Create: `paper/CLAIMS.yaml`
- Create: `src/aicrops/reporting/claims.py`
- Test: `tests/test_claims.py`

**Sections:** abstract, introduction, related work, data/provenance, availability/leakage, geography/satellite methods, targets/models/folds, results by three questions, robustness, limitations, reproducibility, conclusion.

**Acceptance:** Paper generation fails if a claim references a missing/unverified run or if Yahoo is described as official/maturity-specific.

### Task 30: Final audit and clean replay

**Objective:** Prove reproducibility and publication readiness.

**Commands:**

```text
uv sync --extra dev --extra geo --extra modeling --extra viz --extra embeddings
uv run pytest -q
uv run ruff check src/aicrops tests --exclude tests/test_modules.py
uv run mypy src/aicrops
uv run python -m compileall -q src/aicrops tests
uv lock --check
git diff --check
uv run aicrops-research verify --run experiments/<main-run-id>
uv run aicrops-research paper --run experiments/<main-run-id>
```

**Audit:** secrets, ignored raw data, licenses/attribution, source checksums, config/preregistration hashes, final-test isolation, full run inventory, figure/table regeneration, unsupported wording, null-result reporting, and independent code/scientific review.

**Definition of done:** the locally cached data and sealed experiments regenerate every reported number, figure, table, and claim; the three questions receive evidence-based positive, null, or inconclusive answers; no result relies on fixtures, untracked manual edits, future information, or an unrecorded provider assumption.

---

## Full validation after every implementation task

```text
uv run pytest <targeted tests> -q
uv run ruff check <changed Python files>
uv run mypy <changed source files>
uv run pytest -q
uv run ruff check src/aicrops tests --exclude tests/test_modules.py
uv run mypy src/aicrops
uv run python -m compileall -q src/aicrops tests
uv lock --check
git diff --check
```

Network/hardware tests must be explicit markers. A source failure cannot be converted into an empty successful artifact.

## Storage, compute, and execution policy

- Keep raw/generated data local and Git-ignored.
- Compute aggregate Sentinel features in Earth Engine where possible rather than downloading full imagery.
- Require dry-run estimates and free-disk thresholds before every scale increase.
- Use bounded concurrency and resumable manifests.
- Classical CPU models are the required primary path; optional gradient boosting and frozen embeddings are secondary.
- No credentials are read, printed, committed, or written into run artifacts.
- No paper claim is guaranteed in advance; publication-quality includes a well-supported null result.

## User actions

No immediate action is required for Yahoo, Open-Meteo, or ESMIS. Earth Engine must remain authenticated locally when Task 10 begins. If Earth Engine authentication expires, renew it outside chat through the secure CLI workflow. Do not send keys or credentials.

## Execution order and phase states

1. **Engineering contract complete:** Tasks 1–25 code/tests/interfaces pass.
2. **Bounded integration verified:** staged real source and model smokes pass.
3. **Empirical research complete:** full data collected, design frozen, final-test runs sealed, uncertainty/robustness complete.
4. **Paper complete:** Tasks 26–30 regenerate all outputs and pass final audit.

No lower state is reported as a higher one.
