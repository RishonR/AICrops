# AICrops Repository Guide

This document explains every maintained project area and every research-facing source file. Generated provider data and model artifacts are enumerated individually, with byte sizes and SHA-256 checksums, in the final run's `manifests/artifact_inventory.csv` and `manifests/source_manifests.json`.

## Top-level files and folders

| Path | Purpose and status |
|---|---|
| `README.md` | Primary project entry point: scope, verified workflow, commands, findings, and limitations. |
| `pyproject.toml` | Authoritative Python package metadata, dependency groups, and pytest/Ruff/mypy configuration. |
| `uv.lock` | Exact dependency lock used by `uv`; enables reproducible environment creation. |
| `.env.example` | Non-secret provider-variable template. Actual secrets must remain in ignored local environment state. |
| `.gitignore` | Excludes credentials, environments, provider data, experiments, models, and caches. |
| `config.py` | CPU-safe compatibility configuration for the original prototype. New research code uses `src/aicrops/config.py` and YAML. |
| `pipeline.py` | Original prototype pipeline. It is retained for provenance but is not the validated research entry point. |
| `requirements.txt` | Legacy dependency list. `pyproject.toml` plus `uv.lock` are authoritative. |
| `validate_structure.py` | Legacy structure/import checker; not the final scientific validation command. |
| `config/` | Versioned, non-secret YAML research and smoke configurations. |
| `src/aicrops/` | Authoritative typed Python package. |
| `scripts/` | Executable research runners. |
| `tests/` | Offline/unit contracts plus explicitly marked network/hardware tests. |
| `tests/fixtures/` | Small versioned synthetic records used only for adapter and pipeline tests. |
| `data/` | Local source caches, processed panels, satellite features, and metadata. Provider artifacts are ignored by Git. |
| `experiments/` | Immutable local experiment runs, predictions, models, tables, figures, logs, and checksums. |
| `docs/` | Design, provenance, reproducibility, data, testing, and result documentation. |
| `paper/` | Publication-oriented manuscript and result synopsis generated from the sealed run. |
| `.hermes/` | Agent execution plans; not model input or empirical evidence. |
| `.venv/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `__pycache__/` | Generated local environment/tool caches; not research artifacts. |

## Configuration files

| Path | Meaning |
|---|---|
| `config/default.yaml` | General four-state project defaults. |
| `config/sample.yaml` | Fixture-only smoke-run configuration. |
| `config/research_proxy.yaml` | Frozen 2017–2025 exploratory Yahoo-proxy design: four states, five horizons, prior-year mask policy, and 2024–2025 final seasons. |
| `docs/PREREGISTRATION.json` | Canonical preregistration bound to the frozen config checksum. |

## Authoritative package modules

### Configuration, provenance, and safety

| Module | Responsibility |
|---|---|
| `src/aicrops/__init__.py` | Side-effect-free package identity. |
| `src/aicrops/config.py` | Typed general configuration loader and invariant validation. |
| `src/aicrops/research_config.py` | Typed loader and SHA-256 identity for the frozen research-proxy design. |
| `src/aicrops/preregistration.py` | Creates/verifies canonical preregistration identities. |
| `src/aicrops/environment.py` | Allowlisted local provider-variable loader that never logs secret values. |
| `src/aicrops/experiments.py` | Immutable experiment initialization, finalization, secret scanning, checksums, and replay verification. |
| `src/aicrops/validation.py` | Fixture-run schema, timing, lineage, missingness, and checksum validation. |
| `src/aicrops/availability.py` | Observation/publication/availability records and first-release cutoff filtering. |
| `src/aicrops/leakage.py` | Hard feature/target timing checks and embargoed chronological holdouts. |
| `src/aicrops/publication.py` | Final-season isolation and frozen feature-family definitions. |
| `src/aicrops/final_validation.py` | Verifies complete final-run inventories, SHA-256 checksums, and sealed-season isolation. |
| `src/aicrops/source_integrity.py` | Validates versioned provider-cache record envelopes and cross-platform canonical JSON checksums. |

### Data acquisition and construction

| Module | Responsibility |
|---|---|
| `src/aicrops/research_collection.py` | Deterministic multi-year Yahoo, Open-Meteo, and ESMIS collection planning. |
| `src/aicrops/geo/__init__.py` | Four-state/FIPS registry, 20/25-km design contracts, prior-year mask policy, and weighted aggregation validation. |
| `src/aicrops/ee_sample.py` | Bounded Earth Engine metadata smoke interface. |
| `src/aicrops/sentinel_features.py` | Real weekly state-season Sentinel-2 indices using prior-year CDL Corn masks, cloud/snow handling, chunking, and Earth Engine resource safeguards. |
| `src/aicrops/satellite.py` | Local index formulas, weekly composites, diagnostics, and fold-safe anomaly helper. |
| `src/aicrops/aligned_panel.py` | Friday conventional panel with source availability, 14-day USDA staleness limit, and post-cutoff target timing. |
| `src/aicrops/multi_horizon.py` | Exact 1/3/5/10/20 observed-trading-day targets with seasonal-gap rejection. |
| `src/aicrops/satellite_panel.py` | Conservative satellite availability alignment and equal-weight four-state aggregation. |
| `src/aicrops/phenology.py` | Provenance-bearing growth-stage interactions, strict historical lags, and USDA release-window exclusions. |

### Source adapters

| Module | Responsibility |
|---|---|
| `src/aicrops/sources/__init__.py` | Public source-adapter exports. |
| `src/aicrops/sources/base.py` | Typed requests/artifacts, deterministic cache identities, and bounded retries. |
| `src/aicrops/sources/catalog.py` | Fixture adapter catalog for all source domains. |
| `src/aicrops/sources/fixtures.py` | Offline, versioned fixture adapter; never scientific data. |
| `src/aicrops/sources/yahoo_finance.py` | Bounded Yahoo chart adapter for unofficial `ZC=F` daily closes with strict proxy provenance. |
| `src/aicrops/sources/open_meteo.py` | Bounded Open-Meteo daily temperature/precipitation adapter. |
| `src/aicrops/sources/esmis_crop_progress.py` | Keyless parser/cache for dated USDA ESMIS Corn-condition releases. |
| `src/aicrops/sources/nass.py` | Optional NASS Quick Stats adapter; provider-latest histories are not treated as first releases. |
| `src/aicrops/sources/stooq.py` | Rejected/secondary unofficial finance-adapter candidate retained with explicit provenance. |

### Modeling and scientific evaluation

| Module | Responsibility |
|---|---|
| `src/aicrops/baselines.py` | Zero-return, scaled Ridge, scaled Lasso, and parallel Random Forest training/evaluation plus reusable fitted estimators. |
| `src/aicrops/walk_forward.py` | Identical-row expanding-window evaluation across feature sets. |
| `src/aicrops/uncertainty.py` | Paired non-circular moving-block bootstrap intervals whose blocks cannot cross season boundaries. |
| `src/aicrops/importance.py` | Test-only walk-forward Random Forest permutation importance. |
| `src/aicrops/research_results.py` | Paired control-versus-augmented summaries for arbitrary named feature families. |
| `src/aicrops/robustness.py` | Generic permutation, one-factor ablation, and lineage-comparability contracts. |
| `src/aicrops/encoders.py` | Optional lazy frozen vision-encoder interface; not used in final tabular training because no leakage-safe image-patch corpus justifies it. |
| `src/aicrops/sample_pipeline.py` | Executable fixture-only end-to-end smoke pipeline; its outputs are non-scientific. |

## Executable scripts

| Script | Meaning |
|---|---|
| `scripts/run_final_research.py` | Authoritative immutable final runner. It verifies source checksums, seals 2024–2025, trains all feature families, saves held-out predictions and reusable models, runs paired uncertainty/importance/state ablations, and seals every artifact. |
| `scripts/audit_source_caches.py` | Verifies all 486 conventional provider caches, 11,154 normalized records, collection totals, and payload checksums. |
| `scripts/build_project_inventory.py` | Expands the sealed run inventory with CSV row counts and schemas for human and machine inspection. |
| `scripts/run_publication_analysis.py` | Compatibility entry point redirected to the authoritative final runner; its previous implementation and publication-v1/v2 outputs are superseded. |

## Tests

Each `tests/test_<module>.py` targets the corresponding package module. Important groups:

- source and cache integrity: `test_source_*`, `test_yahoo_finance.py`, `test_open_meteo.py`, `test_esmis_crop_progress.py`, `test_nass.py`, `test_stooq.py`;
- timing and dataset safety: `test_availability.py`, `test_leakage.py`, `test_aligned_panel.py`, `test_multi_horizon.py`, `test_satellite_panel.py`;
- satellite processing: `test_satellite.py`, `test_sentinel_features.py`, `test_geography.py`;
- training and inference: `test_baselines.py`, `test_walk_forward.py`, `test_uncertainty.py`, `test_importance.py`, `test_research_results.py`, `test_publication.py`, `test_robustness.py`;
- reproducibility: `test_experiments.py`, `test_validation.py`, `test_preregistration.py`, `test_research_config.py`;
- optional functionality: `test_encoders.py`, `test_phenology.py`, plus explicitly marked network/hardware tests;
- `test_modules.py` covers the obsolete prototype and is explicitly skipped rather than counted as validated research code.

## Local data tree

| Path | Contents |
|---|---|
| `data/raw/research_proxy/finance/` | Nine bounded Yahoo season caches totaling 1,542 daily observations. |
| `data/raw/research_proxy/weather/` | 288 Open-Meteo request caches totaling 8,856 state-day observations. |
| `data/raw/research_proxy/crop_progress/` | 189 dated ESMIS report caches totaling 756 state-report observations. |
| `data/features/sentinel_state_weekly/` | 36 state-season Sentinel CSVs: four states × 2017–2025. |
| `data/datasets/research_proxy_weekly_2017_2025.csv` | Initial conventional weekly panel; stale USDA rows are filtered by the final runner. |
| `data/datasets/research_proxy_multihorizon_2017_2025.csv` | Initial five-horizon target expansion; final audited common rows are saved in the final run. |
| `data/metadata/` | Collection, panel, coverage, and Sentinel checksum manifests. |

Raw provider data is local and ignored by Git pending provider/licensing review. Do not redistribute it automatically.

## Final experiment tree

`experiments/final-exploratory-proxy-v8/` is the authoritative completed run. V7 is superseded after closure review required collection scope to be anchored independently of mutable upstream manifests. V6 is superseded after closure review required a live Git checkout and duplicate-free executable identities. V5 is superseded after closure review required exact collection-derived source identity coverage. V4 is superseded after package-manager volatility exposed an over-strict environment identity. V3 is superseded after closure review required fail-closed external provenance replay. V2 is superseded after independent review tightened model-identical importance and provenance sealing. V1 remains checksum-verified audit history but used circular bootstrap blocks and measured satellite staleness from assumed availability:

- `data/`: audited panel and side-by-side control/enriched datasets;
- `tables/`: coverage, predictions, metrics, paired intervals, importance, and ablations;
- `models/`: fitted model files arranged by horizon and feature family;
- `figures/`: horizon-value and importance plots;
- `manifests/`: hardware, model, source, and complete SHA-256 inventories;
- `logs/`: run status;
- `research_summary.json`: machine-readable scientific status and headline counts;
- `ARTIFACT_GUIDE.md`: concise explanation of run contents.

Repository-level publication outputs are:

- `docs/FINAL_RESULTS.md`: plain-language interpretation and direct answers to all three questions;
- `docs/INDEPENDENT_REVIEW.md`: independent findings, verified invariants, and the v3 repair map;
- `docs/FINAL_ARTIFACT_INVENTORY.json` / `.csv`: 70 paths with sizes, hashes, row counts, and schemas;
- `paper/MANUSCRIPT.md`: publication-style manuscript draft.

## Legacy prototype files

The original flat files under `src/` (outside `src/aicrops/`) and `pipeline.py` contain mock or obsolete interfaces. They remain only to preserve the repository's starting history. They are excluded from research claims and from the authoritative execution path.
