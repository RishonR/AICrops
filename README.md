# AICrops

AICrops is a reproducible exploratory study of whether crop-condition information from
Sentinel-2 improves forecasts of a free Corn-futures proxy beyond financial, calendar,
weather, and USDA controls.

> **Scientific boundary:** the target is Yahoo Finance `ZC=F`, a provider-managed continuous
> close proxy. It is not official CME settlement data; individual contract identity, maturity,
> and roll policy are unavailable. Results are exploratory and are not trading claims.

## Completed empirical scope

- Seasons: 2017--2025.
- States: Iowa, Illinois, Nebraska, and Minnesota.
- Cutoffs: Friday-ending weekly information sets.
- Horizons: 1, 3, 5, 10, and 20 observed trading days.
- Sources: 1,542 Yahoo observations, 8,856 Open-Meteo state-days, 756 ESMIS
  state-report observations, and 36 Sentinel state-season feature artifacts.
- Models: zero-return, train-scaled Ridge, train-scaled Lasso, and 300-tree Random Forest.
- Development evaluation: 2017--2023 expanding walk-forward folds.
- Sealed terminal evaluation: 2024--2025 only.
- Primary comparison: conventional controls versus identical controls plus NDVI, EVI,
  NDWI, and red-edge NDVI. Coverage/acquisition fields are separate sensitivities.

## Authoritative outputs

The latest completed run is written to:

```text
experiments/final-exploratory-proxy-v8/
```

Important outputs:

```text
data/audited_multihorizon_panel.csv
data/control_dataset.csv
data/satellite_weather_usda_dataset.csv
tables/development_walk_forward_predictions.csv
tables/development_paired_comparisons.csv
tables/final_2024_2025_predictions.csv
tables/final_2024_2025_paired_comparisons.csv
tables/permutation_importance_raw.csv
tables/permutation_importance_summary.csv
tables/state_ablation.csv
models/
figures/
manifests/artifact_inventory.json
research_summary.json
ARTIFACT_GUIDE.md
```

Every run artifact except the inventory files themselves is recorded by relative path, byte
size, and SHA-256. V3 additionally seals executable code, the lock/environment, the input panel,
and every conventional/Sentinel source artifact while using the evaluated Random Forest
realization for importance. Earlier final runs are retained as audit history.
Earlier `satellite-multihorizon-publication-v1` and `-v2` runs are superseded.

## Reproduce

Use the locked `uv` environment from the repository root:

```bash
env -u PYTHONPATH uv sync --extra dev
env -u PYTHONPATH uv run python scripts/run_final_research.py
```

The final runner refuses to overwrite an existing run directory. To verify a sealed run:

```bash
env -u PYTHONPATH uv run python -c "from pathlib import Path; from aicrops.final_validation import verify_final_run; print(verify_final_run(Path('experiments/final-exploratory-proxy-v8'), final_seasons=(2024, 2025)))"
```

Validate conventional provider caches:

```bash
env -u PYTHONPATH uv run python scripts/audit_source_caches.py
```

Run quality gates:

```bash
env -u PYTHONPATH uv run pytest -m "not network" -q
env -u PYTHONPATH uv run ruff check src/aicrops tests scripts --exclude tests/test_modules.py
env -u PYTHONPATH uv run mypy src/aicrops scripts/run_final_research.py
env -u PYTHONPATH uv run python -m compileall -q src/aicrops tests scripts
uv lock --check
git diff --check
```

## Hardware

Training was executed locally on the Intel i7-14700KF using all 28 logical processors for
Random Forest. The installed Torch build is CPU-only, so the AMD RX 7800 XT was not used or
misrepresented as active. Given the small weekly sample, classical regularized/nonlinear
tabular models are more defensible than neural fine-tuning.

## Autonomous local training replay

The audited multimodal panel can train fresh reusable Ridge, Lasso, and Random Forest models
for the conventional-control, controls-plus-satellite-indices, and full-satellite feature
families. The runner uses all logical CPU processors by default, reloads every serialized model,
checks finite predictions, writes SHA-256 model identities, and publishes its run atomically:

```bash
env -u PYTHONPATH uv run python scripts/run_local_training.py --estimators 1000 --jobs -1
```

On this Windows workstation the RX 7800 XT is not used by these scikit-learn tabular models;
the i7-14700KF is the appropriate backend. These replay models do not create new out-of-sample
evidence. Final scientific conclusions still require the preregistered individual-contract
target panel and a new sealed evaluation rather than the current continuous Yahoo proxy.

## Repository map

- `src/aicrops/`: authoritative typed package.
- `scripts/`: collection integrity and final research runners.
- `config/research_proxy.yaml`: frozen exploratory design.
- `docs/PREREGISTRATION.json`: canonical preregistration identity.
- `data/`: ignored local raw, feature, processed, and metadata artifacts.
- `experiments/`: immutable local predictions, models, metrics, figures, and manifests.
- `tests/`: deterministic contracts, leakage regressions, source parsers, and model tests.
- `docs/REPOSITORY_GUIDE.md`: file-by-file and folder-by-folder explanation.
- `docs/DATA_SOURCES.md`: provider status, availability assumptions, and licensing caveats.
- `docs/FINAL_RESULTS.md`: direct interpretation of the final tables.
- `docs/REPRODUCIBILITY.md`: environment and replay instructions.

Legacy root modules remain only for provenance and are not the authoritative research path.

## Data and licensing

Raw provider responses, Earth Engine-derived files, and generated model outputs remain local
and ignored by Git. Review Yahoo, Open-Meteo, USDA, and Earth Engine redistribution terms
before publishing data artifacts. This repository currently contains no software or data
redistribution license; provider data are not relicensed by this project.