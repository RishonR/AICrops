# AICrops

[![Portable tests](https://github.com/RishonR/AICrops/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/RishonR/AICrops/actions/workflows/tests.yml)

AICrops studies whether satellite measurements of crop conditions improve forecasts of individual December CBOT corn futures contracts beyond market, weather, calendar, and USDA information.

**Research status · satellite measurement validation.** The conventional baseline replay reproduced 586 predictions from 24 models. The candidate satellite inputs are still being processed and verified. The primary forecast comparison has yet to run. The earlier continuous-futures proxy experiment used a different target and evaluation design.

## Research pipeline

```mermaid
flowchart LR
    A[US HLS and foreign MODIS] --> B[Crop masks, quality checks, and vegetation features]
    B --> C[Time-based forecast evaluation]
    D[Market, weather, calendar, and USDA baseline] --> C
    C --> E[Forecast accuracy, stable signals, and imagery lead time]
```

## Research questions

1. Do satellite features improve forecast accuracy on the same dates as the conventional baseline?
2. Which vegetation and moisture indices or anomaly features provide stable incremental information?
3. How far ahead of a forecast can we observe useful satellite information? Historical imagery alone leaves the exact time of market incorporation unidentified.

The primary hybrid design covers ten US states and 162 monitoring sites across 27 other countries. The 28 selected countries accounted for 91.1% of world maize production in the fixed 2012–2016 reference period. The study uses these weights to aggregate sampled measurements.

## Reproduce the software checks

Install Python 3.11, Git, and [uv](https://docs.astral.sh/uv/), then run the commands below.

```sh
git clone https://github.com/RishonR/AICrops.git
cd AICrops
uv sync --locked --extra dev --extra geo
uv run --no-sync python -m pytest '@tests/portable.txt'
uv run --no-sync python -m aicrops.sample_pipeline --config config/sample.yaml --fixtures tests/fixtures/sources --output runs/fixture-smoke
```

The demonstration uses small fixture inputs and writes a manifest. Use a new output directory for each run. The portable test profile runs in CI and requires no provider accounts or real-data archives. Historical integration tests in `tests/` also exercise locally sealed data and outputs. To replay those tests, supply their original inputs and verify their manifests first.

After the demo, open `runs/fixture-smoke/manifest.json` for the run record and `runs/fixture-smoke/metrics.json` for the fixture metrics.

## Tech stack

| Area | Tools |
|---|---|
| Data and forecasting | Python, pandas, NumPy, PyArrow, scikit-learn |
| Geospatial processing | Rasterio, PyProj, GeoPandas |
| Reproducibility | uv lockfile, pytest, GitHub Actions |

## Repository map

| Location | Contents |
|---|---|
| `src/aicrops/` | Data validation, satellite processing, feature construction, modeling, and evaluation |
| `scripts/` | Research entry points and verification utilities |
| `config/` and `configs/` | Sample configuration and versioned protocol records |
| `tests/` | Unit tests, fixtures, and data-dependent integration tests |
| [Study design](docs/STUDY_DESIGN.md) | Scope, quality thresholds, and analysis plan |
| [Statistical validity](docs/STATISTICAL_VALIDITY.md) | Prespecification, leakage checks, run integrity, and reporting limits |
| [Data and reproducibility](docs/REPRODUCIBILITY.md) | Data access, artifact policy, and source provenance |
| [Evidence snapshot](evidence/README.md) | Aggregate validation outcomes as of 19 December 2026 |

See [contributing guidance](CONTRIBUTING.md), [citation metadata](CITATION.cff), and the [MIT license](LICENSE).
