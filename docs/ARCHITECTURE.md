# Architecture

## Current versus target state
The audited repository is a flat prototype (`config.py`, `pipeline.py`, `src/*.py`) whose ingestion and embedding paths are mostly mocks or placeholders. Migration will preserve useful pure functions while introducing a package architecture incrementally; no broad rewrite is authorized by this document.

## Target module map
- `src/aicrops/config.py`: typed external configuration and validation.
- `src/aicrops/sources/`: typed source requests/artifacts, bounded retries, deterministic fixture cache adapter, and seven-domain fixture catalog.
- `src/aicrops/sample_pipeline.py`: explicitly fixture-only end-to-end smoke runner and module CLI; not the future research experiment runner.
- `src/aicrops/validation.py`: reusable artifact schema, checksum, timing, missingness, and source-lineage validation.
- `src/aicrops/satellite.py`: local band-index formulas, weekly composites, diagnostics, and fold-safe anomaly contract.
- `src/aicrops/ee_sample.py`: bounded authenticated Sentinel metadata adapter; no export or bulk-download behavior.
- `src/aicrops/logging_utils.py`: one configurable logging entry point.
- `src/aicrops/provenance.py`, `validation.py`: manifests, checksums, contracts, and domain exceptions.
- `geo/`: boundaries, grids, annual/historical crop masks, weighting.
- `satellite/`: Earth Engine client, Sentinel collection/masks/composites, indices, exports.
- `weather/`, `agriculture/`, `finance/`: replaceable source adapters and availability rules.
- `features/`: feature groups and fold-safe anomalies.
- `embeddings/`: `Encoder` abstraction and optional implementations.
- `datasets/`: alignment ledger, targets, assembly, leakage guards.
- `models/`: baseline factories and training-only preprocessing.
- `evaluation/`: temporal folds, metrics, uncertainty, forecast comparisons.
- `explainability/`, `experiments/`: traceable analyses and run orchestration.
- `scripts/` or CLI: sample acquisition, experiment execution, figures, and tables.

## Data flow
`validated config -> source adapters -> immutable raw artifacts -> contracts -> validated artifacts -> processed domain tables -> feature/target tables with availability ledger -> temporal folds -> fitted pipelines -> predictions/metrics -> figures/tables`.

## Public interfaces
- `load_config(path) -> ProjectConfig`
- `DataSource.fetch(request) -> Artifact`
- `validate_artifact(artifact, contract) -> ValidationReport`
- `Encoder.encode(batch) -> ndarray`
- `build_dataset(features, targets, availability_policy) -> DatasetArtifact`
- `make_temporal_folds(index, policy) -> list[Fold]`
- `run_experiment(config) -> ExperimentResult`

Implemented and tested now: `load_config`, fixture-backed bounded source fetches, and `run_fixture_sample`. All remaining interfaces are design targets; legacy prototype modules do not provide them.

## Configuration flow
Versioned YAML config (`default`, `sample`, experiment overlays) is loaded once, type-validated, resolved relative to repository root, and copied into each run. Secrets are supplied through authenticated tools/environment and never serialized. No module imports configuration via wildcard in the target architecture.

## Artifact locations
- `data/raw`, `data/validated`, `data/processed`, `data/features`, `data/datasets`, `data/metadata`
- optional `data/embeddings/<encoder>/<version>`
- `experiments/<unique-run-id>/` for config, environment, manifest, folds, predictions, metrics, logs, figures, and tables
- `outputs/figures`, `outputs/tables`, `outputs/reports` for publication products generated from run artifacts

Large/generated artifacts remain ignored; small test fixtures are versioned. The fixture sample runner refuses nonempty output directories to avoid silent overwrites.

## Provenance strategy
Every artifact records source/provider/version, retrieval and realistic-availability times, parameters/config hash, source IDs, code commit and dirty status, schema version, row counts/missingness, and checksum where practical. Dataset rows retain keys to source manifests. Runs never silently overwrite prior results.

## Dependency boundaries
Core configuration, validation, datasets, classical models, and tests must import without Earth Engine or Transformers. Earth Engine/geospatial, visualization, and frozen-encoder stacks are optional groups. Adapter failures are explicit and cannot become empty valid-looking data.

## Encoder abstraction
Encoders expose metadata and `encode(batch)`. Model-specific preprocessing stays inside implementations. Cached embeddings bind encoder/version, preprocessing version, imagery IDs, shape/dimension, precision, and checksum. Backend selection is capability-based with CPU fallback where supported; no CUDA assumption.

## Experiment runner
The runner validates config and data manifests, creates a unique run directory, records environment/Git state, builds deterministic folds, fits all preprocessing only on training data, saves fold predictions and metrics, and marks failures without publishing partial output as successful.
