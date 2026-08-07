# Reproducibility

## Authoritative workflow

`pyproject.toml` and `uv.lock` define the environment. Always invoke project commands through
`uv`; do not use the globally mismatched `python`, `python3`, or `pip` executables.

```bash
env -u PYTHONPATH uv sync --extra dev
env -u PYTHONPATH uv run python scripts/run_final_research.py
```

The final runner writes through a hidden staging directory, verifies and seals every output,
then atomically renames the staging directory to:

```text
experiments/final-exploratory-proxy-v8/
```

It refuses to overwrite either a completed run or an unresolved staging directory.

## Frozen identities

```text
config/research_proxy.yaml
config_sha256=585ab7b1ee8744e15e04da33d6f804a75238f5361b765e39045c6fa6a7b0eefd

docs/PREREGISTRATION.json
preregistration_sha256=acd03b16f1d06a0d9a6bd93c11af9c56475eca5d1e7c2fe9e7080204ffeea9a5

collection_plan_sha256=32a29a06dbceda480b50eee154d5877f4667ee4dea641aadef04cb9b9a05fe42
```

The statewide Sentinel aggregation is a documented exploratory amendment: the configured
20/25-km grid was not executed. The prior-year CDL mask, four states, seasons, cutoffs,
horizons, final seasons, and primary controls-plus-indices estimand remain explicit.

## Inputs and integrity

Conventional cache integrity is verified with:

```bash
env -u PYTHONPATH uv run python scripts/audit_source_caches.py
```

The verified report is:

```text
data/metadata/research_proxy_source_cache_integrity.json
```

It checks 486 provider cache entries and 11,154 normalized records. The final source manifest
also seals every provider payload and metadata file, the processed input panel, and all 36
Sentinel state-season files with repository-relative paths. Sentinel integrity is checked
against all 36 state-season SHA-256 entries in
`data/metadata/research_proxy_sentinel_collection.json` before training begins.

## Timing and split policy

- Friday-ending feature cutoffs.
- Targets begin strictly after each cutoff.
- Targets cannot bridge long off-season market gaps.
- USDA observations expire after 14 days and cannot cross crop seasons.
- Sentinel availability is conservatively assigned after observation week-end.
- Sentinel staleness is measured from observation end, not assumed availability.
- Development seasons: 2017--2023 only.
- Sealed terminal seasons: 2024--2025 only.
- Linear scaling is fitted inside each training fold.
- Overlapping-horizon folds use an embargo based on target end times.

## Models and randomness

The run uses seed `1729` and trains:

- zero-return benchmark;
- StandardScaler + Ridge;
- StandardScaler + Lasso;
- Random Forest with 300 trees, minimum leaf size 3, and `n_jobs=-1`.

Permutation importance refits the identical fold-specific Random Forest specification with the
same model seed as forecast evaluation; only test-column permutations use the diagnostic RNG.
Paired uncertainty uses 5,000 non-circular moving-block bootstrap repetitions; block starts
are constrained within crop seasons.

## Hardware record

The run manifest records:

- Intel Core i7-14700KF;
- 28 logical processors used by parallel Random Forest fitting;
- approximately 32 GiB RAM;
- AMD Radeon RX 7800 XT;
- CPU-only Torch with no CUDA-visible device.

The GPU is not used. This is intentional: the installed backend cannot use CUDA/HIP and the
small weekly tabular sample does not justify neural fine-tuning.

## Verify a completed run

```bash
env -u PYTHONPATH uv run python -c "from pathlib import Path; from aicrops.final_validation import verify_final_run; print(verify_final_run(Path('experiments/final-exploratory-proxy-v8'), final_seasons=(2024, 2025)))"
```

The verifier requires:

- every listed artifact to exist;
- exact byte size and SHA-256 agreement;
- no unexpected unlisted run files;
- no 2024/2025 observations in development predictions;
- final observations strictly after all development observations;
- exact controls/indices paired keys and targets;
- metric/prediction row-count agreement;
- development-only importance fold dates;
- source, executable-code, config, lock, Git-state, and package-environment manifests.

`config/source_scope.json` independently freezes all expected Sentinel state-season identities,
finance and weather request cache keys, and USDA ESMIS report identities. Collection manifests and
the final source manifest must exactly match that scope; upstream omissions fail verification.

Strict verification must run inside a live Git checkout so the recorded commit, dirty flag, and
dirty path sequence can be replayed. Archive-only verification is intentionally not accepted.

The package environment is exact for analysis/runtime distributions. Volatile environment-manager
tools (`pip`, `setuptools`, and `wheel`) are deliberately excluded because `uv run` may add or
remove them without changing the locked scientific environment.

## Quality gates

```bash
env -u PYTHONPATH uv run pytest -m "not network" -q
env -u PYTHONPATH uv run pytest -m network -q
env -u PYTHONPATH uv run ruff check src/aicrops tests scripts --exclude tests/test_modules.py
env -u PYTHONPATH uv run mypy src/aicrops scripts/run_final_research.py
env -u PYTHONPATH uv run python -m compileall -q src/aicrops tests scripts
uv lock --check
git diff --check
```

Network tests require an already authenticated provider environment and must never initiate
authentication or expose credentials. The quarantined `tests/test_modules.py` describes the
obsolete flat prototype and is an explicit skip, not successful research validation.

## Credentials and publication

`.env`, Earth Engine credentials, provider tokens, and account files remain local and ignored.
No secret is stored in a run artifact. Raw Yahoo/Open-Meteo/ESMIS responses, Earth Engine
derivatives, and fitted models remain local until provider terms and redistribution permissions
are reviewed. Yahoo `ZC=F` must always retain its unofficial, non-settlement, unverified-roll
provenance in any paper or derivative result.