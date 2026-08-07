# How to run the AICrops model training and obtain paper data

## What is actually implemented

AICrops does not use a generic PyTorch image-training command. The current research system is a reproducible scikit-learn CPU pipeline that trains three nested experts:

- `financial_expert`: finance close, calendar terms, and leakage-safe financial dynamics;
- `agro_expert`: financial expert plus weather and USDA features;
- `satellite_expert`: agro expert plus Sentinel spectral indices, excluding satellite coverage diagnostics.

Each expert averages Ridge, Lasso, and Random Forest predictions. A nonnegative unit-sum stacker is fit only from prior out-of-fold development predictions. A separate decision module reports hypothetical long/flat/short cost sensitivities; it is not a tradable portfolio backtest.

## Prerequisites

Open PowerShell and run:

```powershell
Set-Location C:\Users\Agents\AICrops
uv sync --dev
$env:PYTHONPATH = $null
uv run python --version
```

Do not use the previously suggested `src/train_baseline.py`, `src/fusion_pipeline.py`, `data/raw/satellite/`, or `data/raw/futures/` commands unless those paths are verified separately. They are not the current AICrops research entry point.

## Run the complete expert-mixture training

The current runner is immutable and refuses to overwrite an existing run:

```powershell
Set-Location C:\Users\Agents\AICrops
$env:PYTHONPATH = $null
uv run python scripts/run_ensemble_research.py
```

The runner reads the verified parent panel from:

```text
experiments/final-exploratory-proxy-v8/data/audited_multihorizon_panel.csv
```

It also reads the weekly finance history from:

```text
data/datasets/research_proxy_weekly_2017_2025.csv
```

The completed current run is:

```text
experiments/exploratory-expert-mixture-v3/
```

It is a post-hoc exploratory extension. The 2024--2025 period was already opened in the parent study, so it must not be described as a new confirmatory holdout.

## Inspect the outputs needed for a paper

```powershell
$run = "experiments/exploratory-expert-mixture-v3"

Get-Content "$run\research_summary.json"
Import-Csv "$run\tables\forecast_metrics.csv" | Format-Table
Import-Csv "$run\tables\paired_uncertainty.csv" | Format-Table
Import-Csv "$run\tables\stacking_weights.csv" | Format-Table
Import-Csv "$run\tables\decision_sensitivity_metrics.csv" | Format-Table
Get-Content "$run\paper\MANUSCRIPT_EXTENSION.md"
Get-Content "$run\paper\paper_summary.json"
```

Important paper artifacts:

- `data/expert_mixture_panel.csv`: exact rows used by this extension;
- `tables/development_expert_predictions.csv`: development out-of-fold expert predictions;
- `tables/retrospective_expert_predictions.csv`: retrospective 2024--2025 predictions;
- `tables/forecast_metrics.csv`: RMSE/MAE/R2 by scope, horizon, and system;
- `tables/paired_uncertainty.csv`: season-aware paired moving-block uncertainty;
- `tables/stacking_weights.csv`: development-trained and final stack weights;
- `tables/decision_sensitivity_metrics.csv`: hypothetical cost sensitivity, not P&L;
- `paper/MANUSCRIPT_EXTENSION.md`: generated methods/results/limitations text;
- `paper/*.tex`: LaTeX-ready numeric tables;
- `paper/paper_summary.json`: machine-readable claims and headline results;
- `figures/*.png`: paper figures;
- `manifests/artifact_inventory.json`: checksum inventory;
- `manifests/reproducibility.json`: configuration, code, package, and Git provenance.

## Verify before using numbers in a paper

```powershell
Set-Location C:\Users\Agents\AICrops
$env:PYTHONPATH = $null
uv run python -c "from pathlib import Path; from aicrops.ensemble import verify_ensemble_run; print(verify_ensemble_run(Path('experiments/exploratory-expert-mixture-v3')))"
uv run pytest tests/test_ensemble.py -q
uv run ruff check src/aicrops/ensemble.py scripts/run_ensemble_research.py tests/test_ensemble.py
uv run mypy src/aicrops/ensemble.py scripts/run_ensemble_research.py --strict
```

Use only a run that passes verification. Never edit files inside an immutable run to change a result or narrative.

## How to make a new experiment

Do not rerun the same runner after `experiments/exploratory-expert-mixture-v3/` exists; it intentionally refuses to overwrite it. For a new research design:

1. Copy `scripts/run_ensemble_research.py` to a new versioned runner.
2. Change `RUN_ID` to a new unique ID.
3. Create a new versioned configuration under `config/`.
4. Change only the declared design factor.
5. Add or update regression tests before running it.
6. Run the focused tests, Ruff, strict mypy, and the new runner.
7. Verify the new immutable run and inspect its generated paper bundle.

Do not tune features, stack weights, thresholds, or narrative conclusions using the retrospective 2024--2025 results. A genuinely confirmatory future evaluation requires untouched future outcomes and a frozen design beforehand.

## What to report in the paper

Report development and retrospective results separately. Report the target as a Yahoo `ZC=F` provider-managed continuous proxy, not official CME settlement. Report RMSE/MAE and paired uncertainty first. Treat decision-cost results as overlapping opportunity sensitivities, not annualized return, Sharpe, drawdown, or executable profitability. The current run's generated manuscript extension contains the appropriate limitations.
