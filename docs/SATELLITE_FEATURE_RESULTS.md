# Post-Hoc Satellite Feature-Engineering Results

## Authoritative run

`experiments/posthoc-satellite-features-v4/` is the authoritative immutable, checksum-sealed output of
`scripts/run_satellite_feature_research_v4.py` under
`config/satellite_feature_research_v4.yaml`. It verifies 19 artifacts.

This study is explicitly post-hoc exploratory. The 2024–2025 outcomes were opened before the
feature contract was designed, so they are retrospective rather than a fresh confirmatory holdout.
The target remains Yahoo `ZC=F`, an unofficial provider-managed continuous proxy rather than
official CME settlement or an executable individual-contract return.

## What changed

The study derived 35 cutoff-safe engineered features from the 36 prior-year-CDL-masked Sentinel
state-season files:

- 1-, 2-, and 4-week spectral changes with exact weekly continuity;
- within-state/season-week anomalies against strictly earlier seasons;
- four-state population standard deviation, minimum, and maximum;
- NDWI anomaly × temperature;
- two-week NDWI change × precipitation;
- NDVI anomaly × USDA crop condition.

The exact common panel contains 620 horizon-specific rows over 2019–2025. It excludes 224 rows
without two prior seasons and complete lag history. Development is 2019–2023; 2024–2025 is an
already-opened retrospective period. Every augmentation is paired against identical conventional
finance/calendar/weather/USDA rows, targets, folds, seeds, and model budgets.

## Main result

Adding all 35 engineered features did not improve generalization:

- development: 3 of 15 model/horizon point estimates improved and 12 worsened;
- retrospective 2024–2025: 1 of 15 improved and 14 worsened;
- no development all-engineered interval was wholly below zero;
- only 1 of 15 model/horizon combinations improved in the same direction in both periods.

The high-dimensional combined feature family therefore overfit or diluted the small sample rather
than revealing stable incremental satellite value.

## Component ablations

| Feature family | Development improvements | Development intervals below zero | Retrospective improvements | Retrospective intervals below zero | Same-direction improvements |
|---|---:|---:|---:|---:|---:|
| Existing spectral levels | 3/15 | 0 | 9/15 | 0 | 3/15 |
| Past-only changes | 3/15 | 0 | 5/15 | 1 | 2/15 |
| Prior-season anomalies | 3/15 | 0 | 8/15 | 0 | 2/15 |
| State dispersion | 3/15 | 0 | 1/15 | 0 | 0/15 |
| Agronomic interactions | 4/15 | 0 | 7/15 | 1 | 3/15 |
| All engineered features | 3/15 | 0 | 1/15 | 0 | 1/15 |

No engineered family achieved a development paired interval wholly below zero. An isolated
retrospective interval below zero cannot establish a reproducible gain because the period was
already opened and its favorable pattern was not supported by development evidence.

## Predictive patterns

Development-only Random Forest permutation diagnostics identify conditional signals, not causal
effects. The most positive engineered diagnostics varied by horizon:

- 1 day: two-week EVI and NDWI changes;
- 3–5 days: EVI anomaly and worst-state anomaly terms;
- 10 days: two-week red-edge change, NDWI-change × precipitation, and NDWI state dispersion;
- 20 days: one-week NDVI change and EVI/state-dispersion terms.

These rankings are unstable across horizons and do not translate into consistent paired forecast
improvement. They are suitable as hypotheses for a future frozen study, not as evidence that a
specific physiological mechanism caused Corn-futures returns.

## Answers to the core questions

1. **Does satellite data improve prediction?** Not reliably in this dataset. The richer feature
   engineering did not repair the lack of stable incremental out-of-sample value.
2. **How long does incorporation take?** No market-integration lag is identified. Longer-horizon
   diagnostic signals remain hypothesis-generating only.
3. **What patterns helped?** Spectral changes, anomalies, and weather interactions sometimes carried
   model-specific predictive information, but no pattern consistently outperformed conventional
   controls across development and retrospective periods.

## Reproduction

```powershell
Set-Location C:\Users\Agents\AICrops
$env:PYTHONPATH = $null
uv run --with 'matplotlib>=3.9,<4' python scripts/run_satellite_feature_research_v4.py
```

The runner is immutable and will refuse to overwrite an existing run ID. To replay integrity:

```powershell
uv run python -c "from pathlib import Path; from aicrops.ensemble import verify_ensemble_run; print(verify_ensemble_run(Path('experiments/posthoc-satellite-features-v4')))"
```
