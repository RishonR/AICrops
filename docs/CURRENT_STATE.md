# Current State

**Updated:** 2026-07-18  
**Phase:** final exploratory research bundle trained, checksum-sealed, replay-verified, and documented.

## Authoritative result

```text
experiments/final-exploratory-proxy-v8/
status=completed_checksum_sealed
verified_artifacts=70
panel_rows=844
development_seasons=2017--2023
sealed_final_seasons=2024--2025
```

The run is immutable. `aicrops.final_validation.verify_final_run` verified every listed byte
size/SHA-256, inventory completeness, and development/final-season isolation. The runner now
writes to an isolated staging directory and atomically publishes only after sealing.

## Data collected

| Source | Requests/artifacts | Records | Location |
|---|---:|---:|---|
| Yahoo `ZC=F` | 9 | 1,542 daily closes | `data/raw/research_proxy/finance/` |
| Open-Meteo | 288 | 8,856 state-days | `data/raw/research_proxy/weather/` |
| USDA ESMIS | 189 | 756 state-report rows | `data/raw/research_proxy/crop_progress/` |
| Sentinel-2 | 36 state-seasons | weekly summaries | `data/features/sentinel_state_weekly/` |

The conventional cache audit verified 486 entries and 11,154 normalized records. The Sentinel
manifest reports zero collection failures and verifies all 36 state-season checksums.
The sealed v8 source manifest contains 1,013 repository-relative input identities; every current
path exists and matches its recorded SHA-256. Its reproducibility manifest anchors 48 executable
or frozen files and 135 analysis-package versions, with zero current code/input hash mismatches.

The final common-row panel contains 169 rows at 1, 3, 5, and 10 trading days and 168 rows at
20 trading days. One 2021 week per short/intermediate horizon was removed when satellite
staleness was correctly measured from observation week-end rather than assumed availability.

## Training completed

- Models: zero-return benchmark, scaled Ridge, scaled Lasso, Random Forest.
- Primary families saved: conventional controls, controls plus spectral indices, controls plus
  all satellite fields.
- Horizons: 1, 3, 5, 10, 20 observed trading days.
- Development held-out predictions: 12,600 rows.
- Terminal held-out predictions: 6,660 rows.
- Paired comparison rows: 75 development plus 75 terminal.
- Importance summaries: 110 rows.
- Importance/evaluation Random Forest baseline pairs: 50, with maximum RMSE difference below
  `2e-16`; the latest importance test period ends in 2023.
- State ablations: 20 rows.
- Random Forest: 300 trees, minimum leaf size 3, `n_jobs=-1`.
- Hardware: verified Intel i7-14700KF, 28 logical processors, 32 GiB RAM, RX 7800 XT.
- Backend: scikit-learn CPU. The RX 7800 XT was not used because Torch is CPU-only and the
  sample is too small to justify neural training.

## Scientific result

The primary estimand is conventional controls versus identical controls plus only NDVI, EVI,
NDWI, and red-edge NDVI.

- Development: zero primary improvements whose 95% interval is below zero; nine comparisons
  significantly worsen. Ridge/Lasso generally deteriorate. Random Forest is slightly favorable
  only at 20 days (`-0.83%`) and its interval crosses zero.
- Terminal 2024--2025: one favorable and two adverse intervals by the mechanical sign rule.
  The meaningful favorable estimate is 20-day Ridge (`-8.61%`, interval barely below zero);
  it conflicts with development Ridge deterioration. Tiny Lasso differences near numerical
  zero are not scientifically meaningful.
- Coverage diagnostics sometimes improve Random Forest, especially terminal 10/20-day results,
  but can encode acquisition/cloud mechanics and are not physiological evidence.
- Weather/USDA controls improve development Random Forest at five days (`-7.76%`, interval below
  zero), but linear models deteriorate and terminal evidence is mixed.

Conclusion: satellite indices do not reliably improve this exploratory futures-proxy forecast.
Longer-horizon index importance creates a 20-day hypothesis, but no stable integration horizon
is established.

## Quality gates

Verified:

```text
offline pytest: 124 passed, 1 explicit legacy skip, 3 network tests deselected
Ruff: passed
mypy: passed for 38 package modules and 3 validation/research scripts
compileall: passed
uv lock --check: passed
final artifact replay: 70 artifacts verified
source cache audit: 486 caches / 11,154 records verified
authenticated network pytest: 3 passed
```

Authenticated Earth Engine network tests initially returned a transient aggregation-quota 429
for a season-sized Iowa graph. Sentinel retrieval was hardened to four-week chunks for every
state. The failed sparse-season test and then the complete three-test network group passed.
Future network replays remain subject to provider availability and quota.

## Historical experiments

- `satellite-multihorizon-publication-v1`: superseded because stale USDA values crossed seasons.
- `satellite-multihorizon-publication-v2`: superseded because terminal seasons entered
  development analysis and coverage was not cleanly separated from the primary estimand.
- `final-exploratory-proxy-v1`: checksum-verified audit history, superseded because uncertainty
  used circular blocks and staleness was availability-based.
- `final-exploratory-proxy-v2`: superseded after independent review tightened importance identity, provenance sealing, and replay validation.
- `final-exploratory-proxy-v3`: superseded after closure review found external provenance replay remained fail-open.
- `final-exploratory-proxy-v4`: superseded after package-manager volatility exposed an over-strict environment identity.
- `final-exploratory-proxy-v5`: superseded after closure review required exact collection-derived source identity coverage.
- `final-exploratory-proxy-v6`: superseded after closure review required a live Git checkout and duplicate-free executable identities.
- `final-exploratory-proxy-v7`: superseded after closure review required collection scope independently anchored from mutable manifests.
- `final-exploratory-proxy-v8`: authoritative.

## Remaining external limitations

1. Yahoo `ZC=F` is unofficial, not CME settlement, and has no verified contract/roll identity.
2. Historical Yahoo, Open-Meteo, and Sentinel availability is retrospectively assumed.
3. Statewide Sentinel summaries replace the preregistered 20/25-km grid.
4. Local provider data cannot be redistributed until provider terms are reviewed.
5. Confirmatory publication requires official contract-specific settlements and new terminal
   data; these cannot be created from the current free proxy.

## USDA contract-panel extension (2026-07-27)

Authenticated USDA MARS historical report-file collection is implemented and live-verified.
`AMS_2851` supplies direct `Futures Settlements` curves from 2020-07-27 onward. The collected
ledger contains 9,415 identified contract-day rows, 1,345 dates, and 34 `ZC` maturities through
2025. Legacy 2018--2019 report files exist but do not contain the direct settlement-curve section;
they cannot be relabeled as contract-panel observations.

The first contract-specific panel contains 1,605 maturity/horizon rows over 107 weekly cutoffs,
with nearby, intermediate, and December-anchor roles and 1/3/5/10/20-trading-day same-contract
targets. A development-only exploratory run has started under
`experiments/usda-contract-exploratory-v1/`; 2024--2025 remain reserved. This extension is not a
confirmatory result: development currently spans only 2020--2023, source availability before late
2020 is absent, and the maturity policy uses a conservative delivery-month buffer rather than a
verified CME first-notice/last-trade calendar.

## Documentation

- result explanation: `docs/FINAL_RESULTS.md`;
- manuscript: `paper/MANUSCRIPT.md`;
- complete maintained file/folder map: `docs/REPOSITORY_GUIDE.md`;
- reproducibility: `docs/REPRODUCIBILITY.md`;
- raw/processed source map: `docs/DATA_SOURCES.md`;
- final run's own map: `experiments/final-exploratory-proxy-v8/ARTIFACT_GUIDE.md`.