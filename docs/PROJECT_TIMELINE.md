# AICrops Project Timeline

| Milestone | Hard deadline | Current status / actual completion | Current ETA | Variance | Buffer days remaining | Critical path / recovery |
|---|---:|---|---:|---:|---:|---|
| Protocol freeze complete | 2026-09-04 | Complete 2026-09-04 | Complete | 0 days | -88 | Freeze is complete; retain append-only amendments. |
| Phase 4B/data pipeline gate | 2026-09-06 | Active production; no protected-process intervention | 2026-12-27 (current telemetry) | +112 days | -88 | Phase 4B throughput/validated handcrafted inputs; investigate engineering recovery only. |
| Prithvi authority gate | 2026-09-07 | Global site/mask authority remains fail-closed | Blocked pending authority | N/A | -88 | Secondary only; freeze unit universe without touching Phase 4B. |
| Throughput/global viability | 2026-09-10 | Pending engineering-only review | TBD after material evidence | TBD | TBD | Recompute from telemetry, never predictive outcomes. |
| Hard data + scope freeze | 2026-09-13 | Pending | Fixed date | N/A | TBD | Declare achieved coverage; no new countries/features/models/products. |
| Final input QA | 2026-09-14 | Pending | Fixed date | N/A | TBD | Validate artifacts, matched panel, leakage/final gates. |
| Final model execution | 2026-09-15–18 | Pending | Fixed window | N/A | TBD | M0–M3 required; M4/M5 only if complete. |
| Inference/lag/robustness | 2026-09-19–21 | Pending | Fixed window | N/A | TBD | DM, paired intervals, Holm lags, bounded robustness. |
| Results freeze | 2026-09-22 | Pending | Fixed date | N/A | TBD | Seal numerical results and regenerate tables/figures. |
| Manuscript completion | 2026-09-23–24 | Pending | Fixed window | N/A | TBD | Results/discussion/limits/abstract/references. |
| Internal release candidate | 2026-09-25 | Pending | Fixed date | N/A | 5 target days | Full manuscript + frozen artifacts. |
| Reproduction/adversarial review | 2026-09-26–28 | Pending | Fixed window | N/A | TBD | Legitimate corrections only. |
| Final freeze | 2026-09-29 | Pending | Fixed date | N/A | 1 target day | Seal code/results/manuscript/supplements. |
| Preprint/submission | 2026-09-30 | Pending | Fixed date | N/A | 0 | Submission issues only. |

## Current schedule classification

**BEHIND.** The current estimate is based only on engineering telemetry in `AICrops-phase4b-fast/artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json`, not outcomes. At 2742.9046 hours from 2026-09-04T02:36:00Z, the implied Phase 4B ETA is 2026-12-27T08:36:00Z, 88 calendar days beyond the hard deadline. This is a major-blocker update, not a floating session estimate.

## Frozen recovery policy

When buffer drops below five days, cut optional scope before validity: visualizations, advanced SHAP, additional model families, unnecessary sweeps, extra robustness, 95% global sensitivity, optional trading strategy, and synthetic imagery first; incomplete Prithvi second. Never cut point-in-time controls, provenance, time-based OOS, M2-v-M3, DM, paired 95% interval, lag analysis, honest reporting, reproducibility, or final-holdout isolation.
