# Independent Review and Resolution

**Review date:** 2026-07-18  
**Scope:** final scientific isolation, pairing, uncertainty, source integrity, replay validation,
interpretation, and publication documentation.

## Independent verdict

The independent reviewer found **no remaining scientific blocker** in the v2 evidence: season
isolation, exact pairing, spectral-versus-coverage separation, non-circular season-aware
bootstrap uncertainty, observation-end timing, artifact checksums, and the null/inconclusive
headline conclusion all matched the saved tables.

The reviewer identified three major reproducibility/interpretation hardening items and two minor
portability/documentation items. They were resolved in authoritative v3 rather than changing the
scientific estimand or terminal evidence.

## Findings and resolutions

| Severity | Finding | Resolution |
|---|---|---|
| Major | Permutation importance used a fold-varying Random Forest seed rather than the evaluated model seed. | Importance now uses the identical model seed/specification for every matching evaluation fold. A regression test requires baseline RMSE equality and raw importance rows record test start/end cutoffs. |
| Major | The sealed output did not anchor every upstream file, executable code, lock/environment, or input panel. | V3 seals every conventional payload and metadata file, every Sentinel state-season file, the processed input panel, frozen config, preregistration, Python package code, analysis scripts, `pyproject.toml`, `uv.lock`, Git commit/dirty paths, and the complete installed package-version environment. |
| Major | Replay validation accepted a subset of final seasons and did not verify paired targets, metric coverage, or importance seasons. | Validation now requires exact 2024/2025 equality, exact paired keys/targets, metric/prediction row-count agreement, development-only importance dates, source identities, and reproducibility identities. |
| Minor | README named a nonexistent singular permutation-importance table. | README now names the raw and summary tables exactly. |
| Minor | Sentinel source provenance used machine-specific absolute paths. | V3 writes repository-relative source paths and rejects absolute or escaping paths during replay validation. |

## Scientific invariants independently confirmed

- Development evaluation excludes 2024--2025 and shares no horizon/cutoff key with terminal data.
- Every primary control/indices comparison uses identical rows and targets.
- Coverage/acquisition variables are absent from the primary spectral-index estimand.
- Bootstrap blocks are paired, non-circular, and constrained within crop seasons.
- Sentinel observation-end ages do not exceed the 21-day policy.
- Recomputed point metrics match saved tables to floating-point precision.
- The final primary table contains one interval favoring indices and two favoring controls; the
  overall result remains mixed and does not support a general satellite-improvement claim.

## Status

V2 through V7 are retained as immutable audit history. Closure review found that V3 recorded complete
provenance but did not fail closed when external source/code identities were fabricated. V4 adds
existence and SHA-256 replay for every external source and executable file, exact code-file and
package-environment coverage, and Git identity/state validation. V5 excludes volatile installer
tooling (`pip`, `setuptools`, and `wheel`) while retaining exact analysis-package identities. V6
additionally derives the complete source identity sequence from the sealed collection manifests,
requires exact row equality and unique paths, and rejects omissions or fabricated kind/path rows.
This closes the later narrow review's adversarial demonstration that eight required kind labels
could previously alias one valid file while replacing all 1,013 recorded source identities.
V7 additionally requires a live Git checkout for commit/state verification and rejects duplicate
executable-manifest paths instead of collapsing them into a set.
V8 freezes the complete Sentinel state-season, finance request, weather request, and ESMIS report
semantic scope in `config/source_scope.json`; validation requires exact ordered scope equality,
unique semantic identities, and cache-key/path agreement. Final v8 checksum and replay
counts are recorded in `docs/CURRENT_STATE.md` and
`experiments/final-exploratory-proxy-v8/manifests/artifact_inventory.json`.

The final independent adversarial v8 review found no blocker or major issue. It independently
replayed all 70 artifacts and rejected upstream omissions from both Sentinel and weather collection
manifests, fabricated source aliases, duplicate reproducibility rows, and fabricated package
identities. Its sole minor finding was an ambiguous documented mypy file count; the quality-gate
record now distinguishes 38 package modules from the three explicitly checked research scripts.
The resulting verdict is publication-ready only as the documented exploratory proxy analysis, not
as official-settlement, contract-specific, tradable, historical-real-time, confirmatory, or
preregistered-grid evidence.
