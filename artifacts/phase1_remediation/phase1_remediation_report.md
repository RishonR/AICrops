# Phase 1B futures-settlement validation remediation

Phase 0, Phase 1, the sealed sample, and 45 raw Kinetick hashes were verified unchanged. All original 36 unresolved IDs were investigated without replacing dates. Eighteen additional USDA AMS MARS report-2851 references were preserved. The combined result is 27/45 exact quarter-cent matches, zero nonzero discrepancies, zero conflicts, and 18 unavailable references. Crop years 2020–2025 and all five strata are independently represented.

The original 45-comparison requirement remains factually unsatisfied, but append-only amendment `1.0.1-phase1b-settlement-amendment` was explicitly approved by the user on 2026-08-07 after the preliminary results had been viewed. The amended rule is based on combined evidence—not a claim that 27/45 alone is enough. First-party NinjaTrader documentation marks Kinetick native daily-bar Close as settlement adjusted; 27 admissible comparisons span six crop years and all five strata and match exactly; there are zero observed discrepancies; contract/raw/price integrity passes; and 18 archival gaps plus the 2017–2018 documentation limitation remain explicit. The authorized field is `kinetick_settlement_adjusted_close`; it is not `official_CME_settlement` or fully independently verified for every date. Settlement validation passes with documented limitations and Phase 2 is authorized, but no Phase 2 work was performed.

## Reproduction and verification commands

- `uv run python scripts/validate_phase1_futures_audit.py` — expected exit 1 because the pre-existing `artifacts/phase2` historical boundary is intentionally detected; direct Phase 0/1/raw/sample hash replay passed separately.
- `uv run python scripts/run_phase1_remediation.py` — `PHASE1_REMEDIATION_VALIDATION=PASS`.
- `uv run python scripts/validate_phase1_remediation.py` — `PHASE1_REMEDIATION_VALIDATION=PASS`.
- `uv run pytest -q tests/phase1_remediation tests/phase1 tests/phase2` — 20 passed.
- `uv run pytest -q` — 200 passed, 1 skipped.
- `uv run ruff check src/aicrops/audit/phase1_remediation.py scripts/run_phase1_remediation.py scripts/validate_phase1_remediation.py tests/phase1_remediation` — all checks passed.
- `uv run ruff check src/aicrops tests scripts` — 16 pre-existing errors outside Phase 1B files; targeted Phase 1B lint passed.
- `uv run mypy src/aicrops/audit/phase1_remediation.py` — success, no issues.
- `uv run mypy src/aicrops` — four pre-existing errors outside Phase 1B after the Phase 1B error was repaired.
- `uv run python -m compileall -q src/aicrops scripts tests` — pass.
- `(cd artifacts/phase1_remediation && sha256sum -c phase1_remediation_manifest.sha256)` — `phase1_remediation_manifest.json: OK`.
- `git diff --check` — pass (only pre-existing LF/CRLF warnings).
