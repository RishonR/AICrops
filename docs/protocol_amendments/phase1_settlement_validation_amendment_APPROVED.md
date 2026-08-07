# Phase 1 settlement-validation amendment — APPROVED

- **amendment_version:** `1.0.1-phase1b-settlement-amendment`
- **supersedes_proposal:** `docs/protocol_amendments/phase1_settlement_validation_amendment_PROPOSED.md`
- **original_protocol_version:** `1.0.0-phase0`
- **affected_section:** §6.1 Finance; `contracts.independent_validation`
- **approval_status:** approved
- **approver:** user
- **approval_date:** 2026-08-07
- **results_already_viewed:** Phase 1's 9 exact matches and remediation's 18 additional exact matches were viewed before approval.
- **preregistration_status:** post-evidence amendment; not preregistered before all validation evidence was observed
- **approval_record:** The user explicitly approved this amendment in the Hermes AICrops session on 2026-08-07, subject to the complete substantive rule below.

## Amended rule now in force

The Kinetick daily Close may be used as the primary December-contract financial target only when all of the following are satisfied:

1. Individual contract identity is validated.
2. `DoNotMerge` and raw-file integrity evidence pass.
3. Price normalization and exact quarter-cent tick handling pass.
4. First-party NinjaTrader/Kinetick documentation establishes that native historical daily futures Close is settlement-adjusted.
5. A broad, prespecified independent validation sample spans multiple crop years, seasonal strata, holiday-adjacent periods, and high-volatility observations where archival references are lawfully available.
6. Every admissible independently supported comparison matches at exact tick precision, or any discrepancy is individually explained and resolved.
7. There is no unresolved observed nonzero settlement discrepancy.
8. There is no evidence of a material change in provider Close semantics across the study period.
9. Missing archival references are explicitly disclosed rather than treated as successful comparisons.
10. The limitations surrounding 2017–2018 historical applicability remain documented.
11. This amendment does not authorize describing the full dataset as independently verified official CME settlement data.
12. The amendment cannot be used to conceal later contradictory evidence; contradictory evidence reopens and can fail the gate.

## Scientific justification

The rule is supported by the combined evidence of first-party provider documentation, exact independent validation, broad temporal and condition coverage, zero observed discrepancies, preserved contract/raw/price integrity, and explicit archival limitations. It is not a declaration that `27/45 is enough`, and the 18 unsupported observations remain `reference_unavailable` rather than successful comparisons.

## Evidence and limitations at approval

- Sealed sample: 45 observations, unchanged.
- Independently supported: 27 observations across crop years 2020–2025 and all five frozen strata.
- Exact tick matches: 27.
- Observed nonzero discrepancies: 0.
- Reference conflicts: 0.
- Archival gaps: 18 observations, concentrated in 2017–2019 and pre-2020-07-27 dates.
- Provider documentation: NinjaTrader documents Kinetick historical daily futures Close as settlement-adjusted, with symbol-map-specific daily-bar trading hours.
- Historical documentation: sampled archived captures preserve the statement from November 2019 through March 2024; 2017–2018 applicability is less directly documented.
- Terminology boundary: `kinetick_settlement_adjusted_close` is provider-qualified. `official_CME_settlement` and `fully_independently_verified_CME_settlement` remain prohibited.
- Rights boundary: local research use, publication of derived aggregates, raw redistribution, and processed row-level redistribution remain separate questions; neither the MIT software license nor this amendment grants third-party market-data redistribution rights.

## Methodological-history consequence

This is an append-only, post-evidence amendment. The proposed file remains preserved as historical evidence. Approval does not restore outcome blindness and must be disclosed in future methods and provenance records.
