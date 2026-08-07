# Phase 2A settlement-validation sufficiency rule

**Status:** frozen before any Phase 2 retrieval or comparison of additional settlement values  
**Protocol:** `1.0.0-phase0`  
**Seed:** 1729  
**Prior evidence already known when frozen:** Phase 1 had 45 sealed rows, 9 exact matches, 0 nonzero discrepancies, and 36 reference-unavailable rows.

## Purpose

This rule adjudicates whether Kinetick/NinjaTrader daily Close is sufficiently supported for the frozen study's December-contract target. It does not authorize official-CME terminology, tolerance, sample replacement, or a continuous contract.

## Non-negotiable comparison rules

1. Retain all 45 sealed Phase 1 rows and validation IDs without replacement.
2. Accept only contract-specific, date-specific fields explicitly identified as settlement from lawful provenance-bearing sources.
3. Convert both values to integer quarter-cent ticks; require exact equality and use no tolerance or averaging.
4. Preserve every nonzero difference as `provider_field_discrepancy` unless documentary evidence proves a transcription, contract, date, parse, or source-field error.
5. Missing lawful archival evidence remains `reference_unavailable`; surrounding dates and ordinary chart Close fields cannot substitute.

## Methodological sufficiency criteria

All of the following are required:

1. **Discrepancies:** zero unresolved nonzero settlement differences.
2. **Agreement:** 100% exact tick agreement among all qualifying references; no lower confidence bound or tolerance substitutes.
3. **Cross-year breadth:** at least one exact qualifying observation in every crop year for which a lawful settlement-specific archive is demonstrably available; at least six crop years and three nonoverlapping two-year calendar periods overall.
4. **Cross-season breadth:** exact qualifying evidence for each of early, mid, late, holiday-adjacent, and high-volatility strata, with at least two observations per stratum overall.
5. **Source semantics:** every reference must explicitly be settlement, not last trade, cash price, basis-implied value, chart Close, continuous future, or unverified transcription.
6. **Provider documentation:** direct Kinetick or NinjaTrader documentation must establish that the applicable historical end-of-day daily Close is intended to be settlement-adjusted for futures, and repository evidence must support the relevant provider, bar period, merge policy, and trading-hours configuration.
7. **Historical/session stability:** no documented or empirical evidence of a settlement/session semantic regime change across included contract years; unresolved runtime trading-hours identity or historical applicability blocks this criterion.
8. **Frozen-protocol compliance:** the Phase 0 protocol's 45-row comparison expectation must be met, or an append-only amendment explicitly authorizing an archival-coverage sufficiency interpretation must be approved before Phase 2B. A proposal alone is not approval.

## Decision rule

`phase2b_authorized=true` only when every criterion above passes. Archival absence is not a mismatch, but it cannot override provider-documentation, session-stability, or frozen-protocol requirements. If a subset would be methodologically broad enough under criteria 1–7 but criterion 8 is unmet, record a proposed data-availability amendment and keep Phase 2B blocked.

## Terminology rule

- If all criteria pass, the strongest allowed default term is `kinetick_settlement_adjusted_close`.
- `official_CME_settlement` is prohibited unless direct evidence warrants that stronger identity.
- If any criterion fails, retain `kinetick_provider_daily_close_candidate`.
