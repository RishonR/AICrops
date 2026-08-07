# Phase 1 settlement-validation amendment — PROPOSED

- **date:** 2026-08-07
- **original protocol version:** `1.0.0-phase0`
- **affected section:** §6.1 Finance; `contracts.independent_validation`
- **original requirement:** Compare a stratified sample of at least 45 December contract-dates against an independent settlement source before authoritative modeling.
- **proposed requirement:** When exhaustive lawful archival research proves some sealed references unavailable, permit an archival subset only if (a) every lawfully referenceable crop year is represented across at least six crop years and three non-overlapping periods; (b) all five frozen strata have at least two independent observations; (c) every available comparison is exact at integer quarter-cent ticks with no unresolved nonzero discrepancy or reference conflict; (d) first-party documentation establishes that Kinetick historical futures daily Close is settlement-adjusted and supports the full study period; (e) no evidence indicates provider semantic changes; and (f) contract identity, raw invariance, normalization, price integrity, and provenance all pass.
- **reason:** Direct USDA MARS futures curves begin 2020-07-27; no lawful admissible reference was found for 18 sealed dates after CME, USDA, ESMIS, and institutional archive research.
- **results already viewed:** Phase 1's 9 exact matches and remediation's 18 additional exact matches were viewed before this proposal was finalized.
- **potential bias:** The amendment is post-evidence and could lower the originally frozen coverage threshold after favorable available comparisons. Requiring all available evidence, all strata, broad year coverage, zero hidden conflicts, and independent provider semantics limits but does not eliminate this risk.
- **evidence supporting change:** 27/27 available exact tick matches; zero nonzero discrepancies; six crop years (2020–2025); all five strata; no contract-identity or price-integrity defect; documented archival start-date limitation.
- **evidence against change:** 18/45 sealed observations remain unsupported; 2017–2019 have no independent comparisons; first-party documentation establishes settlement-adjusted Kinetick daily Close from archived 2019-era documentation onward but does not establish retroactive 2017–2018 applicability, adjustment methodology, revision policy, or official-CME equivalence.
- **scientific consequence:** If approved, archival unavailability alone would no longer require 45/45. Provider-qualified settlement-adjusted semantics are supported with explicit historical limitations; this would remain a data-availability correction, not evidence that unsupported rows match or that values are official CME settlements.
- **confirmatory-status consequence:** Any use must cite the approved amendment and disclose that the rule was proposed after available settlement results were viewed. Approval cannot restore outcome blindness.
- **approval_required:** true

`USER_APPROVAL_REQUIRED = true`

This proposal is not approved or active. Phase 2 remains blocked. Provider-qualified settlement-adjusted semantics are documented with historical limitations, but the frozen 45-comparison requirement cannot be replaced without explicit approval.
