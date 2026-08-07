# Proposed append-only protocol amendment — archival settlement coverage

- **Date:** 2026-08-07
- **Status:** proposed; not approved; not implemented
- **Classification:** data-availability correction
- **Affected sections:** frozen protocol §§6.1, 9, 23 and machine-readable `contracts.independent_validation`
- **Relevant results already viewed:** Phase 1's 9 exact comparisons were known before this proposal; Phase 2A expanded comparisons were also available when this proposal was finalized.
- **Reason:** no lawful free archive was found for sealed 2017-2019 or pre-2020-07-27 rows. USDA MARS direct contract curves begin 2020-07-27.
- **Proposed narrow change:** permit a methodologically frozen archival subset only if it covers every lawfully validatable crop year, all five strata, at least six crop years/three periods, has 100% exact tick agreement and zero actual discrepancies, and direct provider documentation plus stable historical/session semantics independently pass.
- **Expected consequence:** historical archival absence alone would not force 45/45, but no provider-semantic requirement would be weakened.
- **Approver:** unresolved; explicit approval required before use
- **Protocol version if approved:** proposed `1.0.1-phase2a-amendment-1`

This proposal does not authorize Phase 2B. The current evidence also fails direct provider-documentation and session-stability criteria, so approval of this amendment alone would not open the gate.
