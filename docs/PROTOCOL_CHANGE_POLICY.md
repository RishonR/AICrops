# AICrops Protocol Change Policy

## Immutable confirmatory policy

`docs/RESEARCH_PROTOCOL_FREEZE.md` and `artifacts/protocol_freeze/protocol.json` define version 2.0.0 of the confirmatory design. They are append-only scientific authority. A weak or strong result, a favorable lag/geography/model, an attractive figure, or schedule pressure is never a valid reason to change the confirmatory choices.

## Allowed implementation repairs

A correctness repair may change code but not the frozen estimand. It must create a defect record containing: description, discovery time, affected paths/outputs, relevant commit hash, evidence of correctness rather than optimization, and complete rerun/reseal of affected comparisons. Sealed outputs are not edited in place.

## Methodological amendments

A true method change needs a new versioned protocol-amendment artifact created **before** affected final results are consulted where possible. It must state the reason, timestamp, affected section, prior result exposure, expected impact, approver, predecessor version/hash, and an explicit declaration of whether affected final outcomes were seen. It cannot overwrite this freeze. Analyses outside the frozen contract are explicitly EXPLORATORY.

## Final holdout

2025 is terminal and one-way. Development code filters it before outcome values are loaded and independently rejects it. Once final evaluation begins, no redesign is allowed. Only documented correctness repairs may cause complete reruns of affected comparisons.

## Scope contingency

At the 2026-09-13 data-scope gate, coverage/availability and feasibility—not predictive outcomes—determine whether the actual claim must be narrower than the theoretical >=90% global universe. The study must report achieved coverage and blocked regions accurately.

## Recorded amendment

`artifacts/protocol_freeze/protocol_amendment_v2.1.0.json` is the append-only
pre-analysis executable-alignment amendment to v2.0.0.  It does not rewrite or
replace the original candidate.  Its companion `amendment_inventory.json` and
`amendment.sha256` cryptographically bind the amendment, aggregation contract,
confirmatory configuration/runner, executable contract, validator, and tests.
