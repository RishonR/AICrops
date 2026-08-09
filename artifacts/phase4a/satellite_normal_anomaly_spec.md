# Absolute, Expected and Anomaly Specification

Phase 4B constructs authoritative lag-safe `ABSOLUTE_CONDITION` observations and source
summaries only. Phase 5 constructs fold-indexed `EXPECTED_CONDITION` and
`CONDITION_ANOMALY` when the outer-fold identity is known. This separation prevents a
full-period climatology from entering source construction.

For each outer test crop year, expected condition is a support-weighted region x
crop-season x frozen-stage expectation from outer-training years only. Training rows use
leave-one-crop-year-out expectations; held-out rows use all eligible outer-training years.
At least three eligible crop years are required. If history is insufficient, expected and
anomaly are missing while absolute condition remains available with an indicator. No
financial target enters the calculation. Full-sample 2017-2025 climatology, future-year
borrowing and target-selected smoothing are prohibited.
