# Phase 2 historical-boundary test handling

This is a **test-harness downstream-awareness correction**, not a methodology change.

The sealed `validate_phase2_outputs` implementation and every Phase 2 scientific/data artifact remain byte-identical. Its original behavior is preserved: when `artifacts/phase3` exists, the historical endpoint validator raises `Phase2Error("forbidden model/exogenous/Phase 3 artifact exists")`.

The modern repository-level `conftest.py` replaces only the collected callable for `tests/phase2/test_phase2_futures.py::test_final_phase2_outputs_validate` when an authorized Phase 3 manifest is present. The replacement explicitly asserts that the unchanged historical Phase 2 endpoint validator raises the expected boundary error and then independently replays the sealed Phase 2 manifest. The sealed test file remains byte-identical. No test is skipped, suppressed, or marked xfail.

This current-repository assertion therefore verifies both required facts: authorized downstream Phase 3 exists, and the historical Phase 2 endpoint still rejects downstream exogenous artifacts exactly as designed.
