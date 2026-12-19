# Statistical validity and reporting

Use the approved hybrid full-cohort design as the reference for evaluation. This guide records how to apply that design and review evidence as the pipeline advances.

## Before reviewing scores

- Record the protocol revision, primary contrast, target, enrolled dates, learners, horizons, imagery cutoffs, metrics, and planned sensitivities. Timestamp and commit the analysis specification before reviewing satellite scores. Record earlier exposure to proxy results. Use a dated amendment for later changes and disclose which outcomes had already been seen.
- Keep the 2025 current-study outcomes outside development. Record authorization and lock the terminal analysis before opening those outcomes. Record access and run the locked specification as written.
- Record hashes of the accepted source manifest, frozen M2 comparator, inputs, fold membership, code, and dependency lock. Record source dates, calendar uncertainty, missingness reasons, and support weights. Verify that every feature respects the applicable cutoff. Flag imagery with retrospective acquisition dates and unknown historical delivery.
- Verify inner and outer fits against the frozen time splits. Purge overlapping target windows at training and validation boundaries. Fit expectations, imputation, scaling, and model selection using only the relevant training data. Keep every enrolled forecast date and record quality exclusions and fallback usage. Unfinished processing blocks release of the research dataset.

## What to report for each question

| Question | Evidence and limits |
|---|---|
| **Incremental value** | Pair M2 and M3-GLOBAL on the original dates and targets. Report baseline MAE minus candidate MAE, relative error, RMSE and M2-relative out-of-sample R², pooled and by season. Use an availability-only comparison before attributing gains to crop measurements. Retain adverse and null results. |
| **Predictive patterns** | Commit feature-family removals, geographic comparisons and stability criteria before score review. Compare on the held-out folds and the same dates. Report sensitivity to season, region and coverage. Correlated variables and nominal crop calendars limit interpretation. |
| **Predictive lead time** | Show all planned combinations of one-, two- and four-week return horizons with one-day, one-week, two-week and four-week imagery cutoffs. Include actual source ages and temporal spans. Compare relative effects and seasonal consistency. Report an unresolved best lag when the evidence cannot distinguish it. Exact price incorporation requires a separate identification strategy and historical delivery evidence. |

## When a statistical claim is ready

Complete and independently verify source accounting and saved-fit replay before treating a descriptive candidate as study evidence. Forecast returns can overlap, models share training histories, and repeated horizons and lags reuse dates. Four development evaluation seasons limit what we can estimate about dependence across years. The project's synthetic four-season audit found that the annual-summary candidate failed to control false positives in cross-season dependence scenarios. Keep significance claims inactive until a separate review justifies the method for the actual estimand, dependence assumptions, unit of inference, and complete multiplicity families. Report descriptive effect sizes and seasonal variation while that review is pending.

## Organizing the private run archive

Keep the protocol revision, approved analysis specification and amendments, source manifest, schedule, environment, execution log, result receipt, and replay receipts together. Preserve completed runs and use a new directory for a changed analysis. Record the printed `result_sha256` separately from the run directory at completion. The verifier checks file integrity and the descriptive-candidate status. Scientific review establishes which claims the evidence supports.

```sh
uv run --no-sync python -m aicrops.candidate_verification /path/to/run --result-sha256 RECORDED_SHA256
```

Link published tables and figures to their run receipt and code revision. Record the question, comparison, cohort, number of distinct origins and seasons, result status, and access restrictions. Keep private data and fitted models outside the public repository.
