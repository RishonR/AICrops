# Candidate-design comparison

## Common boundaries

All designs retain individual December CBOT contracts, Phase 2 origins, target definitions, rolling-origin evaluation, and target-blind selection. None authorizes weather/satellite processing or model training in this review.

| Criterion | Design A — expanded U.S. | Design B — selective global | Design C — broad global |
|---|---|---|---|
| Geography | Pre-2017 top 10 U.S. states | Top 10 U.S.; China; Brazil; Argentina; Ukraine; EU represented by frozen France/Romania strata | Countries reaching 85–90% production plus major exporters/importers |
| Economic coverage | 82.86% of 2015 U.S. corn output; foreign shocks omitted | Feasibility check: 78.14% world production and 85.23% TY exports | Approximately 85–90% production by construction |
| Mask feasibility | High: annual CDL | Mixed: U.S. annual; foreign pre-study static support; France strongest annual foreign candidate | Low/inconsistent across many countries |
| Calendar complexity | Moderate | High but bounded; Brazil/Argentina cycles explicit | Very high, including tropical/multiple cycles |
| Incremental M3 features | 8–20 aggregate/state diagnostics | Hard cap 32 | Likely >100 without severe compression |
| Compute | Moderate server-side | High but batchable | Very high; quota/storage risk |
| Leakage risk | Low with prior-year CDL/weights | Moderate: vintage weights, post-study maps, and release timing require gates | High operational risk across many sources |
| Interpretability | Strong state-level | Strong country, subregion, stage, and exporter interpretation | Diluted by heterogeneous data quality |
| Expected scientific value | Credible U.S. benchmark, incomplete market scope | Best direct test of the global-market objection | Broadest scope but weakest comparability/sample discipline |

## Pros and cons

### Design A — expanded U.S. only

**Pros:** highest mask consistency; pre-2017 NASS rule; manageable compute; clearest replication of the original design. **Cons:** cannot distinguish strong U.S. conditions from foreign supply shocks; global controls can reduce but not eliminate omitted foreign crop-condition information.

### Design B — U.S. plus major producers/exporters

**Pros:** directly matches the global CBOT mechanism; preserves country identity; compact economic coverage; permits production and exporter aggregates; supports leave-one-country-out interpretation. **Cons:** foreign masks are mostly static, Sentinel/HLS cloud coverage is heterogeneous, crop cycles are complex, EU representation is sampled rather than exhaustive, and only nine crop seasons limit independent country-shock inference.

### Design C — broad global coverage

**Pros:** maximum supply coverage and less risk of omitting a middle-ranked shock. **Cons:** fails the maize-mask comparability gate for multiple countries, creates many calendars and rights regimes, exceeds the dimensionality budget, and is not credible with 242 origins.

## Decision

Recommend **Design B, conditional selective global**, with Design A as a required benchmark and the original four states as a required robustness subset. Reject Design C for the confirmatory experiment. Design B may proceed only after the December 2016 PSD snapshot, source rights, static-mask support, crop calendars, and bounded HLS metadata pilot are sealed and approved.
