# Data access and provenance

| Source family | Research use |
|---|---|
| NASA HLS | US reflectance and quality flags |
| USDA Cropland Data Layer | Prior-year US crop support |
| NASA MOD09A1 Collection 061 | Foreign 8-day surface reflectance composites |
| FAOSTAT maize production | Fixed country selection and weighting |
| USDA and weather records | Dated controls available at each forecast cutoff |
| CBOT corn contracts through the project's licensed vendor | Contract returns and market predictors |

Raw imagery, market observations, run caches, credentials, private runtime configuration, fitted artifacts and holdout outcomes are kept outside this repository. Obtain data from the providers under their applicable terms. Published examples and aggregate quality checks use the repository fixtures or documented audit counts.

The source export uses committed package, scripts, configuration and tests from the Phase 4B handoff tree at `cac49b5798dc15b01b4fb4da792e77afb22b84c6`. It also includes selected development files from the Phase 5 workspace as inspected on 19 December 2026. This release commit records the exact integrated files. The Phase 5 additions include the hybrid MODIS measurements, crop calendars, full-cohort model preparation and matching tests. Historical protocols in `configs/` preserve their original version labels.

Full replay requires the provider files, sealed source and model-input manifests, accepted measurement artifacts and exact contract and forecast schedules. An old run from another code identity may require its original checkout. A new run must create a new manifest and record input checksums, units, cutoffs, source timing, interval definitions, environment and code identity. An archive must pass the original phase validators before using its receipts. The release tests exercise the software independently of those archives.
