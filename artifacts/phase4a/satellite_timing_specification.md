# Satellite Timing Specification

For each Phase 2 Monday-Friday forecast week with Monday `W` and Friday origin `t`:

- primary one-complete-week observation window: `[W-7 days, W)`;
- primary allowed cutoff: `W 00:00 America/Chicago`, exclusive;
- two-complete-week robustness window: `[W-14 days, W-7 days)`;
- robustness allowed cutoff: `W-7 days 00:00 America/Chicago`, exclusive.

Every composite member must satisfy `observation_timestamp < allowed_cutoff <=
forecast_origin_timestamp`. Acquisition/observation time—not CMR update time, ingestion
time or current retrieval time—governs. A source image from a prohibited current/future
week is rejected. No future fill, bidirectional smoothing or future composite is allowed.
There are exactly 242 origin mappings in `satellite_timing_windows.csv`.

| week_id | forecast_origin_timestamp | primary_window_start_inclusive | primary_allowed_cutoff_exclusive | two_week_window_start_inclusive | two_week_allowed_cutoff_exclusive |
| --- | --- | --- | --- | --- | --- |
| 2017-05-01 | 2017-05-05T23:59:59-05:00 | 2017-04-24 | 2017-05-01T00:00:00-05:00 | 2017-04-17 | 2017-04-24T00:00:00-05:00 |
| 2017-05-08 | 2017-05-12T23:59:59-05:00 | 2017-05-01 | 2017-05-08T00:00:00-05:00 | 2017-04-24 | 2017-05-01T00:00:00-05:00 |
| 2025-10-20 | 2025-10-24T23:59:59-05:00 | 2025-10-13 | 2025-10-20T00:00:00-05:00 | 2025-10-06 | 2025-10-13T00:00:00-05:00 |
| 2025-10-27 | 2025-10-31T23:59:59-05:00 | 2025-10-20 | 2025-10-27T00:00:00-05:00 | 2025-10-13 | 2025-10-20T00:00:00-05:00 |
