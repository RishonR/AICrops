# Minimum defensible M2

The frozen Phase 3B block contains **13 non-market additions**: four broad meteorological controls, three deterministic expected-stage controls, and six exact-vintage public supply-demand controls. M1 supplies market history and seasonality separately.

Weather: `us_top10_mean_tmax_c, us_top10_precip_sum_mm, us_top10_gdd_c_days, us_top10_extreme_heat_days`.

Crop context: `crop_stage_bin, growing_season_fraction, days_since_typical_planting`.

Public PSD: `psd_six_geography_production_1000mt, psd_six_geography_ending_stocks_1000mt, psd_six_geography_stocks_to_use, psd_us_production_1000mt, psd_us_ty_exports_1000mt, psd_brazil_ty_exports_1000mt`.

Weather anomalies, soil moisture, VPD, drought indices, and all WASDE-only candidates are excluded. They are optional and cannot justify leakage or weak vintage reconstruction. The six-geography aggregate is explicitly not called a world total. Same-vintage stocks-to-use uses ending stocks and domestic consumption from the same exact archive and marketing year.

Feature budget: 13 <= 16 global M2 additions and <= 48 new non-market variables.
