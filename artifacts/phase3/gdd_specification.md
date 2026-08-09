# Corn GDD specification

Daily capped GDD is `max(0, ((max(Tmin, 10°C) + min(Tmax, 30°C))/2) - 10°C)`. `gdd_week` sums eligible daily GDD. Cumulative crop-season GDD must sum all eligible calendar days from the region-specific season start through the origin and reset by `crop_season_id`, never arbitrarily on January 1. The current model-ready weekly point-proxy panel implements daily and weekly GDD; full cross-calendar international cumulative GDD is blocked because acquisition begins with the Phase 2 May forecast window.
