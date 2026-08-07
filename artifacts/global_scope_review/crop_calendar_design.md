# Crop-calendar design

## Finding

A common May–October calendar is invalid globally. Brazil and Argentina require separate crop-cycle identities; China requires at least Northeast spring maize and North China Plain summer maize. WorldCereal explicitly supports region-specific agro-ecological seasons and up to two maize seasons.

## Proposed representation

Each observation must carry:

- `country`, `subregion`, and immutable `crop_season_id`;
- `crop_year` and, when different, `harvest_year`;
- typical planting and harvest windows;
- `days_since_typical_planting`;
- `fraction_of_growing_season`, clipped to `[0,1]`;
- frozen `crop_stage_bin`: preplant, emergence/vegetative, reproductive, grain-fill/senescence, harvest;
- data-driven annual phenology dates only as a separately validated sensitivity.

The confirmatory primary stage transform uses typical calendars frozen before outcome analysis. Thermal-time stage is scientifically attractive but requires timing-safe weather and cultivar/base-temperature assumptions; it is secondary until validated.

## Cross-year and multiple-cycle rules

- Brazil first crop and safrinha are independent crop-season records. Do not key both only by calendar year.
- Argentina early and late planting cohorts remain separate.
- China summer maize after winter wheat remains separate from Northeast spring maize.
- A region-week can contribute to more than one cycle only when masks or fixed strata distinguish the cycles; otherwise it is missing rather than duplicated.
- Aggregate countries only after stage alignment.

## Calendar uncertainty

`global_corn_crop_calendars.csv` contains typical tasking windows, not observed annual operations. Freeze sources and bounds, retain a one-stage-bin shift sensitivity, and report regions where only generalized calendars are available.

## Sources

1. WorldCereal crop-calendar design: https://esa-worldcereal.org/en/products/crop-calendars
2. WorldCereal calendar repository: https://github.com/WorldCereal/worldcereal-cropcalendars
3. National production/calendar validation sources are listed in `international_subregions.csv`.
