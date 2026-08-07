"""Cutoff-safe satellite dynamics, historical anomalies, and state dispersion."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SatelliteFeatureError(ValueError):
    """Raised when engineered satellite features violate their data contract."""


INDICES = ("ndvi", "evi", "ndwi", "red_edge_ndvi")
CHANGE_FEATURES = tuple(
    f"satellite_{index}_change_{weeks}w_mean"
    for index in INDICES
    for weeks in (1, 2, 4)
)
ANOMALY_FEATURES = tuple(
    name
    for index in INDICES
    for name in (
        f"satellite_{index}_anomaly_mean",
        f"satellite_{index}_anomaly_worst",
    )
)
DISPERSION_FEATURES = tuple(
    name
    for index in INDICES
    for name in (
        f"satellite_{index}_state_std",
        f"satellite_{index}_state_min",
        f"satellite_{index}_state_max",
    )
)
INTERACTION_FEATURES = (
    "satellite_ndwi_anomaly_x_tmax",
    "satellite_ndwi_change_2w_x_precip",
    "satellite_ndvi_anomaly_x_crop_progress",
)
ENGINEERED_SATELLITE_FEATURES = (
    *CHANGE_FEATURES,
    *ANOMALY_FEATURES,
    *DISPERSION_FEATURES,
    *INTERACTION_FEATURES,
)


def build_engineered_satellite_features(
    panel: pd.DataFrame,
    state_weekly: pd.DataFrame,
    *,
    minimum_prior_seasons: int = 2,
) -> pd.DataFrame:
    """Attach past-only state-aware satellite features to a horizon panel.

    Changes require exact weekly continuity within a state-season. Seasonal anomalies
    compare a state/week only with strictly earlier seasons. State summaries are
    equal-weight across available states and inherit the panel's availability time.
    """
    if isinstance(minimum_prior_seasons, bool) or minimum_prior_seasons < 1:
        raise SatelliteFeatureError("minimum prior seasons must be a positive integer")
    panel_required = {
        "feature_cutoff",
        "satellite_week_end",
        "satellite_availability_time",
        "weather_tmax_c_mean",
        "weather_precip_mm_sum",
        "crop_progress_pct_mean",
    }
    history_required = {"state", "week_end", "crop_mask_year", *INDICES}
    if missing := panel_required.difference(panel.columns):
        raise SatelliteFeatureError(f"panel is missing columns: {sorted(missing)}")
    if missing := history_required.difference(state_weekly.columns):
        raise SatelliteFeatureError(f"state history is missing columns: {sorted(missing)}")
    if panel.empty or state_weekly.empty:
        raise SatelliteFeatureError("panel and state history must be nonempty")

    result = panel.copy()
    for column in ("feature_cutoff", "satellite_week_end", "satellite_availability_time"):
        result[column] = pd.to_datetime(result[column], utc=True, errors="coerce")
    timestamp_columns = [
        "feature_cutoff",
        "satellite_week_end",
        "satellite_availability_time",
    ]
    if result[timestamp_columns].isna().any().any():
        raise SatelliteFeatureError("panel has invalid satellite timestamps")
    if result["satellite_availability_time"].gt(result["feature_cutoff"]).any():
        raise SatelliteFeatureError("satellite data are available after the feature cutoff")

    history = state_weekly.loc[:, ["state", "week_end", "crop_mask_year", *INDICES]].copy()
    history["week_end"] = pd.to_datetime(history["week_end"], utc=True, errors="coerce")
    if history["week_end"].isna().any():
        raise SatelliteFeatureError("state history has invalid week-end timestamps")
    if history.duplicated(["state", "week_end"]).any():
        raise SatelliteFeatureError("state history keys must be unique")
    for column in INDICES:
        history[column] = pd.to_numeric(history[column], errors="coerce")
    numeric = history.loc[:, INDICES].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise SatelliteFeatureError("state spectral indices must be finite")
    year = history["week_end"].dt.year
    if not pd.to_numeric(history["crop_mask_year"], errors="coerce").eq(year - 1).all():
        raise SatelliteFeatureError("each state-season must use its prior-year crop mask")

    maximum_needed = result["satellite_week_end"].max()
    history = history.loc[history["week_end"].le(maximum_needed)].copy()
    history["season"] = history["week_end"].dt.year
    history = history.sort_values(["state", "season", "week_end"]).reset_index(drop=True)
    history["season_week"] = (
        history.groupby(["state", "season"], sort=False).cumcount() + 1
    )

    for index in INDICES:
        state_season = history.groupby(["state", "season"], sort=False)
        for weeks in (1, 2, 4):
            prior_value = state_season[index].shift(weeks)
            prior_week = state_season["week_end"].shift(weeks)
            contiguous = history["week_end"].sub(prior_week).eq(pd.Timedelta(days=7 * weeks))
            history[f"{index}_change_{weeks}w"] = history[index].sub(prior_value).where(contiguous)
        history[f"{index}_anomaly"] = _prior_season_anomaly(
            history, index, minimum_prior_seasons
        )

    aggregations: dict[str, tuple[str, str]] = {}
    for index in INDICES:
        aggregations[f"satellite_{index}_state_std"] = (index, "std")
        aggregations[f"satellite_{index}_state_min"] = (index, "min")
        aggregations[f"satellite_{index}_state_max"] = (index, "max")
        aggregations[f"satellite_{index}_anomaly_mean"] = (f"{index}_anomaly", "mean")
        aggregations[f"satellite_{index}_anomaly_worst"] = (f"{index}_anomaly", "min")
        for weeks in (1, 2, 4):
            aggregations[f"satellite_{index}_change_{weeks}w_mean"] = (
                f"{index}_change_{weeks}w",
                "mean",
            )
    weekly = history.groupby("week_end", as_index=False, sort=True).agg(**aggregations)
    # Population dispersion is deterministic across the fixed four-state scope.
    for column in DISPERSION_FEATURES:
        if column.endswith("_state_std"):
            sample = weekly[column]
            count = history.groupby("week_end").size().reindex(weekly["week_end"]).to_numpy()
            weekly[column] = sample.mul(np.sqrt((count - 1) / count)).where(count > 1)

    result["_row_order"] = np.arange(len(result))
    result = result.merge(
        weekly,
        left_on="satellite_week_end",
        right_on="week_end",
        how="left",
        validate="many_to_one",
    ).drop(columns="week_end")
    result["satellite_ndwi_anomaly_x_tmax"] = (
        result["satellite_ndwi_anomaly_mean"] * result["weather_tmax_c_mean"]
    )
    result["satellite_ndwi_change_2w_x_precip"] = (
        result["satellite_ndwi_change_2w_mean"] * result["weather_precip_mm_sum"]
    )
    result["satellite_ndvi_anomaly_x_crop_progress"] = (
        result["satellite_ndvi_anomaly_mean"] * result["crop_progress_pct_mean"]
    )
    result = result.sort_values("_row_order").drop(columns="_row_order").reset_index(drop=True)
    return result


def _prior_season_anomaly(
    history: pd.DataFrame, index: str, minimum_prior_seasons: int
) -> pd.Series:
    """Return level minus the mean of strictly earlier seasons for each state/week."""
    output = pd.Series(np.nan, index=history.index, dtype=float)
    for _, group in history.groupby(["state", "season_week"], sort=False):
        ordered = group.sort_values(["season", "week_end"])
        for row_index, row in ordered.iterrows():
            prior_rows = ordered.loc[
                ordered["season"].lt(row["season"]), ["season", index]
            ]
            prior = prior_rows.groupby("season", as_index=False)[index].mean()
            if prior["season"].nunique() >= minimum_prior_seasons:
                position = int(history.index.get_indexer(pd.Index([row_index]))[0])
                output.iloc[position] = float(row[index] - prior[index].mean())
    return output
