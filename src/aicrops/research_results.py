"""Paired summaries that quantify incremental satellite forecast value."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .uncertainty import UncertaintyError, paired_block_bootstrap_rmse


class ResearchResultsError(ValueError):
    """Raised when model predictions do not support a paired comparison."""


def summarize_paired_satellite_value(
    predictions: pd.DataFrame,
    block_size: int,
    repetitions: int,
    seed: int,
    *,
    control_feature_set: str = "conventional",
    augmented_feature_set: str = "satellite_augmented",
) -> pd.DataFrame:
    """Summarize augmented-minus-conventional RMSE on identical held-out rows."""
    required = {
        "horizon_trading_days",
        "fold",
        "feature_set",
        "model",
        "feature_cutoff",
        "target_return",
        "prediction",
    }
    if missing := required.difference(predictions.columns):
        raise ResearchResultsError(f"prediction table missing {sorted(missing)}")
    if predictions.empty:
        raise ResearchResultsError("prediction table must be nonempty")
    if predictions.duplicated(
        ["horizon_trading_days", "fold", "feature_set", "model", "feature_cutoff"]
    ).any():
        raise ResearchResultsError("prediction table contains duplicate comparison rows")
    if not control_feature_set or not augmented_feature_set:
        raise ResearchResultsError("comparison feature-set names must be nonempty")
    if control_feature_set == augmented_feature_set:
        raise ResearchResultsError("control and augmented feature sets must differ")
    expected_sets = {control_feature_set, augmented_feature_set}
    if not expected_sets.issubset(set(predictions["feature_set"])):
        raise ResearchResultsError(f"comparison requires feature sets {sorted(expected_sets)}")
    rows: list[dict[str, float | int | str]] = []
    grouped = predictions.groupby(["horizon_trading_days", "model"], sort=True)
    for (horizon, model), group in grouped:
        selected = group.loc[group["feature_set"].isin(expected_sets)]
        key = ["fold", "feature_cutoff"]
        control_rows = selected.loc[
            selected["feature_set"] == control_feature_set,
            [*key, "target_return", "prediction"],
        ]
        augmented_rows = selected.loc[
            selected["feature_set"] == augmented_feature_set,
            [*key, "target_return", "prediction"],
        ]
        control_keys = set(control_rows.set_index(key).index)
        augmented_keys = set(augmented_rows.set_index(key).index)
        if control_keys != augmented_keys or not control_keys:
            raise ResearchResultsError(
                f"comparison requires identical row keys for horizon={horizon}, model={model}"
            )
        paired = control_rows.merge(
            augmented_rows,
            on=key,
            how="inner",
            suffixes=("_control", "_augmented"),
            validate="one_to_one",
        ).sort_values(["feature_cutoff", "fold"])
        control_actual = paired["target_return_control"].to_numpy(dtype=float)
        augmented_actual = paired["target_return_augmented"].to_numpy(dtype=float)
        if not np.array_equal(control_actual, augmented_actual):
            raise ResearchResultsError(
                f"comparison requires identical targets for horizon={horizon}, model={model}"
            )
        actual = control_actual
        control = paired["prediction_control"].to_numpy(dtype=float)
        augmented = paired["prediction_augmented"].to_numpy(dtype=float)
        seasons = pd.to_datetime(paired["feature_cutoff"], utc=True).dt.year.to_numpy()
        try:
            interval = paired_block_bootstrap_rmse(
                actual,
                control,
                augmented,
                min(block_size, len(paired)),
                repetitions,
                seed,
                season_labels=seasons,
            )
        except UncertaintyError as error:
            raise ResearchResultsError(
                f"uncertainty failed for horizon={horizon}, model={model}: {error}"
            ) from error
        rows.append(
            {
                "horizon_trading_days": int(str(horizon)),
                "model": str(model),
                "control_feature_set": control_feature_set,
                "augmented_feature_set": augmented_feature_set,
                "paired_rows": len(paired),
                "control_rmse": float(np.sqrt(np.mean((actual - control) ** 2))),
                "augmented_rmse": float(
                    np.sqrt(np.mean((actual - augmented) ** 2))
                ),
                "rmse_delta": interval.rmse_delta,
                "confidence_low": interval.confidence_low,
                "confidence_high": interval.confidence_high,
                "block_size": interval.block_size,
                "bootstrap_repetitions": interval.repetitions,
                "seed": interval.seed,
            }
        )
    return pd.DataFrame(rows)
