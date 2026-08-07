"""Tests for paired satellite-value result summaries."""

from __future__ import annotations

import pandas as pd
import pytest

from aicrops.research_results import ResearchResultsError, summarize_paired_satellite_value


def test_summarize_paired_satellite_value_uses_identical_rows() -> None:
    rows = []
    for index, actual in enumerate([0.1, -0.1, 0.2, -0.2] * 10):
        for feature_set, prediction in (
            ("conventional", 0.0),
            ("satellite_augmented", actual),
        ):
            rows.append(
                {
                    "horizon_trading_days": 5,
                    "fold": index // 10 + 1,
                    "feature_set": feature_set,
                    "model": "ridge",
                    "feature_cutoff": pd.Timestamp("2020-01-03", tz="UTC")
                    + pd.Timedelta(weeks=index),
                    "target_return": actual,
                    "prediction": prediction,
                }
            )

    summary = summarize_paired_satellite_value(pd.DataFrame(rows), 4, 200, 8)

    assert len(summary) == 1
    assert summary.loc[0, "paired_rows"] == 40
    assert summary.loc[0, "rmse_delta"] < 0
    assert summary.loc[0, "confidence_high"] < 0


def test_summarize_paired_satellite_value_supports_named_feature_families() -> None:
    rows = []
    for index, actual in enumerate([0.1, -0.1] * 20):
        for feature_set, prediction in (
            ("conventional_controls", 0.0),
            ("controls_plus_indices", actual),
        ):
            rows.append(
                {
                    "horizon_trading_days": 3,
                    "fold": index // 10 + 1,
                    "feature_set": feature_set,
                    "model": "random_forest",
                    "feature_cutoff": pd.Timestamp("2020-01-03", tz="UTC")
                    + pd.Timedelta(weeks=index),
                    "target_return": actual,
                    "prediction": prediction,
                }
            )

    summary = summarize_paired_satellite_value(
        pd.DataFrame(rows),
        4,
        200,
        8,
        control_feature_set="conventional_controls",
        augmented_feature_set="controls_plus_indices",
    )

    assert summary.loc[0, "control_feature_set"] == "conventional_controls"
    assert summary.loc[0, "augmented_feature_set"] == "controls_plus_indices"
    assert summary.loc[0, "confidence_high"] < 0


def test_paired_summary_rejects_silent_row_intersection() -> None:
    predictions = pd.DataFrame(
        {
            "horizon_trading_days": [5, 5, 5],
            "fold": [0, 0, 0],
            "feature_set": ["control", "control", "augmented"],
            "model": ["ridge", "ridge", "ridge"],
            "feature_cutoff": pd.to_datetime(
                ["2023-06-02", "2023-06-09", "2023-06-02"], utc=True
            ),
            "target_return": [0.01, 0.02, 0.01],
            "prediction": [0.0, 0.0, 0.005],
        }
    )

    with pytest.raises(ResearchResultsError, match="identical row keys"):
        summarize_paired_satellite_value(
            predictions,
            block_size=1,
            repetitions=100,
            seed=1,
            control_feature_set="control",
            augmented_feature_set="augmented",
        )


def test_paired_summary_rejects_target_mismatch() -> None:
    predictions = pd.DataFrame(
        {
            "horizon_trading_days": [5, 5],
            "fold": [0, 0],
            "feature_set": ["control", "augmented"],
            "model": ["ridge", "ridge"],
            "feature_cutoff": pd.to_datetime(["2023-06-02"] * 2, utc=True),
            "target_return": [0.01, 0.02],
            "prediction": [0.0, 0.005],
        }
    )

    with pytest.raises(ResearchResultsError, match="identical targets"):
        summarize_paired_satellite_value(
            predictions,
            block_size=1,
            repetitions=100,
            seed=1,
            control_feature_set="control",
            augmented_feature_set="augmented",
        )
