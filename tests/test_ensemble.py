"""Tests for the exploratory expert-mixture forecasting extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aicrops.ensemble import (
    EnsembleError,
    add_financial_dynamics,
    evaluate_decision_policy,
    evaluate_feature_sets_purged,
    seal_ensemble_run,
    stack_expert_predictions,
    verify_ensemble_run,
)
from aicrops.satellite_features import (
    SatelliteFeatureError,
    build_engineered_satellite_features,
)


def _cutoffs() -> pd.DatetimeIndex:
    return pd.date_range("2020-05-01", periods=6, freq="7D", tz="UTC")


def test_add_financial_dynamics_uses_only_closes_available_by_cutoff() -> None:
    cutoffs = _cutoffs()
    history = pd.DataFrame(
        {
            "feature_cutoff": cutoffs,
            "finance_close": [100.0, 102.0, 101.0, 104.0, 108.0, 106.0],
            "availability_time": cutoffs - pd.Timedelta(hours=1),
        }
    )
    panel = pd.DataFrame(
        {
            "feature_cutoff": [cutoffs[4], cutoffs[5]],
            "horizon_trading_days": [5, 5],
        }
    )

    enriched = add_financial_dynamics(panel, history)

    assert enriched["finance_return_1w"].tolist() == pytest.approx(
        [np.log(108.0 / 104.0), np.log(106.0 / 108.0)]
    )
    assert enriched["finance_momentum_4w"].tolist() == pytest.approx(
        [np.log(108.0 / 100.0), np.log(106.0 / 102.0)]
    )
    assert enriched["finance_volatility_4w"].notna().all()
    assert list(enriched["feature_cutoff"]) == list(panel["feature_cutoff"])


def test_add_financial_dynamics_rejects_duplicate_history_cutoffs() -> None:
    cutoffs = _cutoffs()
    history = pd.DataFrame(
        {
            "feature_cutoff": [cutoffs[0], cutoffs[0]],
            "finance_close": [100.0, 101.0],
            "availability_time": [cutoffs[0], cutoffs[0]],
        }
    )
    panel = pd.DataFrame({"feature_cutoff": [cutoffs[0]]})

    with pytest.raises(EnsembleError, match="unique"):
        add_financial_dynamics(panel, history)


def test_add_financial_dynamics_rejects_close_available_after_cutoff() -> None:
    cutoffs = _cutoffs()
    history = pd.DataFrame(
        {
            "feature_cutoff": cutoffs,
            "finance_close": [100.0, 102.0, 101.0, 104.0, 108.0, 106.0],
            "availability_time": cutoffs - pd.Timedelta(hours=1),
        }
    )
    history.loc[4, "availability_time"] = cutoffs[4] + pd.Timedelta(hours=1)

    with pytest.raises(EnsembleError, match="available after"):
        add_financial_dynamics(
            pd.DataFrame({"feature_cutoff": [cutoffs[4]]}), history
        )


def _state_satellite_history() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in (2018, 2019, 2020):
        for state_index, state in enumerate(("Iowa", "Illinois")):
            for week_index, week_end in enumerate(
                pd.date_range(f"{year}-06-03", periods=5, freq="7D", tz="UTC")
            ):
                base = year - 2018 + state_index * 0.1 + week_index * 0.01
                rows.append(
                    {
                        "state": state,
                        "week_end": week_end,
                        "crop_mask_year": year - 1,
                        "ndvi": 0.3 + base,
                        "evi": 0.2 + base,
                        "ndwi": -0.1 + base,
                        "red_edge_ndvi": 0.25 + base,
                    }
                )
    return pd.DataFrame(rows)


def test_engineered_satellite_features_are_past_only_and_state_aware() -> None:
    history = _state_satellite_history()
    week_end = pd.Timestamp("2020-07-01", tz="UTC")
    panel = pd.DataFrame(
        {
            "feature_cutoff": [week_end + pd.Timedelta(days=4)],
            "satellite_week_end": [week_end],
            "satellite_availability_time": [week_end + pd.Timedelta(days=3)],
            "weather_tmax_c_mean": [31.0],
            "weather_precip_mm_sum": [2.0],
            "crop_progress_pct_mean": [70.0],
        }
    )

    result = build_engineered_satellite_features(panel, history, minimum_prior_seasons=2)

    assert result.loc[0, "satellite_ndvi_change_1w_mean"] == pytest.approx(0.01)
    assert result.loc[0, "satellite_ndvi_state_std"] == pytest.approx(0.05)
    assert result.loc[0, "satellite_ndvi_anomaly_mean"] == pytest.approx(1.5)
    assert result.loc[0, "satellite_ndwi_anomaly_x_tmax"] == pytest.approx(46.5)

    changed_future = history.copy()
    changed_future.loc[changed_future["week_end"].gt(week_end), "ndvi"] = 999.0
    rerun = build_engineered_satellite_features(
        panel, changed_future, minimum_prior_seasons=2
    )
    pd.testing.assert_frame_equal(result, rerun)


def test_satellite_anomaly_counts_prior_seasons_not_distinct_values() -> None:
    history = _state_satellite_history()
    history["week_end"] = pd.to_datetime(history["week_end"], utc=True)
    history["season"] = history["week_end"].dt.year
    history["season_week"] = history.groupby(["state", "season"]).cumcount()
    prior_2018 = history.loc[
        history["season"].eq(2018), ["state", "season_week", "ndvi"]
    ].rename(columns={"ndvi": "prior_ndvi"})
    history = history.merge(prior_2018, on=["state", "season_week"], how="left")
    history.loc[history["season"].eq(2019), "ndvi"] = history.loc[
        history["season"].eq(2019), "prior_ndvi"
    ]
    history = history.drop(columns=["season", "season_week", "prior_ndvi"])
    panel = pd.DataFrame(
        {
            "feature_cutoff": ["2020-07-05T00:00:00Z"],
            "satellite_week_end": ["2020-07-01T00:00:00Z"],
            "satellite_availability_time": ["2020-07-04T00:00:00Z"],
            "weather_tmax_c_mean": [30.0],
            "weather_precip_mm_sum": [2.0],
            "crop_progress_pct_mean": [70.0],
        }
    )

    result = build_engineered_satellite_features(panel, history, minimum_prior_seasons=2)

    assert pd.notna(result.loc[0, "satellite_ndvi_anomaly_mean"])


def test_engineered_satellite_features_reject_future_availability() -> None:
    panel = pd.DataFrame(
        {
            "feature_cutoff": [pd.Timestamp("2020-07-03", tz="UTC")],
            "satellite_week_end": [pd.Timestamp("2020-06-29", tz="UTC")],
            "satellite_availability_time": [pd.Timestamp("2020-07-04", tz="UTC")],
            "weather_tmax_c_mean": [30.0],
            "weather_precip_mm_sum": [1.0],
            "crop_progress_pct_mean": [60.0],
        }
    )

    with pytest.raises(SatelliteFeatureError, match="available after"):
        build_engineered_satellite_features(
            panel, _state_satellite_history(), minimum_prior_seasons=2
        )


def test_purged_walk_forward_excludes_training_targets_ending_after_test_cutoff() -> None:
    cutoffs = pd.date_range("2020-01-03 23:59:59.999999999Z", periods=8, freq="7D")
    frame = pd.DataFrame(
        {
            "feature_cutoff": cutoffs,
            "availability_time": cutoffs - pd.Timedelta(hours=1),
            "target_start": cutoffs + pd.Timedelta(days=1),
            "target_end": cutoffs + pd.Timedelta(days=8),
            "target_return": [0.01, -0.01, 0.02, -0.02, 0.01, 0.03, -0.01, 0.02],
            "finance_close": range(100, 108),
        }
    )

    result = evaluate_feature_sets_purged(
        frame,
        {"finance": ["finance_close"]},
        min_train_rows=4,
        test_rows=2,
        model_seed=7,
        random_forest_estimators=10,
    )

    first_fold = result.predictions.loc[result.predictions["fold"].eq(1)]
    assert first_fold["training_rows"].unique().tolist() == [3]
    assert pd.to_datetime(first_fold["training_target_end_max"], utc=True).max() < cutoffs[4]


def _prediction_rows(*, final: bool = False) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    actual = [0.01, -0.02, 0.03, -0.01] if not final else [0.02, -0.03]
    folds = [1, 1, 2, 2] if not final else [1, 1]
    start = "2022-05-06" if final else "2021-05-07"
    cutoffs = pd.date_range(start, periods=len(actual), freq="7D", tz="UTC")
    expert_predictions = {
        "financial_expert": actual,
        "agro_expert": [0.0] * len(actual),
        "satellite_expert": [-value for value in actual],
    }
    for feature_set, predictions in expert_predictions.items():
        for fold, cutoff, target, prediction in zip(
            folds, cutoffs, actual, predictions, strict=True
        ):
            rows.append(
                {
                    "fold": fold,
                    "feature_set": feature_set,
                    "model": "ridge",
                    "feature_cutoff": cutoff,
                    "target_end": cutoff + pd.Timedelta(days=3),
                    "target_return": target,
                    "prediction": prediction,
                }
            )
    return pd.DataFrame(rows)


def test_stack_expert_predictions_uses_prior_fold_meta_training() -> None:
    result = stack_expert_predictions(
        _prediction_rows(),
        _prediction_rows(final=True),
        expert_feature_sets=("financial_expert", "agro_expert", "satellite_expert"),
        base_models=("ridge",),
    )

    assert set(result.development_predictions["fold"]) == {2}
    assert result.development_predictions["prediction"].tolist() == pytest.approx(
        [0.03, -0.01], abs=1e-6
    )
    assert result.final_predictions["prediction"].tolist() == pytest.approx(
        [0.02, -0.03], abs=1e-6
    )
    final_weights = result.weights.loc[result.weights["scope"].eq("final")]
    assert final_weights["weight"].sum() == pytest.approx(1.0)
    assert (final_weights["weight"] >= 0).all()


def test_stack_expert_predictions_purges_unavailable_meta_targets() -> None:
    development = _prediction_rows()
    fold_two_cutoff = development.loc[development["fold"].eq(2), "feature_cutoff"].min()
    development.loc[development["fold"].eq(1), "target_end"] = (
        fold_two_cutoff + pd.Timedelta(days=1)
    )
    third = development.loc[development["fold"].eq(2)].copy()
    third["fold"] = 3
    third["feature_cutoff"] = third["feature_cutoff"] + pd.Timedelta(days=14)
    third["target_end"] = third["feature_cutoff"] + pd.Timedelta(days=3)
    development = pd.concat([development, third], ignore_index=True)

    result = stack_expert_predictions(
        development,
        _prediction_rows(final=True),
        expert_feature_sets=("financial_expert", "agro_expert", "satellite_expert"),
        base_models=("ridge",),
    )

    assert set(result.development_predictions["fold"]) == {3}


def test_stack_expert_predictions_rejects_target_mismatch() -> None:
    development = _prediction_rows()
    development.loc[
        development["feature_set"].eq("satellite_expert"), "target_return"
    ] *= -1

    with pytest.raises(EnsembleError, match="target"):
        stack_expert_predictions(
            development,
            _prediction_rows(final=True),
            expert_feature_sets=("financial_expert", "agro_expert", "satellite_expert"),
            base_models=("ridge",),
        )


def test_decision_policy_applies_cost_threshold_and_reports_opportunity_returns() -> None:
    predictions = pd.DataFrame(
        {
            "feature_cutoff": _cutoffs()[:4],
            "target_return": [0.02, -0.01, 0.005, -0.02],
            "prediction": [0.01, -0.02, 0.0005, 0.0],
        }
    )

    result = evaluate_decision_policy(predictions, round_trip_cost_bps=10.0)

    assert result.opportunities["position"].tolist() == [1, -1, 0, 0]
    assert result.opportunities["net_opportunity_return"].tolist() == pytest.approx(
        [0.019, 0.009, 0.0, 0.0]
    )
    assert result.metrics["trades"] == 2
    assert result.metrics["trade_rate"] == pytest.approx(0.5)
    assert result.metrics["mean_net_opportunity_return"] == pytest.approx(0.007)


def test_ensemble_run_seal_rejects_later_artifact_tampering(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "tables").mkdir(parents=True)
    (run / "manifests").mkdir()
    (run / "research_summary.json").write_text(
        json.dumps(
            {
                "status": "completed_checksum_sealed",
                "scientific_status": "posthoc_exploratory_extension",
                "parent_run": "experiments/final-exploratory-proxy-v8",
                "horizons_trading_days": [1, 3, 5, 10, 20],
            }
        ),
        encoding="utf-8",
    )
    (run / "tables/predictions.csv").write_text("prediction\n0.1\n", encoding="utf-8")

    seal_ensemble_run(run)

    verified = verify_ensemble_run(run)
    assert verified["verified_artifacts"] == 2
    (run / "tables/predictions.csv").write_text("prediction\n9.9\n", encoding="utf-8")
    with pytest.raises(EnsembleError, match="checksum"):
        verify_ensemble_run(run)
