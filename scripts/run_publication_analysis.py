"""Deprecated Yahoo-proxy exploratory analysis; never confirmatory publication authority."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aicrops.baselines import evaluate_baselines
from aicrops.importance import walk_forward_permutation_importance
from aicrops.research_config import load_research_config
from aicrops.research_results import summarize_paired_satellite_value
from aicrops.satellite_panel import attach_satellite_features
from aicrops.walk_forward import evaluate_feature_sets


def main() -> None:
    """Verify inputs, train paired models, and persist paper-oriented outputs."""
    parser = argparse.ArgumentParser(description="Deprecated Yahoo-proxy exploratory runner")
    parser.add_argument("--legacy-exploratory", action="store_true")
    args = parser.parse_args()
    if not args.legacy_exploratory:
        raise RuntimeError(
            "DEPRECATED: Yahoo ZC=F proxy analysis is exploratory only. "
            "Use scripts/run_confirmatory_research.py for confirmatory work."
        )
    config = load_research_config("config/research_proxy.yaml")
    output = Path("experiments/satellite-multihorizon-publication-v2")
    if output.exists():
        raise RuntimeError(f"refusing to overwrite existing analysis: {output}")
    output.mkdir(parents=True)
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir()
    figures.mkdir()

    sentinel_manifest_path = Path(
        "data/metadata/research_proxy_sentinel_collection.json"
    )
    manifest = json.loads(sentinel_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("failures"):
        raise RuntimeError("Sentinel collection manifest contains failures")
    artifacts = manifest.get("artifacts", [])
    if len(artifacts) != len(config.study.seasons) * len(config.study.states):
        raise RuntimeError("Sentinel collection is not complete for every state-season")
    sentinel_frames = []
    for artifact in artifacts:
        path = Path(artifact["path"])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != artifact["sha256"]:
            raise RuntimeError(f"Sentinel checksum mismatch: {path}")
        sentinel_frames.append(pd.read_csv(path))
    sentinel = pd.concat(sentinel_frames, ignore_index=True)
    base_panel = pd.read_csv(
        "data/datasets/research_proxy_multihorizon_2017_2025.csv"
    )
    cutoff_dates = pd.to_datetime(base_panel["feature_cutoff"], utc=True).dt.normalize()
    crop_dates = pd.to_datetime(
        base_panel["crop_progress_observation_date"], utc=True
    ).dt.normalize()
    crop_age = cutoff_dates - crop_dates
    base_panel = base_panel.loc[
        crop_age.between(pd.Timedelta(0), pd.Timedelta(days=14))
        & cutoff_dates.dt.year.eq(crop_dates.dt.year)
    ].copy()
    panel = attach_satellite_features(base_panel, sentinel)
    satellite_columns = [
        "satellite_ndvi_mean",
        "satellite_evi_mean",
        "satellite_ndwi_mean",
        "satellite_red_edge_ndvi_mean",
        "satellite_scene_count",
        "satellite_valid_pixel_count",
    ]
    complete = panel.loc[
        panel["satellite_state_count"].eq(len(config.study.states))
        & panel[satellite_columns].notna().all(axis=1)
    ].copy()
    if complete.empty:
        raise RuntimeError("no complete four-state satellite rows remain")
    complete.to_csv(output / "audited_multihorizon_panel.csv", index=False)
    coverage = (
        complete.assign(
            season=pd.to_datetime(complete["feature_cutoff"], utc=True).dt.year
        )
        .groupby(["season", "horizon_trading_days"], as_index=False)
        .agg(
            rows=("feature_cutoff", "size"),
            first_cutoff=("feature_cutoff", "min"),
            last_cutoff=("feature_cutoff", "max"),
            mean_state_count=("satellite_state_count", "mean"),
            mean_scene_count=("satellite_scene_count", "mean"),
            mean_valid_pixels=("satellite_valid_pixel_count", "mean"),
        )
    )
    coverage.to_csv(tables / "coverage.csv", index=False)

    conventional = [
        "finance_close",
        "week_sin",
        "week_cos",
        "weather_tmax_c_mean",
        "weather_precip_mm_sum",
        "crop_progress_pct_mean",
    ]
    feature_sets = {
        "conventional": conventional,
        "satellite_augmented": [*conventional, *satellite_columns],
    }
    prediction_frames = []
    metric_frames = []
    importance_frames = []
    final_prediction_frames = []
    final_metric_frames = []
    for horizon in config.study.horizons_trading_days:
        frame = complete.loc[complete["horizon_trading_days"].eq(horizon)].copy()
        result = evaluate_feature_sets(
            frame,
            feature_sets,
            min_train_rows=80,
            test_rows=20,
        )
        predictions = result.predictions.copy()
        predictions.insert(0, "horizon_trading_days", horizon)
        prediction_frames.append(predictions)
        metrics = result.metrics.copy()
        metrics.insert(0, "horizon_trading_days", horizon)
        metric_frames.append(metrics)
        importance = walk_forward_permutation_importance(
            frame,
            feature_sets["satellite_augmented"],
            min_train_rows=80,
            test_rows=20,
            repetitions=20,
            seed=config.evaluation.model_seeds[0],
        )
        importance.insert(0, "horizon_trading_days", horizon)
        importance_frames.append(importance)

        years = pd.to_datetime(frame["feature_cutoff"], utc=True).dt.year
        final_test_rows = int(years.isin(config.evaluation.final_test_seasons).sum())
        if final_test_rows <= 0 or final_test_rows >= len(frame):
            raise RuntimeError(f"invalid final holdout for horizon {horizon}")
        for feature_set, columns in feature_sets.items():
            final_result = evaluate_baselines(frame, columns, final_test_rows)
            final_predictions = final_result.predictions.copy()
            final_predictions.insert(0, "horizon_trading_days", horizon)
            final_predictions.insert(1, "feature_set", feature_set)
            final_prediction_frames.append(final_predictions)
            final_metrics = final_result.metrics.copy()
            final_metrics.insert(0, "horizon_trading_days", horizon)
            final_metrics.insert(1, "feature_set", feature_set)
            final_metric_frames.append(final_metrics)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    importance = pd.concat(importance_frames, ignore_index=True)
    final_predictions = pd.concat(final_prediction_frames, ignore_index=True)
    final_metrics = pd.concat(final_metric_frames, ignore_index=True)
    paired = summarize_paired_satellite_value(
        predictions,
        block_size=4,
        repetitions=2_000,
        seed=config.evaluation.model_seeds[0],
    )
    importance_summary = (
        importance.groupby(["horizon_trading_days", "feature"], as_index=False)
        .agg(
            mean_rmse_increase=("rmse_increase", "mean"),
            median_rmse_increase=("rmse_increase", "median"),
            fold_count=("fold", "nunique"),
        )
        .sort_values(
            ["horizon_trading_days", "mean_rmse_increase"],
            ascending=[True, False],
        )
    )
    predictions.to_csv(tables / "walk_forward_predictions.csv", index=False)
    metrics.to_csv(tables / "walk_forward_metrics.csv", index=False)
    paired.to_csv(tables / "paired_satellite_value.csv", index=False)
    importance.to_csv(tables / "permutation_importance_raw.csv", index=False)
    importance_summary.to_csv(tables / "permutation_importance_summary.csv", index=False)
    final_predictions.to_csv(tables / "final_holdout_predictions.csv", index=False)
    final_metrics.to_csv(tables / "final_holdout_metrics.csv", index=False)

    _plot_horizon_curve(paired, figures / "satellite_value_by_horizon.png")
    _plot_importance(importance_summary, figures / "satellite_importance.png")
    improved = paired.loc[paired["confidence_high"] < 0]
    worsened = paired.loc[paired["confidence_low"] > 0]
    summary = {
        "config_sha256": config.identity_sha256,
        "official_settlement": False,
        "target_status": "exploratory_yahoo_provider_managed_continuous_proxy",
        "satellite_status": "retrospective_current_archive_not_realtime",
        "panel_rows": len(complete),
        "rows_by_horizon": {
            str(key): int(value)
            for key, value in complete.groupby("horizon_trading_days").size().items()
        },
        "paired_comparisons": len(paired),
        "comparisons_ci_below_zero": len(improved),
        "comparisons_ci_above_zero": len(worsened),
        "interpretation_rule": (
            "Negative RMSE delta favors satellite augmentation; intervals crossing zero "
            "are inconclusive. Predictive importance is not causal attribution."
        ),
    }
    (output / "research_summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    print(f"output={output}")


def _plot_horizon_curve(frame: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    for model, group in frame.groupby("model"):
        ordered = group.sort_values("horizon_trading_days")
        axis.plot(
            ordered["horizon_trading_days"],
            ordered["rmse_delta"],
            marker="o",
            label=str(model),
        )
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("Forecast horizon (trading days)")
    axis.set_ylabel("RMSE delta: satellite augmented minus conventional")
    axis.set_title("Incremental satellite forecast value by horizon")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_importance(frame: pd.DataFrame, path: Path) -> None:
    satellite = frame.loc[frame["feature"].str.startswith("satellite_")].copy()
    pivot = satellite.pivot(
        index="feature", columns="horizon_trading_days", values="mean_rmse_increase"
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="barh", ax=axis)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_xlabel("Held-out RMSE increase after permutation")
    axis.set_ylabel("Satellite feature")
    axis.set_title("Held-out satellite feature importance by horizon")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    from run_final_research import main as run_final_research

    run_final_research()
