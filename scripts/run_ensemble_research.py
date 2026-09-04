"""Run the post-hoc financial/agro/satellite expert-mixture research extension."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from aicrops.baselines import evaluate_baselines, fit_baseline_models
from aicrops.ensemble import (
    FINANCIAL_DYNAMICS,
    add_financial_dynamics,
    evaluate_decision_policy,
    evaluate_feature_sets_purged,
    seal_ensemble_run,
    stack_expert_predictions,
    verify_ensemble_run,
)
from aicrops.final_validation import installed_package_environment
from aicrops.publication import (
    FINANCE_CALENDAR_FEATURES,
    SATELLITE_INDEX_FEATURES,
    WEATHER_USDA_FEATURES,
    split_development_and_final,
)
from aicrops.uncertainty import paired_block_bootstrap_rmse

RUN_ID = "exploratory-expert-mixture-v3"
PARENT_RUN = Path("experiments/final-exploratory-proxy-v8")
FINAL_OUTPUT = Path("experiments") / RUN_ID
STAGING = Path("experiments") / f".{RUN_ID}.staging"
CONFIG_PATH = Path("config/ensemble_research.yaml")
WEEKLY_HISTORY_PATH = Path("data/datasets/research_proxy_weekly_2017_2025.csv")
MODEL_SEED = 1729
RF_ESTIMATORS = 300
RF_MIN_LEAF = 3
RF_JOBS = -1
MIN_TRAIN_ROWS = 60
TEST_ROWS = 14
BOOTSTRAP_REPETITIONS = 2_000
BLOCK_SIZE = 4
EXPERTS = ("financial_expert", "agro_expert", "satellite_expert")
BASE_MODELS = ("ridge", "lasso", "random_forest")
COSTS_BPS = (0.0, 5.0, 10.0, 25.0)


def main() -> None:
    """Train experts, stack out-of-fold predictions, evaluate decisions, and seal artifacts."""
    parser = argparse.ArgumentParser(description="Deprecated exploratory Yahoo-proxy extension")
    parser.add_argument("--legacy-exploratory", action="store_true")
    args = parser.parse_args()
    if not args.legacy_exploratory:
        raise RuntimeError(
            "DEPRECATED: this post-hoc Yahoo-proxy ensemble is exploratory only; "
            "it cannot be used as confirmatory/final/publication analysis."
        )
    if FINAL_OUTPUT.exists():
        raise RuntimeError(f"refusing to overwrite immutable ensemble run: {FINAL_OUTPUT}")
    if STAGING.exists():
        raise RuntimeError(f"unresolved ensemble staging directory: {STAGING}")
    _verify_parent_inputs(PARENT_RUN)
    config = _read_yaml(CONFIG_PATH)
    directories = {
        name: STAGING / name
        for name in ("data", "tables", "models", "figures", "manifests", "logs", "paper")
    }
    for directory in directories.values():
        directory.mkdir(parents=True)

    panel = pd.read_csv(PARENT_RUN / "data/audited_multihorizon_panel.csv")
    weekly_history = pd.read_csv(WEEKLY_HISTORY_PATH)
    panel = add_financial_dynamics(panel, weekly_history)
    incomplete = panel.loc[:, list(FINANCIAL_DYNAMICS)].isna().any(axis=1)
    excluded_rows = int(incomplete.sum())
    panel = panel.loc[~incomplete].copy().reset_index(drop=True)
    feature_sets = _feature_sets(panel)
    panel.to_csv(directories["data"] / "expert_mixture_panel.csv", index=False)

    development_base: list[pd.DataFrame] = []
    final_base: list[pd.DataFrame] = []
    comparison_predictions: list[pd.DataFrame] = []
    weight_tables: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    uncertainty_rows: list[dict[str, Any]] = []
    decision_metric_rows: list[dict[str, Any]] = []
    decision_opportunities: list[pd.DataFrame] = []
    model_manifest: list[dict[str, Any]] = []

    for horizon in (1, 3, 5, 10, 20):
        frame = panel.loc[panel["horizon_trading_days"].eq(horizon)].copy()
        development, final = split_development_and_final(frame, (2024, 2025))
        development_result = evaluate_feature_sets_purged(
            development,
            feature_sets,
            min_train_rows=MIN_TRAIN_ROWS,
            test_rows=TEST_ROWS,
            model_seed=MODEL_SEED,
            random_forest_jobs=RF_JOBS,
            random_forest_estimators=RF_ESTIMATORS,
            random_forest_min_samples_leaf=RF_MIN_LEAF,
        )
        development_prediction = development_result.predictions.copy()
        development_prediction.insert(0, "horizon_trading_days", horizon)
        development_base.append(development_prediction)

        combined = pd.concat([development, final]).sort_values("feature_cutoff")
        horizon_final: list[pd.DataFrame] = []
        for expert, columns in feature_sets.items():
            result = evaluate_baselines(
                combined,
                columns,
                test_rows=len(final),
                model_seed=MODEL_SEED,
                random_forest_jobs=RF_JOBS,
                random_forest_estimators=RF_ESTIMATORS,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            )
            prediction = result.predictions.copy()
            prediction.insert(0, "horizon_trading_days", horizon)
            prediction.insert(1, "fold", 1)
            prediction.insert(2, "feature_set", expert)
            target_end_by_cutoff = final.assign(
                feature_cutoff=pd.to_datetime(final["feature_cutoff"], utc=True)
            ).set_index("feature_cutoff")["target_end"]
            prediction["target_end"] = pd.to_datetime(
                prediction["feature_cutoff"], utc=True
            ).map(target_end_by_cutoff)
            horizon_final.append(prediction)
            final_base.append(prediction)
        final_prediction = pd.concat(horizon_final, ignore_index=True)

        stacked = stack_expert_predictions(
            development_prediction,
            final_prediction,
            expert_feature_sets=EXPERTS,
            base_models=BASE_MODELS,
        )
        weights = stacked.weights.copy()
        weights.insert(0, "horizon_trading_days", horizon)
        weight_tables.append(weights)

        development_experts = _average_experts(development_prediction)
        development_keys = stacked.development_predictions.loc[:, ["fold", "feature_cutoff"]]
        development_experts = development_experts.merge(
            development_keys, on=["fold", "feature_cutoff"], how="inner", validate="many_to_one"
        )
        development_stack = stacked.development_predictions.copy()
        development_stack["system"] = "stacked_ensemble"
        final_experts = _average_experts(final_prediction)
        final_stack = stacked.final_predictions.copy()
        final_stack["system"] = "stacked_ensemble"

        for scope, table in (
            ("development_nested_oof", pd.concat([development_experts, development_stack])),
            ("retrospective_2024_2025", pd.concat([final_experts, final_stack])),
        ):
            table = table.copy()
            table.insert(0, "scope", scope)
            table.insert(1, "horizon_trading_days", horizon)
            comparison_predictions.append(table)
            for system, system_rows in table.groupby("system", sort=False):
                metric_rows.append(
                    {
                        "scope": scope,
                        "horizon_trading_days": horizon,
                        "system": system,
                        **_metrics(system_rows),
                    }
                )
                for cost_bps in COSTS_BPS:
                    decision = evaluate_decision_policy(
                        system_rows, round_trip_cost_bps=cost_bps
                    )
                    decision_frame = decision.opportunities.copy()
                    decision_opportunities.append(decision_frame)
                    decision_metric_rows.append(
                        {
                            "scope": scope,
                            "horizon_trading_days": horizon,
                            "system": system,
                            "round_trip_cost_bps": cost_bps,
                            **decision.metrics,
                        }
                    )
            uncertainty_rows.extend(_uncertainty_rows(table, scope, horizon))

        for expert, columns in feature_sets.items():
            models = fit_baseline_models(
                frame,
                columns,
                model_seed=MODEL_SEED,
                random_forest_jobs=RF_JOBS,
                random_forest_estimators=RF_ESTIMATORS,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            )
            for model_name, model in models.items():
                relative = Path(f"horizon_{horizon}") / expert / f"{model_name}.joblib"
                path = directories["models"] / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, path)
                model_manifest.append(
                    {
                        "horizon_trading_days": horizon,
                        "expert": expert,
                        "model": model_name,
                        "features": columns,
                        "training_rows": len(frame),
                        "training_scope": "post_evaluation_refit_all_2017_2025_rows",
                        "path": path.relative_to(STAGING).as_posix(),
                    }
                )
        final_weight_rows = weights.loc[weights["scope"].eq("final")]
        joblib.dump(
            {
                "experts": list(EXPERTS),
                "weights": final_weight_rows.set_index("expert")["weight"].to_dict(),
                "status": "post_evaluation_refit_weights_from_development_oof_only",
            },
            directories["models"] / f"horizon_{horizon}_stacker.joblib",
        )

    development_base_table = pd.concat(development_base, ignore_index=True)
    final_base_table = pd.concat(final_base, ignore_index=True)
    comparison_table = pd.concat(comparison_predictions, ignore_index=True)
    weights_table = pd.concat(weight_tables, ignore_index=True)
    metrics_table = pd.DataFrame(metric_rows)
    uncertainty_table = pd.DataFrame(uncertainty_rows)
    decision_metrics_table = pd.DataFrame(decision_metric_rows)
    decision_table = pd.concat(decision_opportunities, ignore_index=True)

    development_base_table.to_csv(
        directories["tables"] / "development_base_predictions.csv", index=False
    )
    final_base_table.to_csv(
        directories["tables"] / "retrospective_base_predictions.csv", index=False
    )
    comparison_table.to_csv(
        directories["tables"] / "expert_and_ensemble_predictions.csv", index=False
    )
    weights_table.to_csv(directories["tables"] / "stacking_weights.csv", index=False)
    metrics_table.to_csv(directories["tables"] / "forecast_metrics.csv", index=False)
    uncertainty_table.to_csv(directories["tables"] / "paired_uncertainty.csv", index=False)
    decision_metrics_table.to_csv(
        directories["tables"] / "decision_sensitivity_metrics.csv", index=False
    )
    decision_table.to_csv(directories["tables"] / "decision_opportunities.csv", index=False)
    (directories["manifests"] / "models.json").write_text(
        json.dumps({"models": model_manifest}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_figures(metrics_table, weights_table, decision_metrics_table, directories["figures"])
    _write_paper_bundle(
        metrics_table,
        uncertainty_table,
        weights_table,
        decision_metrics_table,
        directories["paper"],
    )
    _write_reproducibility(config, directories["manifests"])
    summary = _summary(panel, excluded_rows, metrics_table, weights_table)
    (STAGING / "research_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (STAGING / "ARTIFACT_GUIDE.md").write_text(_artifact_guide(summary), encoding="utf-8")
    (directories["logs"] / "run.log").write_text(
        f"run_id={RUN_ID}\ncompleted_utc={datetime.now(UTC).isoformat()}\n", encoding="utf-8"
    )
    seal_ensemble_run(STAGING)
    verify_ensemble_run(STAGING)
    STAGING.replace(FINAL_OUTPUT)
    print(json.dumps(summary, sort_keys=True))
    print(f"output={FINAL_OUTPUT.resolve()}")


def _feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    financial = [*FINANCE_CALENDAR_FEATURES, *FINANCIAL_DYNAMICS]
    agro = [*financial, *WEATHER_USDA_FEATURES]
    satellite = [*agro, *SATELLITE_INDEX_FEATURES]
    required = set(satellite)
    if missing := required.difference(panel.columns):
        raise RuntimeError(f"ensemble panel is missing features: {sorted(missing)}")
    return {
        "financial_expert": financial,
        "agro_expert": agro,
        "satellite_expert": satellite,
    }


def _average_experts(predictions: pd.DataFrame) -> pd.DataFrame:
    selected = predictions.loc[predictions["model"].isin(BASE_MODELS)].copy()
    averaged = selected.groupby(
        ["fold", "feature_set", "feature_cutoff", "target_end", "target_return"],
        sort=False,
        as_index=False,
    ).agg(prediction=("prediction", "mean"))
    averaged = averaged.rename(columns={"feature_set": "system"})
    return pd.DataFrame(averaged)


def _metrics(rows: pd.DataFrame) -> dict[str, float | int]:
    actual = rows["target_return"].to_numpy(dtype=float)
    predicted = rows["prediction"].to_numpy(dtype=float)
    error = actual - predicted
    denominator = float(np.sum(actual**2))
    return {
        "rows": len(rows),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "oos_r2": float(1.0 - np.sum(error**2) / denominator) if denominator else float("nan"),
        "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
    }


def _uncertainty_rows(table: pd.DataFrame, scope: str, horizon: int) -> list[dict[str, Any]]:
    stack = table.loc[table["system"].eq("stacked_ensemble")].sort_values("feature_cutoff")
    rows: list[dict[str, Any]] = []
    for expert in EXPERTS:
        control = table.loc[table["system"].eq(expert)].sort_values("feature_cutoff")
        if not control[["fold", "feature_cutoff", "target_return"]].reset_index(drop=True).equals(
            stack[["fold", "feature_cutoff", "target_return"]].reset_index(drop=True)
        ):
            raise RuntimeError(f"paired uncertainty mismatch: {scope} {horizon} {expert}")
        seasons = pd.to_datetime(stack["feature_cutoff"], utc=True).dt.year.to_numpy()
        result = paired_block_bootstrap_rmse(
            stack["target_return"].to_numpy(dtype=float),
            control["prediction"].to_numpy(dtype=float),
            stack["prediction"].to_numpy(dtype=float),
            block_size=BLOCK_SIZE,
            repetitions=BOOTSTRAP_REPETITIONS,
            seed=MODEL_SEED + horizon,
            season_labels=seasons,
        )
        rows.append(
            {
                "scope": scope,
                "horizon_trading_days": horizon,
                "comparison": f"stacked_ensemble_minus_{expert}",
                "rmse_delta": result.rmse_delta,
                "confidence_low": result.confidence_low,
                "confidence_high": result.confidence_high,
                "repetitions": result.repetitions,
                "block_size": result.block_size,
            }
        )
    return rows


def _write_figures(
    metrics: pd.DataFrame,
    weights: pd.DataFrame,
    decisions: pd.DataFrame,
    output: Path,
) -> None:
    for scope in metrics["scope"].unique():
        frame = metrics.loc[metrics["scope"].eq(scope)]
        figure, axis = plt.subplots(figsize=(9, 5))
        for system, rows in frame.groupby("system", sort=False):
            axis.plot(rows["horizon_trading_days"], rows["rmse"], marker="o", label=system)
        axis.set(title=f"Forecast RMSE — {scope}", xlabel="Trading-day horizon", ylabel="RMSE")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / f"rmse_{scope}.png", dpi=180)
        plt.close(figure)

    final_weights = weights.loc[weights["scope"].eq("final")]
    pivot = final_weights.pivot(
        index="horizon_trading_days", columns="expert", values="weight"
    ).reindex(columns=list(EXPERTS))
    figure, axis = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", stacked=True, ax=axis)
    axis.set(
        title="Development-trained final stack weights",
        xlabel="Trading-day horizon",
        ylabel="Weight",
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "stacking_weights.png", dpi=180)
    plt.close(figure)

    frame = decisions.loc[
        decisions["scope"].eq("retrospective_2024_2025")
        & decisions["system"].eq("stacked_ensemble")
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    for horizon, rows in frame.groupby("horizon_trading_days", sort=True):
        axis.plot(
            rows["round_trip_cost_bps"],
            rows["mean_net_opportunity_return"],
            marker="o",
            label=f"{horizon}-day",
        )
    axis.axhline(0.0, color="black", linewidth=1)
    axis.set(
        title="Stacked decision opportunity sensitivity (not portfolio P&L)",
        xlabel="Hypothetical round-trip cost (bps)",
        ylabel="Mean net opportunity return",
    )
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "decision_cost_sensitivity.png", dpi=180)
    plt.close(figure)


def _write_paper_bundle(
    metrics: pd.DataFrame,
    uncertainty: pd.DataFrame,
    weights: pd.DataFrame,
    decisions: pd.DataFrame,
    output: Path,
) -> None:
    """Write deterministic manuscript text and journal-ready numeric tables."""
    retrospective = metrics.loc[metrics["scope"].eq("retrospective_2024_2025")].copy()
    development = metrics.loc[metrics["scope"].eq("development_nested_oof")].copy()
    retrospective_pivot = retrospective.pivot(
        index="horizon_trading_days", columns="system", values="rmse"
    )
    development_pivot = development.pivot(
        index="horizon_trading_days", columns="system", values="rmse"
    )
    strict_retrospective_wins = int(
        sum(
            retrospective_pivot.loc[horizon, "stacked_ensemble"]
            < retrospective_pivot.loc[horizon, list(EXPERTS)].min()
            for horizon in retrospective_pivot.index
        )
    )
    satellite_zero_horizons = int(
        weights.loc[
            weights["scope"].eq("final") & weights["expert"].eq("satellite_expert"),
            "weight",
        ]
        .eq(0.0)
        .sum()
    )
    manuscript = f"""# A Leakage-Safe Expert Mixture for Corn-Futures-Proxy Forecasting

## Abstract

We evaluated a small-sample mixture of financial, weather/USDA, and Sentinel-2 experts for
forecasting 1-, 3-, 5-, 10-, and 20-trading-day returns of Yahoo Finance `ZC=F`. Weekly financial
dynamics were constructed only from observations available by each cutoff. Base learners were
Ridge, Lasso, and Random Forest models, averaged within each expert. Training labels whose target
ended on or after a test cutoff were purged. Nonnegative unit-sum stack weights were estimated only
from prior out-of-fold development predictions. The stack achieved a strict retrospective RMSE win
over every single expert at {strict_retrospective_wins} of five horizons. Development-trained
weights assigned the Sentinel expert zero weight at {satellite_zero_horizons} of five horizons.
These results do not establish stable satellite value. Because 2024--2025 had already been opened,
the analysis is post-hoc exploratory rather than confirmatory.

## Data and methods

The parent dataset combines Yahoo `ZC=F`, Open-Meteo, USDA Crop Progress, USDA ESMIS, and
Sentinel-2 summaries for Iowa, Illinois, Nebraska, and Minnesota over 2017--2025. The outcome is an
unofficial provider-managed continuous-contract proxy, not official CME settlement or a
contract-specific executable return. Development uses 2017--2023; 2024--2025 is retained only as
an already-opened retrospective period.

The financial expert contains price level, calendar terms, and 1-, 2-, and 4-week log-price
dynamics plus four-week volatility. The agro expert adds weather and USDA variables. The satellite
expert adds spectral indices while excluding acquisition and coverage diagnostics. Each expert is
the equal-weight mean of Ridge, Lasso, and Random Forest predictions. Separate stacks are fit for
each horizon under nonnegative weights constrained to sum to one. Nested expanding-window
cross-fitting and target-end purging prevent base- and meta-label look-ahead.

Signal outcomes apply a fixed long/flat/short rule under 0, 5, 10, and 25 basis-point hypothetical
cost thresholds. They are overlapping opportunity sensitivities, not portfolio P&L: the target
starts from a close already used at the cutoff, and Yahoo does not supply executable contract,
roll, bid/ask, or official-settlement information.

## Results

The nested development stack did not provide stable improvement across horizons. The final
development-only stack collapsed to the financial expert at 1, 3, and 20 days; used mostly the
financial expert at 10 days; and used mostly the agro expert at 5 days. Sentinel received zero
weight at every horizon. In the opened 2024--2025 period, the financial expert had the lowest RMSE
at 1, 3, and 5 days, the stack had the lowest RMSE at 10 days, and the satellite expert had the
lowest RMSE at 20 days. The isolated 20-day retrospective result was not selected by development
and therefore does not establish a stable satellite contribution.

Season-aware paired moving-block intervals mostly crossed zero. The development stack was worse
than the agro expert at 5 days, while it was better than agro and satellite experts at 20 days;
these contrasts coexist with no satellite weight in the frozen final stack and do not support a
general satellite advantage.

## Discussion and limitations

The constrained mixture behaved primarily as a safeguard against adding unstable data modalities,
not as a consistently superior predictor. The sample is small, expert predictions are correlated,
and long-horizon outcomes overlap. The 2024--2025 period was observed before this extension was
designed. Historical source availability is retrospective, statewide Sentinel aggregation is a
sensitivity design, and the price target is neither official nor directly executable. No causal,
confirmatory, contract-specific, profitability, or deployable-trading claim is warranted.

## Reproducibility and prospective confirmation

The immutable run includes the exact panel, predictions, metrics, uncertainty intervals, fitted
models, figures, environment identities, input hashes, and artifact checksums. A prospective test
requires freezing this architecture before collecting untouched 2026-or-later outcomes and
rebuilding entry-to-exit returns from a tradable next-close or official-settlement contract ledger.
"""
    (output / "MANUSCRIPT_EXTENSION.md").write_text(manuscript, encoding="utf-8")
    metrics.to_latex(output / "forecast_metrics.tex", index=False, float_format="%.6f")
    uncertainty.to_latex(
        output / "paired_uncertainty.tex", index=False, float_format="%.6f"
    )
    weights.to_latex(output / "stacking_weights.tex", index=False, float_format="%.6f")
    decisions.to_latex(
        output / "decision_sensitivity_metrics.tex", index=False, float_format="%.6f"
    )
    paper_summary = {
        "strict_retrospective_stack_wins": strict_retrospective_wins,
        "satellite_zero_weight_horizons": satellite_zero_horizons,
        "development_rmse": development_pivot.reset_index().to_dict(orient="records"),
        "retrospective_rmse": retrospective_pivot.reset_index().to_dict(orient="records"),
        "claims": {
            "post_hoc_exploratory": True,
            "opened_final_period": True,
            "unofficial_proxy": True,
            "not_executable_profitability_evidence": True,
        },
    }
    (output / "paper_summary.json").write_text(
        json.dumps(paper_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_reproducibility(config: dict[str, Any], output: Path) -> None:
    paths = [
        CONFIG_PATH,
        Path("src/aicrops/ensemble.py"),
        Path("scripts/run_ensemble_research.py"),
        WEEKLY_HISTORY_PATH,
        PARENT_RUN / "manifests/artifact_inventory.json",
    ]
    document = {
        "config": config,
        "files": [
            {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in paths
        ],
        "packages": installed_package_environment(),
        "git_commit": _git(["rev-parse", "HEAD"]).strip(),
        "git_dirty_paths": [
            line[3:].strip()
            for line in _git(["status", "--porcelain"]).splitlines()
            if len(line) > 3
        ],
        "python": sys.version,
        "platform": platform.platform(),
    }
    (output / "reproducibility.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _summary(
    panel: pd.DataFrame,
    excluded_rows: int,
    metrics: pd.DataFrame,
    weights: pd.DataFrame,
) -> dict[str, Any]:
    retrospective = metrics.loc[metrics["scope"].eq("retrospective_2024_2025")]
    best = retrospective.loc[retrospective.groupby("horizon_trading_days")["rmse"].idxmin()]
    final_weights = weights.loc[weights["scope"].eq("final")]
    best_records = best.to_dict(orient="records")
    weight_records = final_weights.to_dict(orient="records")
    return {
        "run_id": RUN_ID,
        "status": "completed_checksum_sealed",
        "scientific_status": "posthoc_exploratory_extension",
        "parent_run": PARENT_RUN.as_posix(),
        "target_status": "yahoo_continuous_proxy_not_official_settlement",
        "horizons_trading_days": [1, 3, 5, 10, 20],
        "panel_rows": len(panel),
        "excluded_incomplete_financial_history_rows": excluded_rows,
        "experts": list(EXPERTS),
        "base_models": list(BASE_MODELS),
        "stacking": "nested_oof_nonnegative_unit_sum_least_squares",
        "retrospective_best_system_by_horizon": {
            str(int(row["horizon_trading_days"])): str(row["system"])
            for row in best_records
        },
        "final_weights": [
            {
                "horizon_trading_days": int(row["horizon_trading_days"]),
                "expert": str(row["expert"]),
                "weight": float(row["weight"]),
            }
            for row in weight_records
        ],
        "decision_status": "overlapping_opportunity_cost_sensitivity_not_portfolio_backtest",
        "opened_final_period": True,
        "target_execution_status": "not_executable_entry_return",
        "profitability_evidence": False,
        "confirmatory_claim_allowed": False,
        "tradable_claim_allowed": False,
    }


def _artifact_guide(summary: dict[str, Any]) -> str:
    return f"""# Expert-Mixture Artifact Guide

This immutable run is a **post-hoc exploratory extension** of
`experiments/final-exploratory-proxy-v8`. The 2024--2025 outcomes were already opened before this
architecture was proposed, so they are retrospective evidence and not a fresh confirmatory holdout.

- `data/expert_mixture_panel.csv`: cutoff-safe common panel plus weekly price dynamics.
- `tables/development_base_predictions.csv`: base-model development OOF predictions.
- `tables/retrospective_base_predictions.csv`: 2024--2025 retrospective base predictions.
- `tables/expert_and_ensemble_predictions.csv`: equal-model experts and nested stacked ensemble.
- `tables/forecast_metrics.csv`: paired forecast metrics.
- `tables/paired_uncertainty.csv`: season-aware paired RMSE-delta intervals.
- `tables/stacking_weights.csv`: nonnegative unit-sum weights fit without meta-level look-ahead.
- `tables/decision_opportunities.csv`: long/flat/short opportunity outcomes.
- `tables/decision_sensitivity_metrics.csv`: hypothetical cost sensitivities; not portfolio P&L.
- `models/`: reusable post-evaluation expert models and development-trained stackers.
- `figures/`: paper-ready RMSE, weight, and cost-sensitivity figures.
- `paper/`: manuscript extension, LaTeX tables, and machine-readable paper summary.
- `manifests/`: model, reproducibility, and exact artifact-checksum inventories.

Panel rows: {summary['panel_rows']}. No official-settlement, contract-specific, tradable, or
confirmatory claim is supported by this run.
"""


def _read_yaml(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise RuntimeError(f"configuration is invalid: {path}")
    return document


def _verify_parent_inputs(parent: Path) -> None:
    """Replay the immutable parent artifacts and every recorded transitive input hash."""
    root = parent.resolve(strict=True)
    inventory = json.loads(
        (root / "manifests/artifact_inventory.json").read_text(encoding="utf-8")
    )
    rows = inventory.get("artifacts") if isinstance(inventory, dict) else None
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("parent artifact inventory is invalid")
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("parent artifact inventory row is invalid")
        relative, byte_count, digest = row.get("path"), row.get("bytes"), row.get("sha256")
        if not isinstance(relative, str) or ".." in Path(relative).parts:
            raise RuntimeError("parent artifact path is invalid")
        path = (root / relative).resolve(strict=False)
        if (
            root not in path.parents
            or not path.is_file()
            or path.stat().st_size != byte_count
            or _sha256(path) != digest
        ):
            raise RuntimeError(f"parent artifact identity changed: {relative}")
    repository = Path.cwd().resolve(strict=True)
    for manifest_name, row_key in (
        ("reproducibility.json", "files"),
        ("source_manifests.json", "verified_sources"),
    ):
        document = json.loads(
            (root / "manifests" / manifest_name).read_text(encoding="utf-8")
        )
        identities = document.get(row_key) if isinstance(document, dict) else None
        if not isinstance(identities, list) or not identities:
            raise RuntimeError(f"parent {manifest_name} has no identities")
        for row in identities:
            if not isinstance(row, dict):
                raise RuntimeError(f"parent {manifest_name} row is invalid")
            relative, digest = row.get("path"), row.get("sha256")
            if not isinstance(relative, str) or ".." in Path(relative).parts:
                raise RuntimeError(f"parent {manifest_name} path is invalid")
            path = (repository / relative).resolve(strict=False)
            if repository not in path.parents or not path.is_file() or _sha256(path) != digest:
                raise RuntimeError(f"parent transitive identity changed: {relative}")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(arguments: list[str]) -> str:
    return subprocess.run(
        ["git", *arguments], check=True, capture_output=True, text=True
    ).stdout


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if STAGING.exists() and not FINAL_OUTPUT.exists():
            (STAGING / "logs").mkdir(parents=True, exist_ok=True)
            (STAGING / "logs/failure.log").write_text(
                f"failed_utc={datetime.now(UTC).isoformat()}\n", encoding="utf-8"
            )
        raise
