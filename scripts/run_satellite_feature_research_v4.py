"""Run the immutable post-hoc satellite feature-engineering study."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt  # type: ignore[import-not-found]
import numpy as np
import pandas as pd
import yaml

from aicrops.baselines import evaluate_baselines
from aicrops.ensemble import (
    evaluate_feature_sets_purged,
    seal_ensemble_run,
    verify_ensemble_run,
)
from aicrops.final_validation import installed_package_environment
from aicrops.importance import walk_forward_permutation_importance
from aicrops.publication import (
    FINANCE_CALENDAR_FEATURES,
    SATELLITE_INDEX_FEATURES,
    WEATHER_USDA_FEATURES,
    split_development_and_final,
)
from aicrops.satellite_features import (
    ANOMALY_FEATURES,
    CHANGE_FEATURES,
    DISPERSION_FEATURES,
    ENGINEERED_SATELLITE_FEATURES,
    INTERACTION_FEATURES,
    build_engineered_satellite_features,
)
from aicrops.uncertainty import paired_block_bootstrap_rmse

RUN_ID = "posthoc-satellite-features-v4"
PARENT_RUN = Path("experiments/final-exploratory-proxy-v8")
CONFIG_PATH = Path("config/satellite_feature_research_v4.yaml")
STATE_FEATURE_ROOT = Path("data/features/sentinel_state_weekly")
FINAL_OUTPUT = Path("experiments") / RUN_ID
STAGING = Path("experiments") / f".{RUN_ID}.staging"
HORIZONS = (1, 3, 5, 10, 20)
MODEL_SEED = 1729
MIN_TRAIN_ROWS = 40
TEST_ROWS = 10
RF_ESTIMATORS = 300
RF_MIN_LEAF = 3
BLOCK_SIZE = 4
BOOTSTRAP_REPETITIONS = 5_000
IMPORTANCE_REPETITIONS = 20
MODELS = ("ridge", "lasso", "random_forest")
CONTROL = "conventional_controls"


def main() -> None:
    """Build features, run paired ablations, explain the combined model, and seal outputs."""
    if FINAL_OUTPUT.exists():
        raise RuntimeError(f"refusing to overwrite immutable run: {FINAL_OUTPUT}")
    if STAGING.exists():
        raise RuntimeError(f"unresolved staging directory: {STAGING}")
    _verify_parent_artifacts(PARENT_RUN)
    config = _read_yaml(CONFIG_PATH)
    directories = {
        name: STAGING / name
        for name in ("data", "tables", "figures", "paper", "manifests", "logs")
    }
    for directory in directories.values():
        directory.mkdir(parents=True)

    panel = pd.read_csv(PARENT_RUN / "data/audited_multihorizon_panel.csv")
    state_paths = sorted(STATE_FEATURE_ROOT.glob("*.csv"))
    if len(state_paths) != 36:
        raise RuntimeError(f"expected 36 state-season files, found {len(state_paths)}")
    state_weekly = pd.concat([pd.read_csv(path) for path in state_paths], ignore_index=True)
    panel = build_engineered_satellite_features(
        panel, state_weekly, minimum_prior_seasons=2
    )
    complete = panel.loc[:, list(ENGINEERED_SATELLITE_FEATURES)].notna().all(axis=1)
    excluded = panel.loc[~complete, ["feature_cutoff", "horizon_trading_days"]].copy()
    panel = panel.loc[complete].reset_index(drop=True)
    feature_sets = _feature_sets(panel)
    panel.to_csv(directories["data"] / "engineered_satellite_panel.csv", index=False)
    excluded.to_csv(directories["data"] / "excluded_incomplete_history_rows.csv", index=False)

    development_predictions: list[pd.DataFrame] = []
    final_predictions: list[pd.DataFrame] = []
    comparisons: list[dict[str, Any]] = []
    importance_rows: list[pd.DataFrame] = []

    for horizon in HORIZONS:
        frame = panel.loc[panel["horizon_trading_days"].eq(horizon)].copy()
        development, final = split_development_and_final(frame, (2024, 2025))
        development_result = evaluate_feature_sets_purged(
            development,
            feature_sets,
            min_train_rows=MIN_TRAIN_ROWS,
            test_rows=TEST_ROWS,
            model_seed=MODEL_SEED,
            random_forest_jobs=-1,
            random_forest_estimators=RF_ESTIMATORS,
            random_forest_min_samples_leaf=RF_MIN_LEAF,
        )
        development_table = development_result.predictions.copy()
        development_table.insert(0, "scope", "development_nested_oof")
        development_table.insert(1, "horizon_trading_days", horizon)
        development_predictions.append(development_table)

        combined = pd.concat([development, final], ignore_index=True).sort_values("feature_cutoff")
        final_parts: list[pd.DataFrame] = []
        target_end = final.assign(
            feature_cutoff=pd.to_datetime(final["feature_cutoff"], utc=True)
        ).set_index("feature_cutoff")["target_end"]
        for feature_set, columns in feature_sets.items():
            evaluated = evaluate_baselines(
                combined,
                columns,
                test_rows=len(final),
                model_seed=MODEL_SEED,
                random_forest_jobs=-1,
                random_forest_estimators=RF_ESTIMATORS,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            ).predictions.copy()
            evaluated.insert(0, "scope", "retrospective_2024_2025")
            evaluated.insert(1, "horizon_trading_days", horizon)
            evaluated.insert(2, "fold", 1)
            evaluated.insert(3, "feature_set", feature_set)
            evaluated["target_end"] = pd.to_datetime(
                evaluated["feature_cutoff"], utc=True
            ).map(target_end)
            final_parts.append(evaluated)
        final_table = pd.concat(final_parts, ignore_index=True)
        final_predictions.append(final_table)

        for scope_table, scope in (
            (development_table, "development_nested_oof"),
            (final_table, "retrospective_2024_2025"),
        ):
            comparisons.extend(_paired_rows(scope_table, scope, horizon))

        importance = walk_forward_permutation_importance(
            development,
            feature_sets["controls_plus_all_engineered"],
            min_train_rows=MIN_TRAIN_ROWS,
            test_rows=TEST_ROWS,
            repetitions=IMPORTANCE_REPETITIONS,
            seed=MODEL_SEED,
            random_forest_jobs=-1,
            random_forest_estimators=RF_ESTIMATORS,
            random_forest_min_samples_leaf=RF_MIN_LEAF,
        )
        importance.insert(0, "horizon_trading_days", horizon)
        importance_rows.append(importance)

    development_table = pd.concat(development_predictions, ignore_index=True)
    final_table = pd.concat(final_predictions, ignore_index=True)
    comparison_table = pd.DataFrame(comparisons)
    importance_table = pd.concat(importance_rows, ignore_index=True)
    importance_summary = (
        importance_table.groupby(["horizon_trading_days", "feature"], as_index=False)
        .agg(
            mean_rmse_increase=("rmse_increase", "mean"),
            median_rmse_increase=("rmse_increase", "median"),
            folds=("fold", "nunique"),
        )
        .sort_values(["horizon_trading_days", "mean_rmse_increase"], ascending=[True, False])
    )
    metrics = _metric_table(pd.concat([development_table, final_table], ignore_index=True))
    development_table.to_csv(directories["tables"] / "development_predictions.csv", index=False)
    final_table.to_csv(directories["tables"] / "retrospective_predictions.csv", index=False)
    comparison_table.to_csv(directories["tables"] / "paired_comparisons.csv", index=False)
    metrics.to_csv(directories["tables"] / "forecast_metrics.csv", index=False)
    importance_table.to_csv(directories["tables"] / "permutation_importance_raw.csv", index=False)
    importance_summary.to_csv(
        directories["tables"] / "permutation_importance_summary.csv", index=False
    )

    _write_figures(comparison_table, importance_summary, directories["figures"])
    summary = _summary(panel, excluded, comparison_table)
    (STAGING / "research_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_paper(summary, comparison_table, importance_summary, directories["paper"])
    _write_manifests(config, state_paths, directories["manifests"])
    (STAGING / "ARTIFACT_GUIDE.md").write_text(_artifact_guide(summary), encoding="utf-8")
    (directories["logs"] / "run.log").write_text(
        f"run_id={RUN_ID}\ncompleted_utc={datetime.now(UTC).isoformat()}\n",
        encoding="utf-8",
    )
    seal_ensemble_run(STAGING)
    verified = verify_ensemble_run(STAGING)
    STAGING.replace(FINAL_OUTPUT)
    print(json.dumps({**summary, **verified}, sort_keys=True))
    print(f"output={FINAL_OUTPUT.resolve()}")


def _feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    controls = [*FINANCE_CALENDAR_FEATURES, *WEATHER_USDA_FEATURES]
    levels = [*controls, *SATELLITE_INDEX_FEATURES]
    feature_sets = {
        CONTROL: controls,
        "controls_plus_indices": levels,
        "controls_plus_changes": [*levels, *CHANGE_FEATURES],
        "controls_plus_anomalies": [*levels, *ANOMALY_FEATURES],
        "controls_plus_dispersion": [*levels, *DISPERSION_FEATURES],
        "controls_plus_interactions": [*levels, *INTERACTION_FEATURES],
        "controls_plus_all_engineered": [*levels, *ENGINEERED_SATELLITE_FEATURES],
    }
    required = {column for columns in feature_sets.values() for column in columns}
    if missing := required.difference(panel.columns):
        raise RuntimeError(f"feature panel is missing columns: {sorted(missing)}")
    return feature_sets


def _paired_rows(table: pd.DataFrame, scope: str, horizon: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    key = ["fold", "feature_cutoff", "target_return"]
    for model in MODELS:
        control = table.loc[
            table["feature_set"].eq(CONTROL) & table["model"].eq(model)
        ].sort_values(["fold", "feature_cutoff"])
        for augmented_name in sorted(set(table["feature_set"]) - {CONTROL}):
            augmented = table.loc[
                table["feature_set"].eq(augmented_name) & table["model"].eq(model)
            ].sort_values(["fold", "feature_cutoff"])
            if not control[key].reset_index(drop=True).equals(
                augmented[key].reset_index(drop=True)
            ):
                raise RuntimeError(
                    f"paired rows differ: {scope} {horizon} {model} {augmented_name}"
                )
            actual = control["target_return"].to_numpy(dtype=float)
            control_prediction = control["prediction"].to_numpy(dtype=float)
            augmented_prediction = augmented["prediction"].to_numpy(dtype=float)
            seasons = pd.to_datetime(control["feature_cutoff"], utc=True).dt.year.to_numpy()
            uncertainty = paired_block_bootstrap_rmse(
                actual,
                control_prediction,
                augmented_prediction,
                block_size=BLOCK_SIZE,
                repetitions=BOOTSTRAP_REPETITIONS,
                seed=MODEL_SEED + horizon,
                season_labels=seasons,
            )
            rows.append(
                {
                    "scope": scope,
                    "horizon_trading_days": horizon,
                    "model": model,
                    "control_feature_set": CONTROL,
                    "augmented_feature_set": augmented_name,
                    "paired_rows": len(control),
                    "control_rmse": float(np.sqrt(np.mean((actual - control_prediction) ** 2))),
                    "augmented_rmse": float(np.sqrt(np.mean((actual - augmented_prediction) ** 2))),
                    "rmse_delta": uncertainty.rmse_delta,
                    "confidence_low": uncertainty.confidence_low,
                    "confidence_high": uncertainty.confidence_high,
                    "relative_rmse_change_pct": 100.0
                    * uncertainty.rmse_delta
                    / float(np.sqrt(np.mean((actual - control_prediction) ** 2))),
                }
            )
    return rows


def _metric_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in predictions.groupby(
        ["scope", "horizon_trading_days", "feature_set", "model"], sort=False
    ):
        actual = group["target_return"].to_numpy(dtype=float)
        predicted = group["prediction"].to_numpy(dtype=float)
        error = actual - predicted
        rows.append(
            {
                "scope": keys[0],
                "horizon_trading_days": keys[1],
                "feature_set": keys[2],
                "model": keys[3],
                "rows": len(group),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.mean(np.abs(error))),
                "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
            }
        )
    return pd.DataFrame(rows)


def _summary(
    panel: pd.DataFrame, excluded: pd.DataFrame, comparisons: pd.DataFrame
) -> dict[str, Any]:
    primary = comparisons.loc[
        comparisons["augmented_feature_set"].eq("controls_plus_all_engineered")
    ]
    development = primary.loc[primary["scope"].eq("development_nested_oof")]
    retrospective = primary.loc[primary["scope"].eq("retrospective_2024_2025")]
    return {
        "run_id": RUN_ID,
        "status": "completed_checksum_sealed",
        "scientific_status": "posthoc_exploratory_extension",
        "parent_run": PARENT_RUN.as_posix(),
        "horizons_trading_days": list(HORIZONS),
        "panel_rows": len(panel),
        "excluded_incomplete_history_rows": len(excluded),
        "modeled_seasons": sorted(
            pd.to_datetime(panel["feature_cutoff"], utc=True).dt.year.unique().tolist()
        ),
        "engineered_feature_count": len(ENGINEERED_SATELLITE_FEATURES),
        "development_all_engineered_improvements": int((development["rmse_delta"] < 0).sum()),
        "development_all_engineered_worsenings": int((development["rmse_delta"] > 0).sum()),
        "retrospective_all_engineered_improvements": int((retrospective["rmse_delta"] < 0).sum()),
        "retrospective_all_engineered_worsenings": int((retrospective["rmse_delta"] > 0).sum()),
        "confirmatory_claim_allowed": False,
        "causal_claim_allowed": False,
        "tradable_claim_allowed": False,
        "target_status": "yahoo_continuous_proxy_not_official_settlement",
    }


def _write_figures(comparisons: pd.DataFrame, importance: pd.DataFrame, output: Path) -> None:
    for scope in comparisons["scope"].unique():
        frame = comparisons.loc[
            comparisons["scope"].eq(scope)
            & comparisons["augmented_feature_set"].eq("controls_plus_all_engineered")
        ]
        figure, axis = plt.subplots(figsize=(9, 5))
        for model, rows in frame.groupby("model", sort=True):
            axis.errorbar(
                rows["horizon_trading_days"],
                rows["relative_rmse_change_pct"],
                yerr=[
                    100 * (rows["rmse_delta"] - rows["confidence_low"]) / rows["control_rmse"],
                    100 * (rows["confidence_high"] - rows["rmse_delta"]) / rows["control_rmse"],
                ],
                marker="o",
                capsize=3,
                label=model,
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set(
            title=f"All engineered satellite features versus controls — {scope}",
            xlabel="Observed trading-day horizon",
            ylabel="RMSE change (%) — negative favors engineered features",
        )
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / f"all_engineered_rmse_delta_{scope}.png", dpi=180)
        plt.close(figure)
    engineered = importance.loc[importance["feature"].isin(ENGINEERED_SATELLITE_FEATURES)]
    aggregated = engineered.groupby("feature", as_index=False).agg(
        mean_rmse_increase=("mean_rmse_increase", "mean")
    )
    top = pd.DataFrame(aggregated).nlargest(15, "mean_rmse_increase").sort_values(
        "mean_rmse_increase"
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top["feature"], top["mean_rmse_increase"])
    axis.axvline(0, color="black", linewidth=1)
    axis.set(
        title="Development-only engineered satellite importance",
        xlabel="Held-out RMSE increase after permutation",
        ylabel="Predictive feature (not causal)",
    )
    figure.tight_layout()
    figure.savefig(output / "engineered_feature_importance.png", dpi=180)
    plt.close(figure)


def _write_paper(
    summary: dict[str, Any], comparisons: pd.DataFrame, importance: pd.DataFrame, output: Path
) -> None:
    primary = comparisons.loc[
        comparisons["augmented_feature_set"].eq("controls_plus_all_engineered")
    ]
    manuscript = f"""# Post-Hoc Satellite Feature-Engineering Study

## Status

This is a reproducible post-hoc exploratory extension. It was designed after 2024–2025 outcomes
had been opened and cannot provide fresh confirmatory evidence.

## Methods

We compared conventional finance/calendar/weather/USDA controls with otherwise identical models
that added Sentinel-2 levels, 1/2/4-week changes, strictly prior-season anomalies, four-state
dispersion, and three preregistered agronomic interactions. Models were Ridge, Lasso, and Random
Forest evaluated at 1, 3, 5, 10, and 20 observed trading days with purged expanding walk-forward
folds. Paired moving-block intervals use within-season block starts and preserve identical rows
and targets.

## Results

The complete engineered panel contained {summary['panel_rows']} horizon-specific rows over
2019–2025 after excluding {summary['excluded_incomplete_history_rows']} rows without the required
past-only history. Across 15 development model/horizon comparisons, all engineered features
improved {summary['development_all_engineered_improvements']} and worsened
{summary['development_all_engineered_worsenings']} point estimates. Across the already-opened
2024–2025 period, they improved {summary['retrospective_all_engineered_improvements']} and worsened
{summary['retrospective_all_engineered_worsenings']} point estimates. Exact paired estimates and
intervals are in `tables/paired_comparisons.csv`.

## Interpretation

A favorable isolated feature family, model, or horizon is hypothesis-generating. The study does not
establish causality, official-settlement performance, a market-integration lag, executable returns,
or confirmatory satellite value. Permutation importance is model-specific predictive evidence.
"""
    (output / "MANUSCRIPT_EXTENSION.md").write_text(manuscript, encoding="utf-8")
    _write_latex_table(primary, output / "all_engineered_comparisons.tex")
    _write_latex_table(
        importance.head(100), output / "permutation_importance_top100.tex"
    )
    (output / "paper_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_latex_table(table: pd.DataFrame, path: Path) -> None:
    """Write a dependency-free LaTeX tabular with deterministic numeric formatting."""
    columns = [str(column).replace("_", "\\_") for column in table.columns]
    lines = [
        "\\begin{tabular}{" + "l" * len(columns) + "}",
        " \\toprule",
        " & ".join(columns) + " \\\\",
        " \\midrule",
    ]
    for values in table.itertuples(index=False, name=None):
        cells: list[str] = []
        for value in values:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.6f}")
            else:
                cells.append(str(value).replace("_", "\\_"))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend([" \\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifests(config: dict[str, Any], sources: list[Path], output: Path) -> None:
    repository_files = [
        CONFIG_PATH,
        Path("scripts/run_satellite_feature_research_v4.py"),
        Path("pyproject.toml"),
        Path("requirements.txt"),
        Path("uv.lock"),
        *sorted(Path("src/aicrops").glob("*.py")),
    ]
    reproducibility = {
        "config": config,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": installed_package_environment(),
        "git": {
            "commit": _git(["rev-parse", "HEAD"]).strip(),
            "branch": _git(["branch", "--show-current"]).strip(),
            "dirty_paths": _git(["status", "--short"]).splitlines(),
        },
        "files": [_identity(path) for path in repository_files],
        "state_weekly_sources": [_identity(path) for path in sources],
        "parent_inventory": _identity(PARENT_RUN / "manifests/artifact_inventory.json"),
    }
    (output / "reproducibility.json").write_text(
        json.dumps(reproducibility, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _identity(path: Path) -> dict[str, Any]:
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _artifact_guide(summary: dict[str, Any]) -> str:
    return f"""# Satellite Feature Study Artifact Guide

This immutable run is a post-hoc exploratory extension of `{PARENT_RUN.as_posix()}`.

- `data/engineered_satellite_panel.csv`: exact common modeled panel.
- `tables/development_predictions.csv`: purged development OOF predictions.
- `tables/retrospective_predictions.csv`: already-opened 2024–2025 predictions.
- `tables/paired_comparisons.csv`: paired RMSE deltas and within-season-start block intervals.
- `tables/permutation_importance_*`: model-specific development diagnostics.
- `figures/`: paper figures with uncertainty and explicit claim labels.
- `paper/`: generated manuscript, LaTeX tables, and machine-readable summary.
- `manifests/`: exact package, Git, source, code, and artifact identities.

Panel rows: {summary['panel_rows']}. No causal, confirmatory, official-settlement, tradable, or
market-integration-lag claim is supported.
"""


def _read_yaml(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise RuntimeError(f"invalid configuration: {path}")
    return document


def _verify_parent_artifacts(parent: Path) -> None:
    """Verify the immutable parent's complete internal artifact inventory."""
    root = parent.resolve(strict=True)
    inventory = json.loads(
        (root / "manifests/artifact_inventory.json").read_text(encoding="utf-8")
    )
    rows = inventory.get("artifacts") if isinstance(inventory, dict) else None
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("parent artifact inventory is invalid")
    recorded: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("parent artifact row is invalid")
        relative = row.get("path")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise RuntimeError("parent artifact path is invalid")
        path = (root / relative).resolve(strict=False)
        if (
            root not in path.parents
            or not path.is_file()
            or path.stat().st_size != row.get("bytes")
            or _sha256(path) != row.get("sha256")
        ):
            raise RuntimeError(f"parent artifact identity changed: {relative}")
        recorded.add(relative)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix()
        not in {"manifests/artifact_inventory.json", "manifests/artifact_inventory.csv"}
    }
    if recorded != actual:
        raise RuntimeError("parent artifact inventory does not exactly cover files")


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
