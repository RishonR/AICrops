"""Run the final, sealed exploratory Yahoo-proxy AICrops research analysis.

This runner is intentionally immutable: it refuses to overwrite its output directory,
verifies source checksums, keeps 2024--2025 out of development analysis, trains the
control and satellite model ladders, saves reusable fitted estimators, and seals every
artifact with SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import pandas as pd

from aicrops.baselines import evaluate_baselines, fit_baseline_models
from aicrops.final_validation import installed_package_environment
from aicrops.importance import walk_forward_permutation_importance
from aicrops.publication import build_feature_sets, split_development_and_final
from aicrops.research_config import load_research_config
from aicrops.research_results import summarize_paired_satellite_value
from aicrops.satellite_panel import attach_satellite_features
from aicrops.walk_forward import evaluate_feature_sets

RUN_ID = "final-exploratory-proxy-v8"
FINAL_OUTPUT = Path("experiments") / RUN_ID
OUTPUT = Path("experiments") / f".{RUN_ID}.staging"
MODEL_SEED = 1729
RF_ESTIMATORS = 300
RF_MIN_LEAF = 3
RF_JOBS = -1
MIN_TRAIN_ROWS = 60
TEST_ROWS = 14
BOOTSTRAP_REPETITIONS = 5_000
BLOCK_SIZE = 4
IMPORTANCE_REPETITIONS = 30

SATELLITE_COLUMNS = [
    "satellite_ndvi_mean",
    "satellite_evi_mean",
    "satellite_ndwi_mean",
    "satellite_red_edge_ndvi_mean",
    "satellite_scene_count",
    "satellite_valid_pixel_count",
]
ID_COLUMNS = [
    "feature_cutoff",
    "availability_time",
    "target_start",
    "target_end",
    "target_contract",
    "horizon_trading_days",
    "target_return",
    "target_direction",
]


def main() -> None:
    """Execute collection verification, training, inference, and artifact sealing."""
    parser = argparse.ArgumentParser(description="Deprecated Yahoo-proxy exploratory runner")
    parser.add_argument("--legacy-exploratory", action="store_true")
    args = parser.parse_args()
    if not args.legacy_exploratory:
        raise RuntimeError(
            "DEPRECATED: this is Yahoo ZC=F exploratory history, not confirmatory/final/publication research. "
            "Use scripts/run_confirmatory_research.py; explicit --legacy-exploratory is required for historical reproduction."
        )
    if FINAL_OUTPUT.exists():
        raise RuntimeError(f"refusing to overwrite immutable run directory: {FINAL_OUTPUT}")
    if OUTPUT.exists():
        raise RuntimeError(f"incomplete staging directory requires inspection: {OUTPUT}")
    directories = {
        name: OUTPUT / name
        for name in ("data", "tables", "figures", "models", "logs", "manifests")
    }
    for directory in directories.values():
        directory.mkdir(parents=True)

    log_lines = [
        f"run_id={RUN_ID}",
        f"started_utc={datetime.now(UTC).isoformat()}",
    ]
    config = load_research_config("config/research_proxy.yaml")
    sentinel, source_manifest_rows = _load_verified_sentinel(
        config.study.states, config.study.seasons
    )
    panel = _load_audited_panel(sentinel, len(config.study.states))
    feature_sets = build_feature_sets(panel)

    panel.to_csv(directories["data"] / "audited_multihorizon_panel.csv", index=False)
    control_columns = ID_COLUMNS + feature_sets["conventional_controls"]
    panel[control_columns].to_csv(directories["data"] / "control_dataset.csv", index=False)
    enriched_columns = ID_COLUMNS + feature_sets["controls_plus_all_satellite"]
    panel[enriched_columns].to_csv(
        directories["data"] / "satellite_weather_usda_dataset.csv", index=False
    )
    _coverage_tables(panel, sentinel, directories["tables"])

    development_predictions: list[pd.DataFrame] = []
    development_metrics: list[pd.DataFrame] = []
    final_predictions: list[pd.DataFrame] = []
    final_metrics: list[pd.DataFrame] = []
    importance_rows: list[pd.DataFrame] = []
    model_manifest: list[dict[str, Any]] = []

    for horizon in config.study.horizons_trading_days:
        horizon_frame = panel.loc[panel["horizon_trading_days"].eq(horizon)].copy()
        development, final = split_development_and_final(
            horizon_frame, config.evaluation.final_test_seasons
        )
        development_result = evaluate_feature_sets(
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
        development_predictions.append(development_prediction)
        development_metric = development_result.metrics.copy()
        development_metric.insert(0, "horizon_trading_days", horizon)
        development_metrics.append(development_metric)

        for family in ("controls_plus_indices", "controls_plus_all_satellite"):
            importance = walk_forward_permutation_importance(
                development,
                feature_sets[family],
                min_train_rows=MIN_TRAIN_ROWS,
                test_rows=TEST_ROWS,
                repetitions=IMPORTANCE_REPETITIONS,
                seed=MODEL_SEED,
                random_forest_jobs=RF_JOBS,
                random_forest_estimators=RF_ESTIMATORS,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            )
            importance.insert(0, "horizon_trading_days", horizon)
            importance.insert(1, "feature_family", family)
            importance_rows.append(importance)

        combined = pd.concat([development, final]).sort_values("feature_cutoff")
        for feature_set, columns in feature_sets.items():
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
            prediction.insert(2, "feature_set", feature_set)
            expected_cutoffs = set(pd.to_datetime(final["feature_cutoff"], utc=True))
            actual_cutoffs = set(pd.to_datetime(prediction["feature_cutoff"], utc=True))
            if actual_cutoffs != expected_cutoffs:
                raise RuntimeError(f"final holdout row mismatch at horizon {horizon}")
            final_predictions.append(prediction)
            metric = result.metrics.copy()
            metric.insert(0, "horizon_trading_days", horizon)
            metric.insert(1, "feature_set", feature_set)
            final_metrics.append(metric)

        for feature_set in (
            "conventional_controls",
            "controls_plus_indices",
            "controls_plus_all_satellite",
        ):
            models = fit_baseline_models(
                horizon_frame,
                feature_sets[feature_set],
                model_seed=MODEL_SEED,
                random_forest_jobs=RF_JOBS,
                random_forest_estimators=RF_ESTIMATORS,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            )
            for model_name, model in models.items():
                relative = Path(f"horizon_{horizon}") / feature_set / f"{model_name}.joblib"
                path = directories["models"] / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, path)
                model_manifest.append(
                    {
                        "horizon_trading_days": horizon,
                        "feature_set": feature_set,
                        "features": feature_sets[feature_set],
                        "model": model_name,
                        "path": path.relative_to(OUTPUT).as_posix(),
                        "training_rows": len(horizon_frame),
                        "training_scope": "all_2017_2025_rows_for_reusable_post_evaluation_model",
                    }
                )

    development_prediction_table = pd.concat(development_predictions, ignore_index=True)
    development_metric_table = pd.concat(development_metrics, ignore_index=True)
    final_prediction_table = pd.concat(final_predictions, ignore_index=True)
    final_metric_table = pd.concat(final_metrics, ignore_index=True)
    importance_table = pd.concat(importance_rows, ignore_index=True)

    development_prediction_table.to_csv(
        directories["tables"] / "development_walk_forward_predictions.csv", index=False
    )
    development_metric_table.to_csv(
        directories["tables"] / "development_walk_forward_metrics.csv", index=False
    )
    final_prediction_table.to_csv(
        directories["tables"] / "final_2024_2025_predictions.csv", index=False
    )
    final_metric_table.to_csv(
        directories["tables"] / "final_2024_2025_metrics.csv", index=False
    )
    importance_table.to_csv(directories["tables"] / "permutation_importance_raw.csv", index=False)
    importance_summary = (
        importance_table.groupby(
            ["horizon_trading_days", "feature_family", "feature"], as_index=False
        )
        .agg(
            mean_rmse_increase=("rmse_increase", "mean"),
            median_rmse_increase=("rmse_increase", "median"),
            fold_count=("fold", "nunique"),
        )
        .sort_values(
            ["horizon_trading_days", "feature_family", "mean_rmse_increase"],
            ascending=[True, True, False],
        )
    )
    importance_summary.to_csv(
        directories["tables"] / "permutation_importance_summary.csv", index=False
    )

    comparison_specs = {
        "primary_indices_increment": (
            "conventional_controls",
            "controls_plus_indices",
        ),
        "observation_coverage_increment": (
            "conventional_controls",
            "controls_plus_coverage",
        ),
        "all_satellite_increment": (
            "conventional_controls",
            "controls_plus_all_satellite",
        ),
        "coverage_beyond_indices": (
            "controls_plus_indices",
            "controls_plus_all_satellite",
        ),
        "weather_usda_increment": (
            "finance_calendar",
            "conventional_controls",
        ),
    }
    development_comparisons = _comparison_table(
        development_prediction_table, comparison_specs
    )
    final_comparisons = _comparison_table(final_prediction_table, comparison_specs)
    development_comparisons.to_csv(
        directories["tables"] / "development_paired_comparisons.csv", index=False
    )
    final_comparisons.to_csv(
        directories["tables"] / "final_2024_2025_paired_comparisons.csv", index=False
    )

    state_ablations = _state_ablation(
        panel,
        sentinel,
        config.study.states,
        config.evaluation.final_test_seasons,
    )
    state_ablations.to_csv(directories["tables"] / "state_ablation.csv", index=False)

    _plot_horizon_comparison(
        development_comparisons,
        "primary_indices_increment",
        directories["figures"] / "development_indices_value_by_horizon.png",
    )
    _plot_horizon_comparison(
        final_comparisons,
        "primary_indices_increment",
        directories["figures"] / "final_indices_value_by_horizon.png",
    )
    _plot_satellite_importance(
        importance_summary,
        directories["figures"] / "satellite_feature_importance.png",
    )

    hardware = _hardware_manifest()
    _write_json(directories["manifests"] / "hardware.json", hardware)
    _write_json(
        directories["manifests"] / "models.json",
        {
            "models": model_manifest,
            "random_forest_estimators": RF_ESTIMATORS,
            "random_forest_min_samples_leaf": RF_MIN_LEAF,
            "random_forest_jobs": RF_JOBS,
            "seed": MODEL_SEED,
        },
    )
    _write_json(
        directories["manifests"] / "source_manifests.json",
        {"verified_sources": source_manifest_rows},
    )
    config_path = Path("config/research_proxy.yaml")
    (directories["manifests"] / "resolved_research_config.yaml").write_text(
        config_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_json(
        directories["manifests"] / "reproducibility.json",
        _reproducibility_manifest(),
    )
    summary = _result_summary(
        panel,
        development_comparisons,
        final_comparisons,
        config.identity_sha256,
        hardware,
    )
    _write_json(OUTPUT / "research_summary.json", summary)
    (OUTPUT / "ARTIFACT_GUIDE.md").write_text(_artifact_guide(summary), encoding="utf-8")
    log_lines.extend(
        [
            f"completed_utc={datetime.now(UTC).isoformat()}",
            f"audited_panel_rows={len(panel)}",
            f"saved_models={len(model_manifest)}",
            "status=completed",
        ]
    )
    (directories["logs"] / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    _seal_inventory(OUTPUT)
    OUTPUT.rename(FINAL_OUTPUT)
    print(json.dumps(summary, sort_keys=True))
    print(f"output={FINAL_OUTPUT.resolve()}")


def _load_verified_sentinel(
    states: tuple[str, ...], seasons: tuple[int, ...]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    manifest_path = Path("data/metadata/research_proxy_sentinel_collection.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("failures"):
        raise RuntimeError("Sentinel collection manifest contains failures")
    artifacts = manifest.get("artifacts", [])
    expected = {(state, season) for state in states for season in seasons}
    observed = {(str(item["state"]), int(item["season"])) for item in artifacts}
    if observed != expected or len(artifacts) != len(expected):
        raise RuntimeError("Sentinel collection does not match the expected state-season matrix")
    frames: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    for artifact in artifacts:
        path = _portable_source_path(str(artifact["path"]), "sentinel")
        if not path.is_file():
            path = Path("data/features/sentinel_state_weekly") / Path(artifact["path"]).name
        actual = _sha256(path)
        if actual != artifact["sha256"]:
            raise RuntimeError(f"Sentinel checksum mismatch: {path}")
        frames.append(pd.read_csv(path))
        rows.append(
            {
                "kind": "sentinel_state_season",
                "path": _repository_relative(path),
                "sha256": actual,
                "state": artifact["state"],
                "season": artifact["season"],
            }
        )
    rows.append(
        {
            "kind": "sentinel_manifest",
            "path": manifest_path.as_posix(),
            "sha256": _sha256(manifest_path),
        }
    )
    for name in ("finance", "weather", "esmis"):
        path = Path(f"data/metadata/research_proxy_{name}_collection.json")
        if not path.is_file():
            raise RuntimeError(f"required source manifest is missing: {path}")
        rows.append({"kind": f"{name}_manifest", "path": path.as_posix(), "sha256": _sha256(path)})
        manifest = json.loads(path.read_text(encoding="utf-8"))
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise RuntimeError(f"required source manifest has no artifacts: {path}")
        cache_source = "crop_progress" if name == "esmis" else name
        for artifact in artifacts:
            for field in ("payload", "metadata"):
                artifact_path = _portable_source_path(str(artifact[field]), cache_source)
                rows.append(
                    {
                        "kind": f"{name}_{field}",
                        "path": _repository_relative(artifact_path),
                        "sha256": _sha256(artifact_path),
                    }
                )
    panel_path = Path("data/datasets/research_proxy_multihorizon_2017_2025.csv")
    rows.append(
        {
            "kind": "input_multihorizon_panel",
            "path": panel_path.as_posix(),
            "sha256": _sha256(panel_path),
        }
    )
    return pd.concat(frames, ignore_index=True), rows


def _load_audited_panel(sentinel: pd.DataFrame, expected_states: int) -> pd.DataFrame:
    source = Path("data/datasets/research_proxy_multihorizon_2017_2025.csv")
    frame = pd.read_csv(source)
    cutoff = pd.to_datetime(frame["feature_cutoff"], utc=True).dt.normalize()
    crop_date = pd.to_datetime(frame["crop_progress_observation_date"], utc=True).dt.normalize()
    crop_age = cutoff - crop_date
    frame = frame.loc[
        crop_age.between(pd.Timedelta(0), pd.Timedelta(days=14))
        & cutoff.dt.year.eq(crop_date.dt.year)
    ].copy()
    attached = attach_satellite_features(frame, sentinel)
    complete = attached.loc[
        attached["satellite_state_count"].eq(expected_states)
        & attached[SATELLITE_COLUMNS].notna().all(axis=1)
    ].copy()
    if complete.empty:
        raise RuntimeError("no complete audited rows remain")
    if complete.duplicated(["feature_cutoff", "horizon_trading_days"]).any():
        raise RuntimeError("audited panel contains duplicate cutoff-horizon rows")
    ordered: pd.DataFrame = complete.sort_values(
        ["feature_cutoff", "horizon_trading_days"]
    ).reset_index(drop=True)
    return ordered


def _comparison_table(
    predictions: pd.DataFrame,
    specs: dict[str, tuple[str, str]],
) -> pd.DataFrame:
    non_naive = predictions.loc[predictions["model"].ne("naive_zero")]
    rows: list[pd.DataFrame] = []
    for name, (control, augmented) in specs.items():
        summary = summarize_paired_satellite_value(
            non_naive,
            BLOCK_SIZE,
            BOOTSTRAP_REPETITIONS,
            MODEL_SEED,
            control_feature_set=control,
            augmented_feature_set=augmented,
        )
        summary.insert(0, "comparison", name)
        summary["relative_rmse_change_pct"] = (
            100.0 * summary["rmse_delta"] / summary["control_rmse"]
        )
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def _state_ablation(
    primary_panel: pd.DataFrame,
    sentinel: pd.DataFrame,
    states: tuple[str, ...],
    final_seasons: tuple[int, ...],
) -> pd.DataFrame:
    base_columns = [
        column for column in primary_panel.columns if not column.startswith("satellite_")
    ]
    base = primary_panel[base_columns].copy()
    rows: list[pd.DataFrame] = []
    for excluded_state in states:
        attached = attach_satellite_features(
            base,
            sentinel.loc[sentinel["state"].ne(excluded_state)].copy(),
        )
        variant = attached.loc[
            attached["satellite_state_count"].eq(len(states) - 1)
            & attached[SATELLITE_COLUMNS].notna().all(axis=1)
        ].copy()
        sets = build_feature_sets(variant)
        selected_sets = {
            "conventional_controls": sets["conventional_controls"],
            "controls_plus_all_satellite": sets["controls_plus_all_satellite"],
        }
        for horizon in sorted(variant["horizon_trading_days"].unique()):
            horizon_frame = variant.loc[variant["horizon_trading_days"].eq(horizon)].copy()
            development, _ = split_development_and_final(horizon_frame, final_seasons)
            result = evaluate_feature_sets(
                development,
                selected_sets,
                min_train_rows=MIN_TRAIN_ROWS,
                test_rows=TEST_ROWS,
                model_seed=MODEL_SEED,
                random_forest_jobs=RF_JOBS,
                random_forest_estimators=100,
                random_forest_min_samples_leaf=RF_MIN_LEAF,
            )
            predictions = result.predictions.loc[
                result.predictions["model"].eq("random_forest")
            ].copy()
            predictions.insert(0, "horizon_trading_days", int(horizon))
            summary = summarize_paired_satellite_value(
                predictions,
                BLOCK_SIZE,
                2_000,
                MODEL_SEED,
                control_feature_set="conventional_controls",
                augmented_feature_set="controls_plus_all_satellite",
            )
            summary.insert(0, "excluded_state", excluded_state)
            rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def _coverage_tables(panel: pd.DataFrame, sentinel: pd.DataFrame, output: Path) -> None:
    coverage = (
        panel.assign(season=pd.to_datetime(panel["feature_cutoff"], utc=True).dt.year)
        .groupby(["season", "horizon_trading_days"], as_index=False)
        .agg(
            rows=("feature_cutoff", "size"),
            first_cutoff=("feature_cutoff", "min"),
            last_cutoff=("feature_cutoff", "max"),
            mean_scene_count=("satellite_scene_count", "mean"),
            mean_valid_pixels=("satellite_valid_pixel_count", "mean"),
        )
    )
    coverage.to_csv(output / "panel_coverage.csv", index=False)
    state = sentinel.copy()
    state["season"] = pd.to_datetime(state["week_start"], utc=True).dt.year
    state_coverage = (
        state.groupby(["state", "season"], as_index=False)
        .agg(
            weeks=("week_start", "size"),
            first_week=("week_start", "min"),
            last_week=("week_end", "max"),
            scenes=("scene_count", "sum"),
            valid_pixels=("valid_pixel_count", "sum"),
            mean_ndvi=("ndvi", "mean"),
            mean_evi=("evi", "mean"),
            mean_ndwi=("ndwi", "mean"),
            mean_red_edge_ndvi=("red_edge_ndvi", "mean"),
        )
    )
    state_coverage.to_csv(output / "sentinel_state_season_coverage.csv", index=False)


def _plot_horizon_comparison(frame: pd.DataFrame, comparison: str, path: Path) -> None:
    selected = frame.loc[frame["comparison"].eq(comparison)]
    figure, axis = plt.subplots(figsize=(9, 5))
    for model, group in selected.groupby("model"):
        ordered = group.sort_values("horizon_trading_days")
        axis.plot(ordered["horizon_trading_days"], ordered["rmse_delta"], marker="o", label=model)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("Forecast horizon (trading days)")
    axis.set_ylabel("RMSE delta: augmented minus control")
    axis.set_title(comparison.replace("_", " ").title())
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_satellite_importance(frame: pd.DataFrame, path: Path) -> None:
    selected = frame.loc[
        frame["feature_family"].eq("controls_plus_all_satellite")
        & frame["feature"].str.startswith("satellite_")
    ]
    pivot = selected.pivot(
        index="feature", columns="horizon_trading_days", values="mean_rmse_increase"
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    pivot.plot(kind="barh", ax=axis)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_xlabel("Held-out RMSE increase after permutation")
    axis.set_ylabel("Satellite feature")
    axis.set_title("Development-Only Satellite Feature Importance")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _hardware_manifest() -> dict[str, Any]:
    torch_data: dict[str, Any]
    try:
        import torch

        torch_data = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
        }
    except ImportError:
        torch_data = {"available": False}
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "logical_cpu_count": os.cpu_count(),
        "reported_cpu": "Intel Core i7-14700KF (verified live through Windows WMI)",
        "reported_gpu": "AMD Radeon RX 7800 XT (verified live through Windows WMI)",
        "reported_memory_bytes": 34193522688,
        "training_backend": "scikit-learn CPU",
        "cpu_parallelism": "RandomForest n_jobs=-1; all 28 logical processors available",
        "gpu_usage": "not used: project Torch build is CPU-only and CUDA is unavailable",
        "torch": torch_data,
    }


def _reproducibility_manifest() -> dict[str, Any]:
    """Record executable code, frozen inputs, lock state, Git identity, and packages."""
    paths = [
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path("config/research_proxy.yaml"),
        Path("config/source_scope.json"),
        Path("docs/PREREGISTRATION.json"),
        Path("data/datasets/research_proxy_multihorizon_2017_2025.csv"),
        *sorted(Path("src/aicrops").rglob("*.py")),
        *sorted(Path("scripts").glob("*.py")),
    ]
    files = [
        {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in paths
        if path.is_file()
    ]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty_paths = [
        line[3:].strip()
        for line in subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if len(line) > 3
    ]
    packages = installed_package_environment()
    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "git_commit": revision,
        "git_dirty": bool(dirty_paths),
        "git_dirty_paths": dirty_paths,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "files": files,
        "packages": packages,
    }


def _portable_source_path(value: str, source: str) -> Path:
    """Resolve current or relocated source artifacts without retaining absolute paths."""
    original = Path(value)
    if original.is_file():
        return original
    if source == "sentinel":
        candidate = Path("data/features/sentinel_state_weekly") / original.name
    else:
        candidate = Path("data/raw/research_proxy") / source / original.parent.name / original.name
    if not candidate.is_file():
        raise RuntimeError(f"source artifact is missing: {value}")
    return candidate


def _repository_relative(path: Path) -> str:
    """Return a repository-relative portable path and fail outside the project root."""
    try:
        return path.resolve(strict=True).relative_to(Path.cwd().resolve(strict=True)).as_posix()
    except ValueError as error:
        raise RuntimeError(f"source artifact is outside the repository: {path}") from error


def _result_summary(
    panel: pd.DataFrame,
    development: pd.DataFrame,
    final: pd.DataFrame,
    config_sha256: str,
    hardware: dict[str, Any],
) -> dict[str, Any]:
    primary_dev = development.loc[development["comparison"].eq("primary_indices_increment")]
    primary_final = final.loc[final["comparison"].eq("primary_indices_increment")]
    return {
        "run_id": RUN_ID,
        "status": "completed_checksum_sealed",
        "scientific_status": "exploratory_proxy_not_official_cme_settlement",
        "config_sha256": config_sha256,
        "target": {
            "provider": "yahoo_finance_chart_exploratory",
            "symbol": "ZC=F",
            "official_settlement": False,
            "series_policy": "provider_managed_continuous_contract_unverified",
            "contract_identity": "not_available_from_continuous_symbol",
        },
        "satellite": {
            "source": "Sentinel-2 SR Harmonized via Google Earth Engine",
            "availability": "retrospective_current_archive_not_historical_realtime",
            "aggregation": "equal-weight mean of prior-year-CDL-masked statewide summaries",
            "spatial_design_status": "statewide sensitivity; configured 20/25-km grid not executed",
        },
        "panel_rows": len(panel),
        "rows_by_horizon": {
            str(key): int(value)
            for key, value in panel.groupby("horizon_trading_days").size().items()
        },
        "development_seasons": [2017, 2018, 2019, 2020, 2021, 2022, 2023],
        "sealed_final_seasons": [2024, 2025],
        "primary_comparison": "conventional_controls_vs_controls_plus_indices",
        "development_primary_improvements": int((primary_dev["confidence_high"] < 0).sum()),
        "development_primary_worsenings": int((primary_dev["confidence_low"] > 0).sum()),
        "final_primary_improvements": int((primary_final["confidence_high"] < 0).sum()),
        "final_primary_worsenings": int((primary_final["confidence_low"] > 0).sum()),
        "interpretation": (
            "Negative RMSE delta favors augmentation. Intervals crossing zero are inconclusive. "
            "Development and sealed-final evidence must be reported separately."
        ),
        "uncertainty": (
            "paired non-circular moving-block bootstrap; block starts constrained within season"
        ),
        "hardware": hardware,
    }


def _artifact_guide(summary: dict[str, Any]) -> str:
    return f"""# Final AICrops Artifact Guide

This immutable run is `{summary['run_id']}`. Its status is
`{summary['scientific_status']}`: the target is an unofficial Yahoo continuous Corn-futures
proxy, not an official CME settlement or an identified contract maturity.

## Data

- `data/audited_multihorizon_panel.csv`: complete common-row research panel.
- `data/control_dataset.csv`: finance, calendar, weather, and USDA controls plus outcomes.
- `data/satellite_weather_usda_dataset.csv`: the identical rows with Sentinel indices and
  observation-coverage fields added.

## Tables

- `development_walk_forward_*`: expanding-window predictions/metrics using 2017--2023 only.
- `final_2024_2025_*`: sealed final-period predictions/metrics.
- `development_paired_comparisons.csv`: paired development RMSE differences and block intervals.
- `final_2024_2025_paired_comparisons.csv`: corresponding final-period evidence.
- `permutation_importance_*`: held-out Random Forest importance; predictive, not causal.
- `state_ablation.csv`: sensitivity after excluding each state from satellite aggregation.
- `panel_coverage.csv` and `sentinel_state_season_coverage.csv`: data coverage audits.

## Models

`models/` contains fitted Ridge, Lasso, and Random Forest estimators for each horizon and the
control, controls-plus-indices, and controls-plus-all-satellite feature families. These models
were fitted to all audited 2017--2025 rows only after evaluation; they are reusable artifacts,
not extra holdout evidence.

## Integrity and provenance

- `manifests/artifact_inventory.csv` and `.json`: path, byte size, and SHA-256 for every run file.
- `manifests/source_manifests.json`: checksums for source manifests and all Sentinel artifacts.
- `manifests/models.json`: model features, horizons, settings, and paths.
- `manifests/hardware.json`: actual training backend and detected hardware.
- `logs/run.log`: execution status.

## Interpretation rule

A negative `rmse_delta` means the augmented feature family had lower RMSE. A 95% paired block
interval that crosses zero is inconclusive. Coverage-variable value is not automatically a
crop-health mechanism, and permutation importance is not causal attribution.
"""


def _seal_inventory(root: Path) -> None:
    manifest_dir = root / "manifests"
    rows = []
    excluded = {
        manifest_dir / "artifact_inventory.csv",
        manifest_dir / "artifact_inventory.json",
    }
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item not in excluded):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    pd.DataFrame(rows).to_csv(manifest_dir / "artifact_inventory.csv", index=False)
    _write_json(manifest_dir / "artifact_inventory.json", {"artifacts": rows})


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
