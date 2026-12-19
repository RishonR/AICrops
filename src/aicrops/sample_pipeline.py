"""Bounded fixture-only end-to-end pipeline for infrastructure smoke testing.

This module deliberately produces no scientific result.  It exercises the source,
feature, target, chronological baseline, and artifact boundaries with versioned
offline fixtures only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import load_config
from .leakage import assert_leakage_safe
from .sources import SourceArtifact, SourceName, SourceRequest
from .sources.catalog import build_fixture_sources
from .validation import validate_fixture_run

_RESULT_LABEL = "fixture_smoke_test_not_scientific"
_FEATURE_COLUMNS = ["ndvi", "tmax_c", "precip_mm", "condition_good_excellent_pct", "lagged_return"]


@dataclass(frozen=True)
class FixtureSampleResult:
    """Traceable artifacts emitted by a successful fixture-only smoke run."""

    run_directory: Path
    features_path: Path
    targets_path: Path
    predictions_path: Path
    metrics_path: Path
    manifest_path: Path


def run_fixture_sample(
    config_path: Path,
    fixture_root: Path,
    output_root: Path,
) -> FixtureSampleResult:
    """Run a chronological linear baseline using local fixtures and save provenance artifacts."""
    config = load_config(config_path)
    if config.run_mode != "sample":
        raise ValueError("Fixture sample pipeline requires a configuration with run_mode='sample'.")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Sample output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    source_artifacts = _fetch_fixture_inputs(fixture_root, output_root / "input_cache")
    dataset = _build_dataset(source_artifacts)
    assert_leakage_safe(dataset)
    train, test = _chronological_split(dataset)
    model = LinearRegression().fit(train[_FEATURE_COLUMNS], train["target_return"])
    predictions = test.loc[
        :, ["feature_cutoff", "target_start", "target_end", "target_return"]
    ].copy()
    predictions["prediction"] = model.predict(test[_FEATURE_COLUMNS])
    predictions["split"] = "test"

    features_path = output_root / "features.csv"
    targets_path = output_root / "targets.csv"
    predictions_path = output_root / "predictions.csv"
    metrics_path = output_root / "metrics.json"
    manifest_path = output_root / "manifest.json"
    dataset.loc[:, ["feature_cutoff", *_FEATURE_COLUMNS]].to_csv(features_path, index=False)
    dataset.loc[:, ["feature_cutoff", "target_start", "target_end", "target_return"]].to_csv(
        targets_path, index=False
    )
    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(_metrics(predictions), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(_manifest(config_path, source_artifacts, dataset), sort_keys=True, indent=2)
        + "\n",
        encoding="utf-8",
    )
    validate_fixture_run(output_root)
    return FixtureSampleResult(
        run_directory=output_root,
        features_path=features_path,
        targets_path=targets_path,
        predictions_path=predictions_path,
        metrics_path=metrics_path,
        manifest_path=manifest_path,
    )


def _fetch_fixture_inputs(fixture_root: Path, cache_root: Path) -> dict[SourceName, SourceArtifact]:
    adapters = build_fixture_sources(fixture_root, cache_root)
    start = datetime(2024, 5, 1, tzinfo=UTC)
    end = datetime(2024, 7, 1, tzinfo=UTC)
    return {
        source: adapter.fetch(SourceRequest(source, start, end, {"mode": "fixture"}, 8))
        for source, adapter in adapters.items()
    }


def _build_dataset(source_artifacts: dict[SourceName, SourceArtifact]) -> pd.DataFrame:
    records = {
        source: _records(artifact.artifact_path)
        for source, artifact in source_artifacts.items()
    }
    finance = pd.DataFrame(records[SourceName.FINANCE])
    sentinel = pd.DataFrame(records[SourceName.SENTINEL])
    weather = pd.DataFrame(records[SourceName.WEATHER])
    crop_progress = pd.DataFrame(records[SourceName.CROP_PROGRESS])
    for frame in (finance, sentinel, weather, crop_progress):
        frame["date"] = pd.to_datetime(frame["date"], utc=True)
    dataset = finance.merge(sentinel[["date", "ndvi"]], on="date", validate="one_to_one")
    dataset = dataset.merge(
        weather[["date", "tmax_c", "precip_mm"]], on="date", validate="one_to_one"
    )
    dataset = dataset.merge(
        crop_progress[["date", "condition_good_excellent_pct"]], on="date", validate="one_to_one"
    ).sort_values("date")
    dataset["lagged_return"] = np.log(dataset["settlement"] / dataset["settlement"].shift(1))
    dataset["target_return"] = np.log(dataset["settlement"].shift(-1) / dataset["settlement"])
    dataset["feature_cutoff"] = dataset["date"] + pd.Timedelta(days=1)
    dataset["availability_time"] = dataset["date"]
    dataset["target_start"] = dataset["feature_cutoff"] + pd.Timedelta(days=1)
    dataset["target_end"] = dataset["date"].shift(-1) + pd.Timedelta(days=1)
    result = dataset.dropna(
        subset=["lagged_return", "target_return", "target_end"]
    ).reset_index(drop=True)
    if len(result) < 4:
        raise ValueError(
            "Fixture dataset must contain at least four usable chronological observations."
        )
    if not (result["target_start"] > result["feature_cutoff"]).all():
        raise ValueError("Fixture target timing violates the post-cutoff policy.")
    return result


def _chronological_split(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = max(2, int(len(dataset) * 0.7))
    train = dataset.iloc[:split_index].copy()
    test = dataset.iloc[split_index:].copy()
    if test.empty or train.empty or train["feature_cutoff"].max() >= test["feature_cutoff"].min():
        raise ValueError("Fixture temporal split is invalid.")
    return train, test


def _records(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    records = document.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Fixture payload has no record list: {path}")
    return records


def _metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    actual = predictions["target_return"]
    predicted = predictions["prediction"]
    return {
        "result_label": _RESULT_LABEL,
        "model": "linear_regression",
        "target": "fixture_one_week_forward_log_return",
        "test_rows": len(predictions),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
    }


def _manifest(
    config_path: Path,
    source_artifacts: dict[SourceName, SourceArtifact],
    dataset: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "result_label": _RESULT_LABEL,
        "data_kind": "versioned_offline_fixtures",
        "run_mode": "sample",
        "config_path": str(config_path.resolve()),
        "created_at": datetime.now(UTC).isoformat(),
        "row_count": len(dataset),
        "feature_columns": _FEATURE_COLUMNS,
        "source_artifacts": {
            source.value: {
                "payload": str(artifact.artifact_path.resolve()),
                "metadata": str(artifact.metadata_path.resolve()),
                "cache_key": artifact.cache_key,
                "record_count": artifact.record_count,
            }
            for source, artifact in source_artifacts.items()
        },
    }


def main() -> None:
    """Run the documented bounded fixture-only sample command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Sample YAML configuration path."
    )
    parser.add_argument(
        "--fixtures", type=Path, required=True, help="Versioned source fixture directory."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for smoke-test artifacts."
    )
    arguments = parser.parse_args()
    result = run_fixture_sample(arguments.config, arguments.fixtures, arguments.output)
    print(
        json.dumps(
            {
                "result_label": _RESULT_LABEL,
                "run_directory": str(result.run_directory.resolve()),
                "metrics": str(result.metrics_path.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
