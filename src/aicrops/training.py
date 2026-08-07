"""Atomic, resource-aware training of reusable local AICrops estimators."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd

from .baselines import BaselineError, fit_baseline_models


class TrainingError(RuntimeError):
    """Raised when a local training run cannot satisfy its safety contract."""


@dataclass(frozen=True)
class TrainingSpec:
    """Deterministic model and local-resource settings for one training run."""

    model_seed: int = 1729
    random_forest_estimators: int = 300
    random_forest_min_samples_leaf: int = 3
    random_forest_jobs: int = -1


@dataclass(frozen=True)
class TrainingResult:
    """Location and model count for a completed atomic training run."""

    output_directory: Path
    model_count: int


def run_training(
    frame: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    output_directory: Path,
    spec: TrainingSpec,
) -> TrainingResult:
    """Train each horizon/feature-family estimator, smoke it, and publish atomically.

    This operation creates reusable post-evaluation models. It does not create new
    out-of-sample evidence and labels its manifest accordingly.
    """
    output_directory = Path(output_directory)
    staging = output_directory.with_name(f".{output_directory.name}.staging")
    if output_directory.exists():
        raise TrainingError(f"refusing to overwrite training output: {output_directory}")
    if staging.exists():
        raise TrainingError(f"incomplete staging directory requires inspection: {staging}")
    _validate_inputs(frame, feature_sets, spec)

    models_directory = staging / "models"
    models_directory.mkdir(parents=True)
    model_rows: list[dict[str, Any]] = []
    try:
        for horizon in sorted(int(value) for value in frame["horizon_trading_days"].unique()):
            horizon_frame = frame.loc[frame["horizon_trading_days"].eq(horizon)].copy()
            for feature_set, columns in feature_sets.items():
                fitted = fit_baseline_models(
                    horizon_frame,
                    columns,
                    model_seed=spec.model_seed,
                    random_forest_jobs=spec.random_forest_jobs,
                    random_forest_estimators=spec.random_forest_estimators,
                    random_forest_min_samples_leaf=spec.random_forest_min_samples_leaf,
                )
                for model_name, model in fitted.items():
                    relative = Path(f"horizon_{horizon}") / feature_set / f"{model_name}.joblib"
                    path = models_directory / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(model, path)
                    reloaded = joblib.load(path)
                    prediction = np.asarray(reloaded.predict(horizon_frame[columns]), dtype=float)
                    finite = bool(
                        np.isfinite(prediction).all() and len(prediction) == len(horizon_frame)
                    )
                    if not finite:
                        raise TrainingError(f"serialized prediction smoke failed: {relative}")
                    model_rows.append(
                        {
                            "horizon_trading_days": horizon,
                            "feature_set": feature_set,
                            "features": columns,
                            "model": model_name,
                            "path": (Path("models") / relative).as_posix(),
                            "bytes": path.stat().st_size,
                            "sha256": _sha256(path),
                            "training_rows": len(horizon_frame),
                            "prediction_smoke_finite": finite,
                        }
                    )
    except (BaselineError, OSError, ValueError) as error:
        raise TrainingError(f"training failed; staging retained at {staging}: {error}") from error

    manifest = {
        "status": "completed",
        "scientific_status": "training_replay_not_new_empirical_evidence",
        "completed_utc": datetime.now(UTC).isoformat(),
        "model_count": len(model_rows),
        "feature_sets": feature_sets,
        "spec": {
            "model_seed": spec.model_seed,
            "random_forest_estimators": spec.random_forest_estimators,
            "random_forest_min_samples_leaf": spec.random_forest_min_samples_leaf,
            "random_forest_jobs": spec.random_forest_jobs,
        },
        "hardware": {
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
            "training_backend": "scikit-learn_cpu",
            "gpu_usage": "not_used_by_classical_tabular_models",
        },
        "models": model_rows,
    }
    (staging / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staging.rename(output_directory)
    return TrainingResult(output_directory=output_directory, model_count=len(model_rows))


def _validate_inputs(
    frame: pd.DataFrame, feature_sets: dict[str, list[str]], spec: TrainingSpec
) -> None:
    required = {"horizon_trading_days", "target_return"}
    if missing := required.difference(frame.columns):
        raise TrainingError(f"training frame is missing columns: {sorted(missing)}")
    if frame.empty or frame["horizon_trading_days"].isna().any():
        raise TrainingError("training frame and horizons must be nonempty")
    if not feature_sets or not any("satellite" in name for name in feature_sets):
        raise TrainingError("training requires a declared control-versus-satellite comparison")
    for name, columns in feature_sets.items():
        if not name or not columns or len(columns) != len(set(columns)):
            raise TrainingError("feature-set names and feature columns must be nonempty and unique")
        if missing := set(columns).difference(frame.columns):
            raise TrainingError(f"feature set {name} is missing columns: {sorted(missing)}")
    if spec.model_seed < 0 or spec.random_forest_estimators <= 0:
        raise TrainingError("training seed and estimator count are invalid")
    if spec.random_forest_min_samples_leaf <= 0 or spec.random_forest_jobs == 0:
        raise TrainingError("training resource dimensions are invalid")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
