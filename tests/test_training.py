"""TDD coverage for autonomous, resource-aware local model training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aicrops.training import TrainingError, TrainingSpec, run_training


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2020-01-03", periods=18, freq="7D", tz="UTC")
    finance = np.linspace(-1.0, 1.0, len(dates))
    satellite = np.sin(np.linspace(0.0, 4.0, len(dates)))
    return pd.DataFrame(
        {
            "feature_cutoff": dates,
            "availability_time": dates,
            "target_start": dates + pd.Timedelta(days=1),
            "target_end": dates + pd.Timedelta(days=3),
            "horizon_trading_days": 3,
            "finance": finance,
            "satellite": satellite,
            "target_return": 0.1 * finance + 0.03 * satellite,
        }
    )


def test_training_persists_loadable_models_and_complete_manifest(tmp_path: Path) -> None:
    output = tmp_path / "run"
    result = run_training(
        _panel(),
        {"controls": ["finance"], "controls_plus_satellite": ["finance", "satellite"]},
        output,
        TrainingSpec(random_forest_estimators=10, random_forest_jobs=2),
    )

    assert result.output_directory == output
    manifest = json.loads((output / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["scientific_status"] == "training_replay_not_new_empirical_evidence"
    assert manifest["model_count"] == 6
    assert len(list((output / "models").rglob("*.joblib"))) == 6
    assert all(row["prediction_smoke_finite"] for row in manifest["models"])


def test_training_is_atomic_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(TrainingError, match="overwrite"):
        run_training(_panel(), {"controls": ["finance"]}, output, TrainingSpec())


def test_training_rejects_feature_sets_without_satellite_comparison(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="satellite"):
        run_training(
            _panel(),
            {"controls": ["finance"]},
            tmp_path / "run",
            TrainingSpec(random_forest_estimators=5),
        )
