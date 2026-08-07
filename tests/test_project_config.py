"""Behavioral tests for the phase-3 external project configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from aicrops.config import ConfigurationError, load_config


def test_load_config_resolves_relative_artifact_paths(tmp_path: Path) -> None:
    """A valid YAML config resolves paths relative to its own location."""
    config_path = tmp_path / "sample.yaml"
    config_path.write_text(
        """
run_mode: sample
study:
  states: [Iowa, Illinois, Nebraska, Minnesota]
  start_year: 2017
  end_year: 2025
  observation_frequency: weekly
  forecast_horizons: [1, 5, 10, 20]
paths:
  data_root: artifacts/data
  experiment_root: artifacts/experiments
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.study.states == ("Iowa", "Illinois", "Nebraska", "Minnesota")
    assert config.paths.data_root == tmp_path / "artifacts" / "data"
    assert config.paths.experiment_root == tmp_path / "artifacts" / "experiments"
    assert config.run_mode == "sample"


def test_load_config_rejects_nonpositive_forecast_horizon(tmp_path: Path) -> None:
    """Invalid horizons fail early with an actionable configuration exception."""
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        """
study:
  states: [Iowa, Illinois, Nebraska, Minnesota]
  start_year: 2017
  end_year: 2025
  observation_frequency: weekly
  forecast_horizons: [0, 5]
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="forecast_horizons"):
        load_config(config_path)
