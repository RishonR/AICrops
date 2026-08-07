"""Tests for the frozen publication research configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from aicrops.research_config import ResearchConfigurationError, load_research_config

_VALID_CONFIG = """
schema_version: 1
study:
  seasons: [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
  states: [Iowa, Illinois, Nebraska, Minnesota]
  cutoff_weekday: Friday
  horizons_trading_days: [1, 3, 5, 10, 20]
target:
  provider: yahoo_finance_chart_exploratory
  symbol: ZC=F
  official_settlement: false
  contract_identity: not_available_from_continuous_symbol
  availability_policy: exploratory_assumed_next_day
satellite:
  grid_km: [20, 25]
  primary_mask_policy: prior_year
  sensitivity_mask_policy: training_history_frequency
  max_scenes_per_request: 50
  max_export_bytes: 500000000
  max_concurrent_tasks: 2
evaluation:
  final_test_seasons: [2024, 2025]
  model_seeds: [1729]
  primary_metric: rmse
  primary_comparison: conventional_vs_conventional_plus_indices
paths:
  data_root: ../data
  experiment_root: ../experiments
"""


def test_load_research_config_freezes_proxy_design_and_identity(tmp_path: Path) -> None:
    path = tmp_path / "research.yaml"
    path.write_text(_VALID_CONFIG, encoding="utf-8")

    config = load_research_config(path)

    assert config.study.seasons == tuple(range(2017, 2026))
    assert config.study.horizons_trading_days == (1, 3, 5, 10, 20)
    assert config.target.official_settlement is False
    assert config.satellite.primary_mask_policy == "prior_year"
    assert config.evaluation.final_test_seasons == (2024, 2025)
    assert len(config.identity_sha256) == 64


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("official_settlement: false", "official_settlement: true", "official"),
        ("primary_mask_policy: prior_year", "primary_mask_policy: same_year", "mask"),
        ("model_seeds: [1729]", "model_seeds: [-1]", "seed"),
    ],
)
def test_research_config_rejects_scientifically_invalid_design(
    tmp_path: Path,
    old: str,
    new: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(_VALID_CONFIG.replace(old, new), encoding="utf-8")

    with pytest.raises(ResearchConfigurationError, match=message):
        load_research_config(path)
