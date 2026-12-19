"""Tests for immutable preregistration identity binding."""

from __future__ import annotations

from pathlib import Path

import pytest

from aicrops.preregistration import (
    PreregistrationError,
    create_preregistration,
    verify_preregistration,
)


def _document() -> dict[str, object]:
    return {
        "questions": [
            "satellite_incremental_value",
            "stable_predictive_patterns",
            "forecast_horizon_curve",
        ],
        "primary_comparison": "conventional_vs_conventional_plus_indices",
        "primary_metric": "rmse",
        "horizons_trading_days": [1, 3, 5, 10, 20],
        "final_test_seasons": [2024, 2025],
        "results_opened": False,
    }


def test_preregistration_binds_frozen_design_to_config_identity(tmp_path: Path) -> None:
    path = tmp_path / "preregistration.json"

    identity = create_preregistration(path, "a" * 64, _document())

    verified = verify_preregistration(path, "a" * 64)
    assert verified == identity
    assert len(identity) == 64


def test_preregistration_rejects_overwrite_or_config_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "preregistration.json"
    create_preregistration(path, "a" * 64, _document())

    with pytest.raises(PreregistrationError, match="exists"):
        create_preregistration(path, "a" * 64, _document())
    with pytest.raises(PreregistrationError, match="config"):
        verify_preregistration(path, "b" * 64)
