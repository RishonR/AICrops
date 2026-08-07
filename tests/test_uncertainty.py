"""Tests for paired time-block forecast uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from aicrops.uncertainty import UncertaintyError, paired_block_bootstrap_rmse


def test_paired_block_bootstrap_preserves_pairing_and_detects_clear_improvement() -> None:
    actual = np.linspace(-2.0, 2.0, 80) + np.sin(np.arange(80))
    control = np.zeros_like(actual)
    augmented = actual * 0.1

    result = paired_block_bootstrap_rmse(
        actual,
        control,
        augmented,
        block_size=4,
        repetitions=500,
        seed=1729,
    )

    assert result.rmse_delta < 0
    assert result.confidence_low < result.confidence_high
    assert result.confidence_high < 0
    assert result.repetitions == 500


def test_paired_block_bootstrap_is_deterministic() -> None:
    actual = np.linspace(-1.0, 1.0, 40)
    control = np.zeros(40)
    augmented = actual * 0.5

    first = paired_block_bootstrap_rmse(actual, control, augmented, 5, 100, 7)
    second = paired_block_bootstrap_rmse(actual, control, augmented, 5, 100, 7)

    assert first == second


def test_paired_block_bootstrap_never_bridges_seasons() -> None:
    actual = np.linspace(-1.0, 1.0, 8)

    with pytest.raises(UncertaintyError, match="within-season block"):
        paired_block_bootstrap_rmse(
            actual,
            np.zeros(8),
            actual * 0.5,
            block_size=3,
            repetitions=100,
            seed=7,
            season_labels=np.arange(8),
        )

    result = paired_block_bootstrap_rmse(
        actual,
        np.zeros(8),
        actual * 0.5,
        block_size=3,
        repetitions=100,
        seed=7,
        season_labels=np.array([2020] * 2 + [2021] * 6),
    )
    assert result.block_size == 3
