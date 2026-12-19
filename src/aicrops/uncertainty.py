"""Paired, time-block uncertainty for forecast comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class UncertaintyError(ValueError):
    """Raised when paired forecast uncertainty cannot be estimated safely."""


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Observed augmented-minus-control RMSE and a paired block interval."""

    rmse_delta: float
    confidence_low: float
    confidence_high: float
    repetitions: int
    block_size: int
    seed: int


def paired_block_bootstrap_rmse(
    actual: np.ndarray,
    control_prediction: np.ndarray,
    augmented_prediction: np.ndarray,
    block_size: int,
    repetitions: int,
    seed: int,
    *,
    season_labels: np.ndarray | None = None,
) -> PairedBootstrapResult:
    """Estimate a 95% paired block interval using within-season candidate starts."""
    arrays = tuple(
        np.asarray(value, dtype=float)
        for value in (actual, control_prediction, augmented_prediction)
    )
    lengths = {len(value) for value in arrays}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise UncertaintyError("paired forecast arrays must have equal nonzero length")
    sample_size = len(arrays[0])
    if not all(np.isfinite(value).all() for value in arrays):
        raise UncertaintyError("paired forecast arrays must be finite")
    if not 1 <= block_size <= sample_size:
        raise UncertaintyError("block_size must be within the paired sample")
    if repetitions < 100:
        raise UncertaintyError("at least 100 bootstrap repetitions are required")
    if seed < 0:
        raise UncertaintyError("bootstrap seed must be non-negative")
    if season_labels is None:
        labels = np.zeros(sample_size, dtype=int)
    else:
        labels = np.asarray(season_labels)
        if labels.ndim != 1 or len(labels) != sample_size:
            raise UncertaintyError("season labels must match the paired sample")
    observed = _rmse_delta(*arrays)
    random = np.random.default_rng(seed)
    starts = np.array(
        [
            start
            for start in range(sample_size - block_size + 1)
            if np.all(labels[start : start + block_size] == labels[start])
        ],
        dtype=int,
    )
    if len(starts) == 0:
        raise UncertaintyError("no complete within-season block is available")
    block_count = int(np.ceil(sample_size / block_size))
    deltas = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        selected_starts = random.choice(starts, size=block_count, replace=True)
        indices = np.concatenate(
            [start + np.arange(block_size, dtype=int) for start in selected_starts]
        )[:sample_size]
        deltas[repetition] = _rmse_delta(*(value[indices] for value in arrays))
    low, high = np.quantile(deltas, [0.025, 0.975])
    return PairedBootstrapResult(
        observed,
        float(low),
        float(high),
        repetitions,
        block_size,
        seed,
    )


def _rmse_delta(
    actual: np.ndarray, control_prediction: np.ndarray, augmented_prediction: np.ndarray
) -> float:
    control_rmse = float(np.sqrt(np.mean((actual - control_prediction) ** 2)))
    augmented_rmse = float(np.sqrt(np.mean((actual - augmented_prediction) ** 2)))
    return augmented_rmse - control_rmse
