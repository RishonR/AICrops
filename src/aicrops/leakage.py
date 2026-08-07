"""Executable temporal and availability leakage guards."""

from __future__ import annotations

import pandas as pd


class LeakageError(ValueError):
    """Raised when a feature/target table exposes unavailable future information."""


_REQUIRED_COLUMNS = {"feature_cutoff", "availability_time", "target_start", "target_end"}


def assert_leakage_safe(frame: pd.DataFrame) -> None:
    """Fail loudly unless every feature is timely and every target is forward-only."""
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise LeakageError(f"leakage ledger missing columns: {sorted(missing)}")
    if frame.empty:
        raise LeakageError("leakage ledger cannot be empty")
    parsed = frame.loc[:, list(_REQUIRED_COLUMNS)].apply(pd.to_datetime, utc=True)
    if parsed.isna().any().any():
        raise LeakageError("leakage ledger contains invalid timestamps")
    if (parsed["availability_time"] > parsed["feature_cutoff"]).any():
        raise LeakageError("feature availability occurs after its feature cutoff")
    if (parsed["target_start"] <= parsed["feature_cutoff"]).any():
        raise LeakageError("target must start strictly after the feature cutoff")
    if (parsed["target_end"] <= parsed["target_start"]).any():
        raise LeakageError("target must end strictly after target_start")


def chronological_holdout(frame: pd.DataFrame, test_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically with an embargo preventing train targets from touching test inputs."""
    if test_rows <= 0 or test_rows >= len(frame):
        raise LeakageError("test_rows must be positive and smaller than the dataset")
    required = {"feature_cutoff", "target_start", "target_end"}
    missing = required.difference(frame.columns)
    if missing:
        raise LeakageError(f"chronological split missing columns: {sorted(missing)}")
    ordered = frame.copy()
    for column in required:
        ordered[column] = pd.to_datetime(ordered[column], utc=True)
    ordered = ordered.sort_values("feature_cutoff").reset_index(drop=True)
    test = ordered.tail(test_rows).copy()
    test_start = test["feature_cutoff"].min()
    train = ordered.iloc[:-test_rows].copy()
    train = train.loc[train["target_end"] < test_start].copy()
    if train.empty:
        raise LeakageError("embargo removes all training rows before the final test period")
    return train.reset_index(drop=True), test.reset_index(drop=True)
