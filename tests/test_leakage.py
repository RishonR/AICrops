"""TDD coverage for executable leakage guards."""

from __future__ import annotations

import pandas as pd
import pytest

from aicrops.leakage import LeakageError, assert_leakage_safe, chronological_holdout


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature_cutoff": pd.to_datetime(["2024-06-03", "2024-06-10"], utc=True),
            "availability_time": pd.to_datetime(["2024-06-03", "2024-06-10"], utc=True),
            "target_start": pd.to_datetime(["2024-06-04", "2024-06-11"], utc=True),
            "target_end": pd.to_datetime(["2024-06-07", "2024-06-14"], utc=True),
        }
    )


def test_leakage_guard_accepts_strictly_available_forward_targets() -> None:
    assert_leakage_safe(_frame())


def test_leakage_guard_rejects_future_availability_and_target_overlap() -> None:
    future = _frame()
    future.loc[0, "availability_time"] = pd.Timestamp("2024-06-04", tz="UTC")
    with pytest.raises(LeakageError, match="availability"):
        assert_leakage_safe(future)

    overlap = _frame()
    overlap.loc[0, "target_start"] = overlap.loc[0, "feature_cutoff"]
    with pytest.raises(LeakageError, match="target"):
        assert_leakage_safe(overlap)


def test_chronological_holdout_has_no_target_overlap_with_test_start() -> None:
    frame = pd.DataFrame(
        {
            "feature_cutoff": pd.to_datetime(
                ["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22"], utc=True
            ),
            "target_start": pd.to_datetime(
                ["2024-01-02", "2024-01-09", "2024-01-16", "2024-01-23"], utc=True
            ),
            "target_end": pd.to_datetime(
                ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"], utc=True
            ),
        }
    )
    train, test = chronological_holdout(frame, test_rows=1)
    assert train["target_end"].max() < test["feature_cutoff"].min()
    assert len(test) == 1
