from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from scripts.run_phase4b_state_year import (
    CorrectedWindowFailure,
    _execute_corrected_window,
    _valid_week,
    _windows,
)


def test_state_year_windows_are_frozen_and_year_specific() -> None:
    windows = _windows(2020)
    assert len(windows) == 28
    assert windows[0] == "2020_20200413"
    assert all(window.startswith("2020_") for window in windows)


def test_state_year_windows_include_primary_and_prior_robustness_weeks() -> None:
    windows = _windows(2021)
    assert len(windows) == 27
    assert windows[0] == "2021_20210419"
    assert windows[-1] == "2021_20211018"


def test_valid_week_fails_closed_on_identity_or_status(tmp_path: Path) -> None:
    path = tmp_path / "week.json"
    path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "mismatch_count": 0,
                "authority_key": "Illinois|2020_20200427",
                "candidate_weekly_row": {"state": "Illinois"},
            }
        )
    )
    assert _valid_week(path, "Illinois|2020_20200427")
    assert not _valid_week(path, "Iowa|2020_20200427")


def test_corrected_window_failure_preserves_child_root_cause(tmp_path: Path) -> None:
    output = tmp_path / "missing-result.json"
    log_path = tmp_path / "state-year.log"
    command = [
        sys.executable,
        "-c",
        "print('ValueError: deepest child failure'); raise SystemExit(23)",
    ]

    with pytest.raises(CorrectedWindowFailure) as caught:
        _execute_corrected_window(
            command,
            cwd=tmp_path,
            log_path=log_path,
            output=output,
            authority_key="Illinois|2020_20200427",
        )

    assert caught.value.details == {
        "authority_key": "Illinois|2020_20200427",
        "child_command": command,
        "child_returncode": 23,
        "child_log_path": str(log_path.resolve()),
        "child_status_path": str((tmp_path / "missing-result_status.json").resolve()),
        "child_status": None,
        "child_error_type": "ValueError",
        "child_error": "deepest child failure",
        "week_validation_reasons": ["result_missing"],
    }
