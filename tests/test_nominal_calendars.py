"""Synthetic source-template examples; not ground-truth agronomic validation."""

import pytest

from aicrops.nominal_calendars import nominal_week_calendar


def label(start, windows, *, country_matches=True):
    from datetime import datetime, timedelta

    begin = datetime.fromisoformat(start)
    return nominal_week_calendar(
        begin.isoformat(),
        (begin + timedelta(days=7)).isoformat(),
        windows,
        country_matches=country_matches,
    )


def test_wrapping_southern_cycle_uses_planting_year_and_nominal_month():
    row = label("2021-02-08T05:00:00+00:00", [(11, 4)])
    assert row["calendar_assignment_resolved"]
    assert row["local_crop_year"] == 2020
    assert row["crop_stage"] == "NOMINAL_GROWING_MONTH_OFFSET_03"
    assert not row["calendar_scientifically_admitted"]


def test_single_template_offseason_retains_last_planting_cycle():
    row = label("2021-07-12T05:00:00+00:00", [(11, 4)])
    assert row["local_crop_year"] == 2020
    assert row["crop_stage"] == "NOMINAL_OFFSEASON_MONTH_OFFSET_08"


@pytest.mark.parametrize(
    "start,expected",
    [
        ("2021-06-07T05:00:00+00:00", "MIRCA_WINDOW_05_09"),
        ("2021-11-08T06:00:00+00:00", "MIRCA_WINDOW_10_02"),
    ],
)
def test_disjoint_multiple_cycles_are_resolved_where_unique(start, expected):
    row = label(start, [(5, 9), (10, 2)])
    assert row["calendar_assignment_resolved"] and row["crop_system"] == expected


@pytest.mark.parametrize(
    "start,windows,status",
    [
        ("2021-05-10T05:00:00+00:00", [(1, 6), (4, 10)], "OVERLAPPING_NOMINAL_TEMPLATES"),
        ("2021-09-27T05:00:00+00:00", [(5, 9), (10, 2)], "MULTI_TEMPLATE_TRANSITION_WEEK"),
        ("2021-03-08T06:00:00+00:00", [(5, 9), (10, 2)], "MULTI_TEMPLATE_OFFSEASON_UNRESOLVED"),
        ("2021-10-25T05:00:00+00:00", [(11, 4)], "NOMINAL_PLANTING_YEAR_BOUNDARY_WEEK"),
    ],
)
def test_ambiguous_week_never_gets_a_convenient_cycle(start, windows, status):
    row = label(start, windows)
    assert not row["calendar_assignment_resolved"] and row["calendar_status"] == status
    assert row["crop_system"] is None and row["local_crop_year"] is None


def test_duplicate_irrigation_windows_do_not_duplicate_or_weight_cycle():
    row = label("2021-06-07T05:00:00+00:00", [(5, 9), (5, 9)])
    assert row == label("2021-06-07T05:00:00+00:00", [(5, 9)])


def test_country_mismatch_never_borrows_neighbor_template():
    row = label("2021-06-07T05:00:00+00:00", [(5, 9)], country_matches=False)
    assert row["calendar_status"] == "COUNTRY_UNIT_MISMATCH"
    assert not row["calendar_assignment_resolved"]


@pytest.mark.parametrize(
    "start,stop", [("2021-05-01", "2021-05-08"), ("2021-05-01T00:00Z", "2021-05-15T00:00Z")]
)
def test_naive_or_nonweekly_windows_refused(start, stop):
    with pytest.raises(ValueError):
        nominal_week_calendar(start, stop, [(5, 9)], country_matches=True)
