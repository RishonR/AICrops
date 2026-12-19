"""Independent checks of source periods, zero-area records and spatial orientation."""

import io

import pandas as pd
import pytest

from aicrops.historical_calendars import (
    CalendarSourceError,
    growing_months,
    parse_ccc,
    parse_unit_names,
    sample_ascii_units,
)


def text(rows):
    return (
        "MIRCA2000 Version 1.1 Condensed cropping calendars of rainfed crops\n"
        "format\nfields\nmonths\n" + rows
    )


def test_zero_area_is_preserved_but_not_an_active_cycle_and_order_is_not_season_name():
    declarations, periods = parse_ccc(
        text("32001 2 2 0.00 11 4 150.25 9 3\n32001 1 0\n"), "rainfed"
    )
    assert declarations.declared_subcrops.tolist() == [2, 0]
    assert periods.positive_area.tolist() == [False, True]
    assert periods.subcrop_ordinal.tolist() == [1, 2]
    assert periods.source_span_months.tolist() == [6, 7]
    assert growing_months(9, 3) == (9, 10, 11, 12, 1, 2, 3)
    assert growing_months(7, 7) == (7,)


@pytest.mark.parametrize(
    "rows",
    ["32001 2 1 10 9\n", "32001 2 1 -10 9 3\n", "32001 2 1 10 0 3\n", "32001 2 0\n32001 2 0\n"],
)
def test_bad_periods_and_duplicate_records_refused(rows):
    with pytest.raises(CalendarSourceError):
        parse_ccc(text(rows), "rainfed")


def test_selected_crop_cannot_silently_certify_corrupt_out_of_scope_crop():
    source = text("32001 2 1 10 9 3\n212000 11 1 -64.48 3 10\n")
    declarations, periods = parse_ccc(source, "rainfed", crop_class=2)
    assert set(periods.crop_class) == {2}
    assert not declarations.loc[declarations.crop_class.eq(11), "period_values_validated"].any()
    with pytest.raises(CalendarSourceError, match="nonnegative"):
        parse_ccc(source, "rainfed", crop_class=11)
    with pytest.raises(CalendarSourceError, match="nonnegative"):
        parse_ccc(source, "rainfed")


def grid(body="101 102\n201 202\n"):
    return io.BytesIO(
        (
            "ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n" + body
        ).encode()
    )


def test_spatial_lookup_is_north_to_south_without_neighbor_substitution():
    sites = pd.DataFrame(
        {"site_id": ["northwest", "southeast"], "longitude": [0.5, 1.5], "latitude": [1.5, 0.5]}
    )
    sampled, header = sample_ascii_units(grid(), sites)
    assert dict(zip(sampled.site_id, sampled.calendar_unit_id, strict=True)) == {
        "northwest": 101,
        "southeast": 202,
    }
    assert sampled.calendar_grid_row.tolist() == [0, 1]
    assert header["ncols"] == 2


@pytest.mark.parametrize("body", ["101 102\n", "101 102 103\n201 202\n", "101 102\n201 202\nextra"])
def test_truncated_wide_or_trailing_grid_refused(body):
    site = pd.DataFrame({"site_id": ["one"], "longitude": [0.5], "latitude": [1.5]})
    with pytest.raises(CalendarSourceError):
        sample_ascii_units(grid(body), site)


def test_source_unit_names_are_not_silently_overwritten():
    assert parse_unit_names("UnitCode\tUnitName\n32001\tArgentina_Buenos Aires\n") == {
        32001: "Argentina_Buenos Aires"
    }
    with pytest.raises(CalendarSourceError):
        parse_unit_names("UnitCode\tUnitName\n32001\tA\n32001\tB\n")
