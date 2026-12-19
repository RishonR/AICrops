"""Native composite and full-span calendar checks; no real forecast outcomes."""

import math
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from aicrops.hybrid_modis_measurements import (
    compose_native_four_periods,
    nominal_cell_masks,
    nominal_composite_calendar,
    window_for_origin,
)
from aicrops.nominal_calendars import nominal_week_calendar
from aicrops.research_design import FullCohortStudyDesign

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def design():
    return FullCohortStudyDesign(
        ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    )


def window(design, date="2021-07-09T20:00:00Z"):
    return window_for_origin(date, "1d", design=design)


def native_fixture(design):
    spec = window(design)
    header = dict(nrows=40, ncols=40, cellsize=463.3127165, xllcorner=0.0, yllcorner=0.0)
    bbox = [0.03, 0.03, 0.12, 0.12]
    mask = nominal_cell_masks(header, bbox)[0]
    selected = np.flatnonzero(mask)
    values = {}
    for number, date in enumerate(spec.dates):
        array = np.full((40, 40), np.nan)
        split = len(selected) // 2
        array.flat[selected[:split]] = number if number < 2 else np.nan
        array.flat[selected[split:]] = 100 + number
        values[date] = {name: array.copy() for name in ("ndvi", "evi", "ndmi", "nbr2")}
    return spec, header, bbox, values


def test_native_centres_match_scalar_inverse_projection(design):
    _, header, bbox, _ = native_fixture(design)
    nominal, core, possible = nominal_cell_masks(header, bbox)
    expected = np.zeros_like(nominal)
    for row in range(40):
        for col in range(40):
            x = (col + 0.5) * header["cellsize"]
            y = (40 - row - 0.5) * header["cellsize"]
            latitude = y * 180 / (6371007.181 * math.pi)
            longitude = x * 180 / (6371007.181 * math.pi * math.cos(y / 6371007.181))
            expected[row, col] = bbox[0] <= longitude < bbox[2] and bbox[1] <= latitude < bbox[3]
    np.testing.assert_array_equal(nominal, expected)
    assert (core <= nominal).all() and (nominal <= possible).all()


def test_pixelwise_median_precedes_spatial_mean_and_padding_is_excluded(design):
    spec, header, bbox, values = native_fixture(design)
    headers = {date: header.copy() for date in spec.dates}
    arrays, rows = compose_native_four_periods(values, headers, bbox, window=spec)
    mask = nominal_cell_masks(header, bbox)[0]
    scalar = []
    for pixel in np.flatnonzero(mask):
        finite = sorted(
            Fraction.from_float(float(values[date]["ndvi"].flat[pixel]))
            for date in spec.dates
            if np.isfinite(values[date]["ndvi"].flat[pixel])
        )
        count = len(finite)
        median = (finite[(count - 1) // 2] + finite[count // 2]) / 2
        assert arrays["ndvi"].flat[pixel] == float(median)
        scalar.append(median)
    expected = float(sum(scalar, Fraction()) / len(scalar))
    assert rows[0]["value"] == pytest.approx(expected, abs=1e-12)
    assert rows[0]["valid_periods_per_measured_pixel_min"] == 2
    assert rows[0]["quality_pass"] and not rows[0]["native_spatial_support_admitted"]
    incorrect = np.median([np.nanmean(values[date]["ndvi"]) for date in spec.dates])
    assert abs(expected - incorrect) > 10  # averaging periods first changes the measurement
    assert rows[0]["nominal_support_pixels"] == int(mask.sum())


def test_complete_empty_qa_is_not_missing_source_processing(design):
    spec, header, bbox, values = native_fixture(design)
    for date in values:
        values[date]["evi"][:] = np.nan
    _, rows = compose_native_four_periods(
        values, {date: header.copy() for date in spec.dates}, bbox, window=spec
    )
    evi = next(row for row in rows if row["index"] == "evi")
    assert evi["value"] is None and not evi["quality_pass"]
    assert evi["source_resolution"] == "QA_EXCLUDED"
    assert evi["finite_pixels"] == 0


@pytest.mark.parametrize("fault", ["missing_period", "shifted_grid", "infinite", "wrong_width"])
def test_unresolved_or_misaligned_sources_refused(design, fault):
    spec, header, bbox, values = native_fixture(design)
    headers = {date: header.copy() for date in spec.dates}
    if fault == "missing_period":
        del values[spec.dates[0]]
    elif fault == "shifted_grid":
        headers[spec.dates[0]]["xllcorner"] = 1.0
    elif fault == "infinite":
        values[spec.dates[0]]["ndvi"][0, 0] = np.inf
    else:
        values[spec.dates[0]]["ndvi"] = values[spec.dates[0]]["ndvi"][:-1]
    with pytest.raises(ValueError):
        compose_native_four_periods(values, headers, bbox, window=spec)


def test_southern_midpoint_calendar_and_non_32_day_year_end(design):
    spec = window(design, "2021-03-01T20:00:00Z")
    row = nominal_composite_calendar(spec, [(11, 4)], country_matches=True)
    assert row["calendar_assignment_resolved"] and row["local_crop_year"] == 2020
    assert row["crop_stage"].startswith("NOMINAL_GROWING")
    short = window(design, "2018-01-15T20:00:00Z")
    assert (short.stop - short.start).days == 29
    with pytest.raises(ValueError, match="seven-day"):
        nominal_week_calendar(
            short.start.isoformat(), short.stop.isoformat(), [(11, 4)], country_matches=True
        )


@pytest.mark.parametrize(
    "date,windows,status",
    [
        ("2021-10-22T20:00:00Z", [(5, 9), (10, 2)], "MULTI_TEMPLATE_TRANSITION_COMPOSITE_SPAN"),
        ("2021-05-25T20:00:00Z", [(5, 9)], "NOMINAL_PLANTING_YEAR_BOUNDARY_COMPOSITE_SPAN"),
    ],
)
def test_full_span_never_invents_midpoint_only_cycle_ownership(design, date, windows, status):
    row = nominal_composite_calendar(window(design, date), windows, country_matches=True)
    assert not row["calendar_assignment_resolved"]
    assert row["calendar_status"] == status
    assert row["local_crop_year"] is None and row["crop_stage"] is None


def test_wrong_periods_or_terminal_origins_refused(design):
    spec = window(design)
    with pytest.raises(ValueError, match="latest four"):
        replace(spec, periods=spec.periods[:-1]).validate()
    with pytest.raises(ValueError, match="terminal"):
        window_for_origin(datetime(2025, 7, 9, tzinfo=UTC), "1d", design=design)
