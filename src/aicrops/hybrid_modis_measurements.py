"""Approved four-period native measurement mechanics, before scientific admission.

Nominal pixel-centre membership follows the historical whole-cell convention.
The core/possible envelope is a header-coordinate sensitivity, not a bound on
sensor geolocation error. Neither raw means nor QA flags certify physical sources.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .modis_diagnostic import INDICES, complete_periods, footprint_masks, modis_date
from .nominal_calendars import _nominal_span_calendar
from .observation_windows import observation_cutoff
from .research_design import FullCohortStudyDesign


@dataclass(frozen=True)
class CompositeWindow:
    origin: pd.Timestamp
    lag: str
    periods: tuple
    study_design: tuple

    @property
    def start(self):
        return self.periods[0][0]

    @property
    def stop(self):
        return self.periods[-1][1]

    @property
    def dates(self):
        return tuple(modis_date(start) for start, _ in self.periods)

    def validate(self):
        expected = tuple(complete_periods(observation_cutoff(self.origin, self.lag), 4))
        if self.periods != expected:
            raise ValueError("exact latest four complete provider periods required")
        context = dict(self.study_design)
        if context.get("research_mode") != "RETROSPECTIVE_HYBRID_FULL_COHORT":
            raise ValueError("approved hybrid window identity required")


def window_for_origin(origin, lag, *, design):
    if not isinstance(design, FullCohortStudyDesign):
        raise ValueError("approved full-cohort design required")
    origin = pd.Timestamp(origin)
    cutoff = observation_cutoff(origin, lag)
    if origin.year not in range(2017, 2025):
        raise ValueError("development origins only; terminal refused")
    window = CompositeWindow(
        origin, lag, tuple(complete_periods(cutoff, 4)), tuple(design.provenance().items())
    )
    window.validate()
    return window


def nominal_composite_calendar(window, windows, *, country_matches):
    window.validate()
    row = _nominal_span_calendar(
        window.start, window.stop, windows, country_matches=country_matches
    )
    row["date_convention"] = (
        "UTC_MIDPOINT_WITH_FULL_COMPOSITE_SPAN_UTC_MINUS12_PLUS14_DATE_ENVELOPE"
    )
    row["calendar_status"] = row["calendar_status"].replace("_WEEK", "_COMPOSITE_SPAN")
    if "within_week_month_boundary_possible" in row:
        row["within_span_month_boundary_possible"] = row.pop("within_week_month_boundary_possible")
    row.update(
        source_start_inclusive=window.start.isoformat(),
        source_stop_exclusive=window.stop.isoformat(),
        source_midpoint_utc=(window.start + (window.stop - window.start) / 2).isoformat(),
    )
    return row


def nominal_cell_masks(header, bbox):
    core, possible = footprint_masks(header, bbox)
    nr, nc, cell = int(header["nrows"]), int(header["ncols"]), float(header["cellsize"])
    yy, xx = np.indices((nr, nc))
    x = float(header["xllcorner"]) + (xx + 0.5) * cell
    y = float(header["yllcorner"]) + (nr - yy - 0.5) * cell
    radius = 6371007.181
    lat = np.rad2deg(y / radius)
    lon = np.rad2deg(x / (radius * np.cos(y / radius)))
    west, south, east, north = bbox
    nominal = (west <= lon) & (lon < east) & (south <= lat) & (lat < north)
    if not nominal.any() or (core & ~nominal).any() or (nominal & ~possible).any():
        raise ValueError("nominal membership falls outside coordinate sensitivity envelope")
    return nominal, core, possible


def compose_native_four_periods(period_values, period_headers, bbox, *, window):
    """Median QA-valid per-period indices first, then mean over nominal support.

    Inputs must be independently reconciled native period arrays. Missing period
    retrieval is an error, never a scientific NaN. Pixel-level QA NaNs are allowed.
    No gate is inferred from favourable core/possible means or outcome scores.
    """
    window.validate()
    if set(period_values) != set(window.dates):
        raise ValueError("unresolved/missing/extra native period; no composite can be released")
    if set(period_headers) != set(window.dates):
        raise ValueError("complete per-period native grid identities required")
    header = period_headers[window.dates[0]]
    if any(period_headers[date] != header for date in window.dates):
        raise ValueError("native period grids differ; no positional stacking permitted")
    masks = nominal_cell_masks(header, bbox)
    shape = masks[0].shape
    for date in window.dates:
        if set(period_values[date]) != set(INDICES):
            raise ValueError("all four native index arrays required")
        for index in INDICES:
            value = np.asarray(period_values[date][index])
            if value.shape != shape or value.dtype != np.float64 or np.isinf(value).any():
                raise ValueError("matching native float64 finite-or-QA-NaN grids required")
    composites, rows = {}, []
    nominal, core, possible = masks
    nominal_count, core_count, possible_count = (int(m.sum()) for m in masks)
    for index in INDICES:
        stack = np.stack([period_values[date][index] for date in window.dates])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # explicit empty-pixel QA below
            values = np.nanmedian(stack, axis=0)
        composites[index] = values
        finite = np.isfinite(values)
        counts = [int((finite & mask).sum()) for mask in masks]
        count, lower, upper = counts
        passes = count >= 100 and 2 * count >= nominal_count
        conservative_pass = lower >= 100 and 2 * lower >= possible_count
        optimistic_pass = upper >= 100 and 2 * upper >= core_count

        def mean(mask, n, values=values, finite=finite):
            return math.fsum(float(v) / n for v in values[finite & mask]) if n else None

        raw = mean(nominal, count)
        rows.append(
            dict(
                index=index,
                value=raw,
                quality_pass=passes,
                source_resolution="MEASURED" if passes else "QA_EXCLUDED",
                quality_reason="PASS_NOMINAL_50_PERCENT_100_NATIVE_PIXELS"
                if passes
                else "QA_NOMINAL_50_PERCENT_OR_100_NATIVE_PIXELS_FAILURE",
                nominal_support_pixels=nominal_count,
                finite_pixels=count,
                finite_fraction=count / nominal_count,
                core_support_pixels=core_count,
                possible_support_pixels=possible_count,
                finite_pixels_lower=lower,
                finite_pixels_upper=upper,
                core_mean_sensitivity=mean(core, lower),
                possible_mean_sensitivity=mean(possible, upper),
                passes_all_coordinate_memberships=conservative_pass,
                fails_all_coordinate_memberships=not optimistic_pass,
                quality_gate_coordinate_sensitive=conservative_pass != optimistic_pass,
                source_start_inclusive=window.start.isoformat(),
                source_stop_exclusive=window.stop.isoformat(),
                source_dates=";".join(window.dates),
                valid_periods_per_measured_pixel_min=int(
                    np.isfinite(stack)[:, finite & nominal].sum(axis=0).min()
                )
                if count
                else 0,
                native_spatial_support_admitted=False,
                coordinate_envelope_is_absolute_geolocation_bound=False,
            )
        )
    return composites, rows
