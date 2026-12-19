"""Nominal monthly-template labels, never observed physiological crop stages."""

from datetime import UTC, datetime, timedelta

from .historical_calendars import growing_months


def nominal_week_calendar(start, stop, windows, *, country_matches: bool):
    """Resolve a complete observation week against published month windows.

    Without site timezones, conservatively examine every civil date possible in
    UTC-12 through UTC+14. Labels use the UTC midpoint and planting-year numbering;
    a mixed nominal crop year or overlapping/transitioning cycles stays unresolved.
    Offseason ownership is assigned only when exactly one template exists or a
    single template is active somewhere in the week. No subcrop area is a weight.
    """
    begin, end = (datetime.fromisoformat(str(v).replace("Z", "+00:00")) for v in (start, stop))
    if begin.tzinfo is None or end.tzinfo is None:
        raise ValueError("aware observation-week timestamps required")
    begin, end = begin.astimezone(UTC), end.astimezone(UTC)
    if (end - begin).total_seconds() not in (167 * 3600, 168 * 3600, 169 * 3600):
        raise ValueError("one complete seven-day civil observation week required")
    return _nominal_span_calendar(begin, end, windows, country_matches=country_matches)


def _nominal_span_calendar(begin, end, windows, *, country_matches):
    """Shared resolver; public callers separately validate their interval contract."""
    if type(country_matches) is not bool:
        raise ValueError("actual boolean country/unit identity flag required")
    valid = {}
    for item in windows:
        if len(item) != 2:
            raise ValueError("start/end month pair required")
        months = growing_months(*item)
        valid[tuple(int(v) for v in item)] = set(months)
    base = {
        "calendar_assignment_resolved": False,
        "crop_system": None,
        "crop_stage": None,
        "local_crop_year": None,
        "selected_start_month": None,
        "selected_end_month": None,
        "calendar_representation": "NOMINAL_MONTHLY_TEMPLATE_NOT_OBSERVED_PHENOLOGY",
        "year_convention": "MOST_RECENT_NOMINAL_PLANTING_START_YEAR",
        "date_convention": "UTC_MIDPOINT_WITH_FULL_WEEK_UTC_MINUS12_PLUS14_DATE_ENVELOPE",
        "calendar_scientifically_admitted": False,
    }
    if not country_matches:
        return {**base, "calendar_status": "COUNTRY_UNIT_MISMATCH"}
    if not valid:
        return {**base, "calendar_status": "NO_POSITIVE_NOMINAL_TEMPLATE"}
    first = (begin - timedelta(hours=12)).date()
    last = (end + timedelta(hours=14) - timedelta(microseconds=1)).date()
    dates = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    active_by_date = [{w for w, months in valid.items() if d.month in months} for d in dates]
    if any(len(windows_on_day) > 1 for windows_on_day in active_by_date):
        return {**base, "calendar_status": "OVERLAPPING_NOMINAL_TEMPLATES"}
    possible = set().union(*active_by_date)
    if len(possible) > 1:
        return {**base, "calendar_status": "MULTI_TEMPLATE_TRANSITION_WEEK"}
    if not possible and len(valid) > 1:
        return {**base, "calendar_status": "MULTI_TEMPLATE_OFFSEASON_UNRESOLVED"}
    selected = next(iter(possible if possible else valid))
    planting, harvest = selected
    local_years = {d.year if d.month >= planting else d.year - 1 for d in dates}
    if len(local_years) != 1:
        return {**base, "calendar_status": "NOMINAL_PLANTING_YEAR_BOUNDARY_WEEK"}
    midpoint = (begin + (end - begin) / 2).date()
    offset = (midpoint.month - planting) % 12
    stage = "GROWING" if midpoint.month in valid[selected] else "OFFSEASON"
    return {
        **base,
        "calendar_assignment_resolved": True,
        "calendar_status": "UNIQUE_NOMINAL_TEMPLATE",
        "crop_system": f"MIRCA_WINDOW_{planting:02d}_{harvest:02d}",
        "crop_stage": f"NOMINAL_{stage}_MONTH_OFFSET_{offset:02d}",
        "local_crop_year": next(iter(local_years)),
        "selected_start_month": planting,
        "selected_end_month": harvest,
        "within_week_month_boundary_possible": len({(d.year, d.month) for d in dates}) > 1,
    }
