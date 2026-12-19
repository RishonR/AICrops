"""Exploratory MOD09A1 measurement mechanics; no primary-source authority."""

from datetime import UTC, datetime, timedelta

import numpy as np

REQUIRED_BANDS = (1, 2, 3, 6, 7)
INDICES = ("ndvi", "evi", "ndmi", "nbr2")


def complete_periods(cutoff, count):
    """Latest count provider periods whose full stop is strictly before cutoff."""
    if cutoff.tzinfo is None or count < 1:
        raise ValueError("aware cutoff and positive composite count required")
    cutoff = cutoff.astimezone(UTC)
    periods = []
    for year in [cutoff.year - 1, cutoff.year]:
        stop_year = datetime(year + 1, 1, 1, tzinfo=UTC)
        start = datetime(year, 1, 1, tzinfo=UTC)
        while start < stop_year:
            stop = min(start + timedelta(days=8), stop_year)
            if stop < cutoff:
                periods.append((start, stop))
            start = stop
    if len(periods) < count:
        raise ValueError("not enough complete periods")
    return periods[-count:]


def modis_date(date):
    return date.strftime("A%Y%j")


def checked_indices(bands, start, stop):
    """Strict product-specific diagnostic QA, all four indices, no resampling."""
    required = [f"sur_refl_b{b:02d}" for b in REQUIRED_BANDS]
    required += ["sur_refl_qc_500m", "sur_refl_state_500m", "sur_refl_day_of_year"]
    arrays = {}
    shape = None
    for name in required:
        arr = np.asarray(bands[name])
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("source values must be unscaled integer arrays")
        if shape is not None and shape != arr.shape:
            raise ValueError("band shape mismatch")
        shape = arr.shape
        arrays[name] = arr.astype(np.int64)
    qc, state = arrays["sur_refl_qc_500m"], arrays["sur_refl_state_500m"]
    if np.any((qc < -1) | (qc > 2**32 - 1)) or np.any((state < 0) | (state > 65535)):
        raise ValueError("out-of-range QA encoding")
    good = (qc >= 0) & (qc < 2**32 - 1) & (state != 65535)
    good &= ((qc & 3) == 0) & (((qc >> 30) & 1) == 1)
    good &= ((state & 3) == 0) & (((state >> 3) & 7) == 1)
    good &= (((state >> 6) & 3) != 3) & (((state >> 8) & 3) == 0)
    for bit in [2, 10, 12, 13, 15]:
        good &= ((state >> bit) & 1) == 0
    refl = []
    for number in REQUIRED_BANDS:
        raw = arrays[f"sur_refl_b{number:02d}"]
        good &= ((qc >> (2 + 4 * (number - 1))) & 15) == 0
        good &= (raw >= -100) & (raw <= 16000)
        refl.append(raw)
    doy = arrays["sur_refl_day_of_year"]
    last = (stop - timedelta(days=1)).timetuple().tm_yday
    good &= (doy >= start.timetuple().tm_yday) & (doy <= last)
    r, n, b, s1, s2 = refl
    quantities = [
        (n - r, n + r),
        # Raw reflectance integers encode 1e-4 units. Doubled raw-unit EVI
        # avoids declaring an exact zero finite after floating roundoff.
        (5 * (n - r), 2 * n + 12 * r - 15 * b + 20000),
        (n - s1, n + s1),
        (s1 - s2, s1 + s2),
    ]
    result = {}
    for name, (numerator, denominator) in zip(INDICES, quantities, strict=True):
        out = np.full(shape, np.nan, dtype=np.float64)
        np.divide(numerator, denominator, out=out, where=good & (denominator != 0))
        result[name] = out
    return result


def footprint_masks(header, bbox, uncertainty_metres=1.0):
    """Diagnostic centre membership lower/upper bounds over header offsets.

    This is a stated coordinate sensitivity envelope, not certified absolute
    geolocation accuracy. Both counts must be reported; no centimetre claim.
    """
    if uncertainty_metres <= 0:
        raise ValueError("positive coordinate sensitivity envelope required")
    nr, nc, cell = header["nrows"], header["ncols"], header["cellsize"]
    if nr < 1 or nc < 1 or not 463.30 < cell < 463.33:
        raise ValueError("unexpected MODIS 500m native grid")
    yy, xx = np.indices((nr, nc))
    x = float(header["xllcorner"]) + (xx + 0.5) * cell
    y = float(header["yllcorner"]) + (nr - yy - 0.5) * cell
    radius = 6371007.181
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 < south < north < 90):
        raise ValueError("ordered nonpolar geographic cell bbox required")
    # Analytic extrema of x=R*longitude*cos(latitude) over the complete
    # rectangle include the equator when it is inside the latitude interval.
    # Checking only support-centre rows can otherwise miss a narrow corner.
    latitudes = [south, north] + ([0] if south < 0 < north else [])
    projected_x = [
        radius * np.deg2rad(lon) * np.cos(np.deg2rad(lat))
        for lon in [west, east]
        for lat in latitudes
    ]
    xll, yll = float(header["xllcorner"]), float(header["yllcorner"])
    margin = uncertainty_metres
    if not (
        xll < min(projected_x) - margin
        and xll + nc * cell > max(projected_x) + margin
        and yll < radius * np.deg2rad(south) - margin
        and yll + nr * cell > radius * np.deg2rad(north) + margin
    ):
        raise ValueError("subset does not securely enclose complete support cell")
    variants = []
    for dx in [-uncertainty_metres, uncertainty_metres]:
        for dy in [-uncertainty_metres, uncertainty_metres]:
            lat = np.rad2deg((y + dy) / radius)
            lon = np.rad2deg((x + dx) / (radius * np.cos((y + dy) / radius)))
            variants.append((west <= lon) & (lon < east) & (south <= lat) & (lat < north))
    core = np.logical_and.reduce(variants)
    possible = np.logical_or.reduce(variants)
    # Require the requested subset to surround the complete cell, including the
    # offset envelope. A cell reaching the subset boundary is unresolved.
    if not core.any() or any(
        (possible[0].any(), possible[-1].any(), possible[:, 0].any(), possible[:, -1].any())
    ):
        raise ValueError("subset does not securely enclose complete support cell")
    return core, possible
