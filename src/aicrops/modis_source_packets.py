"""Reconcile native public MOD09A1 packets before diagnostic measurements."""

import csv
import io
import json
from datetime import UTC, datetime, timedelta

import numpy as np

from .modis_diagnostic import checked_indices, footprint_masks
from .source_archives import read_retained_response

BANDS = {f"sur_refl_b{b:02d}" for b in range(1, 8)} | {
    "sur_refl_day_of_year",
    "sur_refl_qc_500m",
    "sur_refl_state_500m",
    "sur_refl_raz",
    "sur_refl_szen",
    "sur_refl_vzen",
}


def reconcile_retained_pair(
    folder, json_receipt, csv_receipt, dates, site, bbox, *, max_raw_bytes=4 * 1024**2
):
    """Identical native source contract for plain or losslessly retained responses."""
    for receipt in [json_receipt, csv_receipt]:
        if (
            receipt.get("http_status") != 200
            or receipt.get("cap_reached", True)
            or receipt.get("status") != "RAW_RESPONSE_RETAINED_NOT_ADMISSION"
        ):
            raise ValueError("incomplete/error response is not source admission")
    packet = json.loads(
        read_retained_response(folder, json_receipt, max_raw_bytes=max_raw_bytes).decode("utf-8")
    )
    text = read_retained_response(folder, csv_receipt, max_raw_bytes=max_raw_bytes).decode("utf-8")
    return reconcile_pair(packet, text, dates, site, bbox)


def reconcile_pair(packet, csv_text, dates, site, bbox):
    if (
        abs(float(packet["latitude"]) - float(site["latitude"])) > 1e-8
        or abs(float(packet["longitude"]) - float(site["longitude"])) > 1e-8
    ):
        raise ValueError("subset coordinates differ from fixed site")
    header = {k: packet[k] for k in ["xllcorner", "yllcorner", "cellsize", "nrows", "ncols"]}
    core, possible = footprint_masks(header, bbox)
    nr, nc = header["nrows"], header["ncols"]
    rows = {}
    for row in packet["subset"]:
        key = row["modis_date"], row["band"]
        if key in rows or key[1] not in BANDS or key[0] not in dates:
            raise ValueError("duplicate/unexpected source date or band")
        if len(row["data"]) != nr * nc or any(type(v) is not int for v in row["data"]):
            raise ValueError("native unscaled integer grid required")
        date = datetime.strptime(key[0], "A%Y%j").replace(tzinfo=UTC)
        if row["calendar_date"] != date.date().isoformat() or (date.timetuple().tm_yday - 1) % 8:
            raise ValueError("incorrect composite calendar/date label")
        rows[key] = row
    expected = {(date, band) for date in dates for band in BANDS}
    if set(rows) != expected:
        raise ValueError("incomplete required source band/date rectangle")
    seen, products = set(), {}
    for row in csv.reader(io.StringIO(csv_text)):
        product, date, tile, version, production, band = row[0].split(".", 5)
        if product != "MOD09A1" or version != "061":
            raise ValueError("source product/collection mismatch")
        key = date, band
        if key in seen or key not in rows:
            raise ValueError("CSV date/band mismatch")
        seen.add(key)
        jr = rows[key]
        if (
            jr["tile"] != tile
            or jr["proc_date"] != production
            or [int(v) for v in row[5:]] != jr["data"]
        ):
            raise ValueError("CSV/JSON source identity or array disagreement")
        if row[1:3] != [product, date] or row[4] != production:
            raise ValueError("inconsistent CSV metadata columns")
        source_id = ".".join([product, date, tile, version, production])
        if date in products and products[date] != source_id:
            raise ValueError("mixed source products within a composite")
        products[date] = source_id
    if seen != expected:
        raise ValueError("incomplete exact CSV/JSON reconciliation")
    periods = {}
    for date in dates:
        start = datetime.strptime(date, "A%Y%j").replace(tzinfo=UTC)
        stop = min(start + timedelta(days=8), datetime(start.year + 1, 1, 1, tzinfo=UTC))
        bands = {band: np.asarray(rows[(date, band)]["data"]).reshape(nr, nc) for band in BANDS}
        periods[date] = checked_indices(bands, start, stop)
    return dict(header=header, core=core, possible=possible, periods=periods, products=products)
