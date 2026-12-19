"""Account an independently certified absent-only request without invented arrays."""

import json

from .modis_certified_absence import NativePeriodAbsence
from .source_archives import read_retained_response


def reconcile_absence_only_response_pair(folder, json_receipt, csv_receipt, job, *, evidence):
    """Accept exact retained ORNL no-data responses only with complete CMR proof.

    HTTP 400 alone proves nothing. Every original requested period must already
    have independently sealed absence evidence for this exact fixed cell. HTTP
    outages, wrong queries and incomplete multi-period jobs remain unresolved.
    """
    if not isinstance(evidence, NativePeriodAbsence):
        raise ValueError("independently sealed native absence evidence required")
    dates = job["dates"]
    if not dates or len(dates) != len(set(dates)):
        raise ValueError("nonempty unique original dates required")
    records = []
    for date in dates:
        certificate = evidence.lookup(job["site"], job["bbox"], date)
        if certificate is None:
            raise ValueError("all original periods must be independently certified absent")
        records.append(
            dict(
                source_date=date,
                certificate_sha256=evidence.sha256,
                negative_spatial_response_sha256=(certificate["negative_spatial_response_sha256"]),
            )
        )
    message = (
        f"No data available for time period {min(dates)} to {max(dates)} for MOD09A1 "
        f"{float(job['site']['latitude'])} {float(job['site']['longitude'])} combination."
    )
    for fmt, receipt in (("json", json_receipt), ("csv", csv_receipt)):
        if (
            receipt.get("site_id") != job["site"]["site_id"]
            or receipt.get("chunk") != job["chunk"]
            or receipt.get("format") != fmt
            or receipt.get("http_status") != 400
            or receipt.get("cap_reached", True)
            or receipt.get("status") != "RAW_RESPONSE_RETAINED_NOT_ADMISSION"
        ):
            raise ValueError("only exact retained no-data responses can support this accounting")
        raw = read_retained_response(folder, receipt, max_raw_bytes=4 * 1024**2)
        if json.loads(raw) != message:
            raise ValueError(
                "no-data response does not match the exact original product/cell/period"
            )
    return dict(
        requested_dates=list(dates),
        returned_dates=[],
        certified_absent_periods=records,
        absence_only=True,
        scientific_source_admitted=False,
    )
