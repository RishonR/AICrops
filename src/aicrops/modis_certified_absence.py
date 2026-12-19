"""Explicit native product absence; no manufactured pixels or shorter composites."""

import hashlib
import json
from pathlib import Path

from .modis_source_packets import reconcile_pair
from .source_archives import read_retained_response

ABSENCE_REPLAY_SHA = "c87ecd472b986cd5bb07df95b9f613cc8acb0f3d5016edd9a6ba6ce8388a4fce"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativePeriodAbsence:
    """Load the independently replayed fixed-roster A2022289 catalogue evidence.

    This resolves native source existence only. It does not admit the full source
    dataset, represent missing pixels, or authorize a three-period composite.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = sha(self.path)
        if self.sha256 != ABSENCE_REPLAY_SHA:
            raise ValueError("native absence record differs from independent replay seal")
        record = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            record["status"] != "PASS_FULL_ORIGINAL_ROSTER_NATIVE_PERIOD_ABSENCE_REPLAY"
            or record["original_sites"] != 162
            or record["countries"] != 27
            or record["source_period"] != "A2022289"
            or record["exact_spatial_zero_queries"] != 162
            or record["original_four_period_requirement_changed"] is not False
        ):
            raise ValueError("complete fixed-roster period-absence replay required")
        for name, digest in record["inputs_sha256"].items():
            if sha(name) != digest:
                raise ValueError("native absence evidence input bytes changed")
        if sha(self.path.with_name("verifier_as_run.py")) != record["verifier_sha256"]:
            raise ValueError("native absence verifier bytes changed")
        self.records = {}
        for row in record["records"]:
            key = row["site_id"], row["source_date"]
            if (
                key in self.records
                or row["product"] != "MOD09A1"
                or row["collection"] != "061"
                or row["source_date"] != "A2022289"
                or row["native_period_resolution"] != "CATALOGUE_CERTIFIED_SOURCE_ABSENT"
            ):
                raise ValueError("duplicate or incompatible native absence identity")
            self.records[key] = row
        if len(self.records) != 162:
            raise ValueError("native absence roster must remain complete")

    def lookup(self, site, bbox, date):
        row = self.records.get((site["site_id"], date))
        if row is not None and row["bbox"] != list(bbox):
            raise ValueError("native absence evidence does not cover this exact fixed cell")
        return row


def reconcile_pair_with_absence(packet, csv_text, dates, site, bbox, *, evidence):
    """Keep all returned products while separately certifying missing native dates.

    The original requested dates remain unchanged. Every unreturned date must
    have independent complete-catalogue evidence. All returned bands, arrays,
    coordinates and JSON/CSV identities still pass the original strict parser.
    """
    if not isinstance(evidence, NativePeriodAbsence):
        raise ValueError("independently sealed native-period absence evidence required")
    if not dates or len(set(dates)) != len(dates):
        raise ValueError("nonempty unique original native dates required")
    observed = {row["modis_date"] for row in packet["subset"]}
    if observed - set(dates):
        raise ValueError("unexpected source period outside original request")
    absent = []
    for date in dates:
        certificate = evidence.lookup(site, bbox, date)
        if certificate is not None and date in observed:
            raise ValueError("returned product contradicts sealed catalogue absence")
        if date not in observed:
            if certificate is None:
                raise ValueError("uncertified missing native period remains unresolved processing")
            absent.append(
                dict(
                    source_date=date,
                    certificate_sha256=evidence.sha256,
                    negative_spatial_response_sha256=(
                        certificate["negative_spatial_response_sha256"]
                    ),
                )
            )
    present_dates = [date for date in dates if date in observed]
    decoded = reconcile_pair(packet, csv_text, present_dates, site, bbox)
    decoded.update(
        requested_dates=list(dates),
        returned_dates=present_dates,
        certified_absent_periods=absent,
        scientific_source_admitted=False,
    )
    if set(decoded["periods"]) != observed:
        raise ValueError("decoded native period set changed")
    return decoded


def reconcile_retained_pair_with_absence(
    folder, json_receipt, csv_receipt, dates, site, bbox, *, evidence, max_raw_bytes=4 * 1024**2
):
    for receipt in (json_receipt, csv_receipt):
        if (
            receipt.get("http_status") != 200
            or receipt.get("cap_reached", True)
            or receipt.get("status") != "RAW_RESPONSE_RETAINED_NOT_ADMISSION"
        ):
            raise ValueError("failed retrieval cannot be replaced by source-absence evidence")
    packet = json.loads(
        read_retained_response(folder, json_receipt, max_raw_bytes=max_raw_bytes).decode("utf-8")
    )
    csv_text = read_retained_response(folder, csv_receipt, max_raw_bytes=max_raw_bytes).decode(
        "utf-8"
    )
    return reconcile_pair_with_absence(packet, csv_text, dates, site, bbox, evidence=evidence)


def resolve_four_period_sources(dates, observed_dates, site, bbox, *, evidence):
    """Unfinished processing takes precedence even when one period is absent."""
    if len(dates) != 4 or len(set(dates)) != 4:
        raise ValueError("the original four unique native periods remain required")
    absent, unresolved = [], []
    observed_dates = set(observed_dates)
    for date in dates:
        certificate = evidence.lookup(site, bbox, date)
        if date in observed_dates:
            if certificate is not None:
                raise ValueError("observed period contradicts sealed catalogue absence")
        elif certificate is not None:
            absent.append(date)
        else:
            unresolved.append(date)
    resolution = (
        "UNRESOLVED_PROCESSING"
        if unresolved
        else "SOURCE_ABSENT"
        if absent
        else "ALL_NATIVE_PERIODS_OBSERVED"
    )
    return dict(
        resolution=resolution,
        certified_absent_dates=sorted(absent),
        unresolved_dates=sorted(unresolved),
    )
