"""Independent scalar native QA, pixel medians and Decimal spatial means.

Replays every candidate index row, including unresolved source obligations.
It does not establish crop purity, national representativeness or model readiness.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import pandas as pd
from verify_modis_geography_screen import (
    receipt_payload_size,
    scalar_support,
    scalar_values,
    source_bytes,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decoded(group, fmt):
    descriptor = group["descriptor"]
    if group["kind"] == "VERIFIED_2017_SUMMARY":
        path = Path(descriptor[fmt + "_path"])
        assert sha(path) == descriptor[fmt + "_sha256"]
        return source_bytes(
            path,
            descriptor[fmt + "_raw_response_sha256"],
            descriptor[fmt + "_raw_response_bytes"],
            descriptor[fmt + "_storage_format"],
        )
    receipt = descriptor[fmt + "_receipt"]
    assert receipt["http_status"] == 200 and not receipt["cap_reached"]
    path = Path(descriptor[fmt + "_capture"]) / receipt["file"]
    receipt_payload_size(path, receipt)
    return source_bytes(
        path,
        receipt.get("raw_response_sha256"),
        receipt.get("raw_response_bytes"),
        receipt.get("storage_format", "raw"),
    )


def nominal_indices(header, bbox):
    result = set()
    west, south, east, north = bbox
    for row in range(header["nrows"]):
        for col in range(header["ncols"]):
            x = float(header["xllcorner"]) + (col + 0.5) * header["cellsize"]
            y = float(header["yllcorner"]) + (header["nrows"] - row - 0.5) * header["cellsize"]
            latitude = math.degrees(y / 6371007.181)
            longitude = math.degrees(x / (6371007.181 * math.cos(y / 6371007.181)))
            if west <= longitude < east and south <= latitude < north:
                result.add(row * header["ncols"] + col)
    return result


def scalar_median(values):
    finite = sorted(v for v in values if v is not None)
    if not finite:
        return None
    n = len(finite)
    return (finite[(n - 1) // 2] + finite[n // 2]) / 2


def check_mean(got, values):
    if not values:
        assert pd.isna(got)
        return
    with localcontext() as context:
        context.prec = 80
        expected = float(sum(map(Decimal.from_float, values), Decimal()) / Decimal(len(values)))
    assert math.isclose(float(got), expected, rel_tol=1e-12, abs_tol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    status_path = args.candidate / "status.json"
    status = load(status_path)
    assert (
        status["status"] == "TERMINAL_REAL_MEASUREMENT_CANDIDATE_WITH_UNRESOLVED_SOURCE_OBLIGATIONS"
    )
    for name, digest in status["inputs_sha256"].items():
        assert sha(name) == digest
    for name, digest in status["output_sha256"].items():
        assert sha(args.candidate / name) == digest
    absence = {}
    absence_sha = status.get("native_absence_replay_sha256")
    if absence_sha is not None:
        assert absence_sha == "c87ecd472b986cd5bb07df95b9f613cc8acb0f3d5016edd9a6ba6ce8388a4fce"
        paths = [Path(p) for p, digest in status["inputs_sha256"].items() if digest == absence_sha]
        assert len(paths) == 1
        certificate = load(paths[0])
        assert certificate["status"] == "PASS_FULL_ORIGINAL_ROSTER_NATIVE_PERIOD_ABSENCE_REPLAY"
        assert sha(paths[0].with_name("verifier_as_run.py")) == certificate["verifier_sha256"]
        for name, digest in certificate["inputs_sha256"].items():
            assert sha(name) == digest
        for record in certificate["records"]:
            key = record["site_id"], record["source_date"]
            assert key not in absence and record["source_date"] == "A2022289"
            assert record["product"] == "MOD09A1" and record["collection"] == "061"
            absence[key] = record["bbox"]
        assert len(absence) == 162
    original_path = next(
        Path(p)
        for p in status["inputs_sha256"]
        if p.endswith("primary_whole_cell_week_pilot_v2\\plan.json")
    )
    jobs = {j["site"]["site_id"]: j for j in load(original_path)["spec"]["jobs"]}
    groups = defaultdict(list)
    for group in load(args.candidate / "source_groups.json"):
        groups[group["site_id"]].append(group)
    candidate = pd.read_parquet(args.candidate / "foreign_measurement_candidates.parquet")
    requirements = pd.read_parquet(args.requirements / "foreign_observation_requirements.parquet")
    keys = ["observation_id", "index"]
    assert len(candidate) == len(requirements) == 135432
    assert not candidate.duplicated(keys).any()
    joined = candidate[keys].merge(
        requirements[keys], on=keys, how="outer", indicator=True, validate="one_to_one"
    )
    assert joined._merge.eq("both").all()
    labels = requirements.set_index(keys)
    for column in (
        "region_id",
        "geography",
        "crop_system",
        "crop_stage",
        "local_crop_year",
        "calendar_assignment_resolved",
        "source_dates",
        "source_start_inclusive",
        "source_stop_exclusive",
    ):
        current = candidate.set_index(keys)[column].sort_index()
        expected = labels[column].sort_index()
        assert ((current.isna() & expected.isna()) | current.eq(expected).fillna(False)).all()
    counts, native_checks, numerical_checks, period_pairs = Counter(), 0, 0, set()
    for sid in sorted(jobs):
        values, headers, masks, products = {}, {}, {}, {}
        for group in groups[sid]:
            if group["kind"] == "CATALOGUE_CERTIFIED_ABSENCE_ONLY":
                assert absence_sha is not None and group["dates"] == group["keep_dates"] == []
                descriptor = group["descriptor"]
                job = descriptor["job"]
                assert job["site"]["site_id"] == sid and job["bbox"] == jobs[sid]["bbox"]
                dates = job["dates"]
                assert dates and len(dates) == len(set(dates))
                assert all(absence[sid, date] == job["bbox"] for date in dates)
                expected_message = (
                    f"No data available for time period {min(dates)} to {max(dates)} for MOD09A1 "
                    f"{float(jobs[sid]['site']['latitude'])} "
                    f"{float(jobs[sid]['site']['longitude'])} combination."
                )
                for fmt in ("json", "csv"):
                    receipt = descriptor[fmt + "_receipt"]
                    assert receipt["http_status"] == 400 and not receipt["cap_reached"]
                    assert receipt["site_id"] == sid and receipt["chunk"] == job["chunk"]
                    assert receipt["format"] == fmt
                    path = Path(descriptor[fmt + "_capture"]) / receipt["file"]
                    receipt_payload_size(path, receipt)
                    raw = source_bytes(
                        path,
                        receipt["raw_response_sha256"],
                        receipt["raw_response_bytes"],
                        receipt["storage_format"],
                    )
                    assert json.loads(raw) == expected_message
                continue
            packet = json.loads(decoded(group, "json"))
            header = {
                k: packet[k] for k in ("nrows", "ncols", "xllcorner", "yllcorner", "cellsize")
            }
            mask_key = json.dumps(header, sort_keys=True)
            if mask_key not in masks:
                core, possible = map(set, scalar_support(packet, jobs[sid]["bbox"]))
                nominal = nominal_indices(header, jobs[sid]["bbox"])
                assert core <= nominal <= possible
                masks[mask_key] = nominal, core, possible
            band_rows = {(r["modis_date"], r["band"]): r for r in packet["subset"]}
            assert len(band_rows) == len(packet["subset"]) == 13 * len(group["dates"])
            seen = set()
            for raw_row in csv.reader(decoded(group, "csv").decode("utf-8").splitlines()):
                product, date, tile, version, processed, band = raw_row[0].split(".", 5)
                assert product == "MOD09A1" and version == "061"
                assert (date, band) not in seen
                seen.add((date, band))
                item = band_rows[date, band]
                assert tile == item["tile"] and processed == item["proc_date"]
                assert [int(v) for v in raw_row[5:]] == item["data"]
            assert seen == set(band_rows)
            for date in group["keep_dates"]:
                assert (sid, date) not in period_pairs
                period_pairs.add((sid, date))
                start = datetime.strptime(date, "A%Y%j").replace(tzinfo=UTC)
                stop = min(start + timedelta(days=8), datetime(start.year + 1, 1, 1, tzinfo=UTC))
                bands = {band: row["data"] for (day, band), row in band_rows.items() if day == date}
                arrays = {}
                for pixel in masks[mask_key][2]:
                    arrays[pixel] = scalar_values(
                        bands,
                        pixel,
                        start.timetuple().tm_yday,
                        (stop - timedelta(days=1)).timetuple().tm_yday,
                    )
                    native_checks += 4
                values[date], headers[date] = arrays, mask_key
                source = band_rows[date, "sur_refl_b01"]
                products[date] = ".".join(
                    ["MOD09A1", date, source["tile"], "061", source["proc_date"]]
                )
        for (_observation, source_dates), frame in candidate.loc[
            candidate.region_id.eq(sid)
        ].groupby(["observation_id", "source_dates"], sort=False):
            dates = source_dates.split(";")
            missing = sorted(set(dates) - set(values))
            certified_missing = []
            for date in dates:
                if (sid, date) in absence:
                    assert absence[sid, date] == jobs[sid]["bbox"]
                    assert date not in values
                    certified_missing.append(date)
            certified_missing.sort()
            unresolved = sorted(set(missing) - set(certified_missing))
            assert len(frame) == 4
            assert frame.unresolved_source_dates.eq(";".join(unresolved)).all()
            if absence_sha is not None:
                assert frame.certified_absent_source_dates.eq(";".join(certified_missing)).all()
                assert frame.native_absence_replay_sha256.eq(absence_sha).all()
            assert frame.available_source_products.eq(
                ";".join(products[d] for d in dates if d in products)
            ).all()
            if missing:
                resolution = "UNRESOLVED_PROCESSING" if unresolved else "SOURCE_ABSENT"
                assert frame.source_resolution.eq(resolution).all()
                assert frame.value.isna().all() and frame.quality_pass.isna().all()
                if resolution == "SOURCE_ABSENT":
                    assert frame.quality_reason.eq(
                        "FOUR_PERIOD_WINDOW_CONTAINS_CERTIFIED_PRODUCT_ABSENCE"
                    ).all()
                counts[resolution] += 4
                continue
            assert len({headers[d] for d in dates}) == 1
            nominal, core, possible = masks[headers[dates[0]]]
            for index_number, name in enumerate(("ndvi", "evi", "ndmi", "nbr2")):
                row = frame.loc[frame["index"].eq(name)].iloc[0]
                medians = {
                    p: scalar_median([values[d][p][index_number] for d in dates]) for p in possible
                }
                finite = {p for p, v in medians.items() if v is not None}
                n, lower, upper = (len(finite & mask) for mask in (nominal, core, possible))
                passed = n >= 100 and n * 2 >= len(nominal)
                assert row.finite_pixels == n and row.nominal_support_pixels == len(nominal)
                assert row.finite_pixels_lower == lower and row.finite_pixels_upper == upper
                assert bool(row.quality_pass) == passed
                assert row.source_resolution == ("MEASURED" if passed else "QA_EXCLUDED")
                assert bool(row.passes_all_coordinate_memberships) == (
                    lower >= 100 and 2 * lower >= len(possible)
                )
                assert bool(row.fails_all_coordinate_memberships) == (
                    upper < 100 or 2 * upper < len(core)
                )
                check_mean(row.value, [medians[p] for p in sorted(finite & nominal)])
                check_mean(row.core_mean_sensitivity, [medians[p] for p in sorted(finite & core)])
                check_mean(
                    row.possible_mean_sensitivity, [medians[p] for p in sorted(finite & possible)]
                )
                numerical_checks += 3
                counts[row.source_resolution] += 1
    period_ledger = pd.read_parquet(args.candidate / "resolved_native_periods.parquet")
    assert not period_ledger.duplicated(["site_id", "source_date"]).any()
    assert set(zip(period_ledger.site_id, period_ledger.source_date, strict=True)) == period_pairs
    assert len(period_pairs) == len(period_ledger) == status["observed_period_site_pairs"]
    assert dict(counts) == status["measurement_status_counts"]
    report = dict(
        status="PASS_FULL_SCALAR_NATIVE_COMPOSITE_AND_DECIMAL_MEAN_REPLAY",
        sites=162,
        observed_period_site_pairs=len(period_pairs),
        index_rows_checked=sum(counts.values()),
        native_pixel_index_checks=native_checks,
        decimal_spatial_mean_checks=numerical_checks,
        resolution_counts=dict(counts),
        unresolved_processing_never_relabelled_as_qa_or_absence=True,
        native_absence_replay_sha256=absence_sha,
        certified_native_period_absence_records=len(absence),
        source_spatial_interpretation_admitted=False,
        model_bundle_ready=False,
        forecast_results=False,
        candidate_status_sha256=sha(status_path),
        verifier_sha256=sha(Path(__file__)),
    )
    args.output.mkdir(parents=True)
    shutil.copyfile(Path(__file__), args.output / "verifier_as_run.py")
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
