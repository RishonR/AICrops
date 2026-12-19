"""Independent scalar calendar and exhaustive foreign-obligation replay.

Only requirements and source-template metadata are read. This does not admit
imagery, infer crop physiology, or mark any retrieval obligation resolved.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def instant(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)


def calendar_oracle(days, midpoint, source):
    templates = {tuple(w) for w in json.loads(source.timing_windows)}
    active = [
        {
            w
            for w in templates
            if (w[0] <= d.month <= w[1] if w[0] <= w[1] else d.month >= w[0] or d.month <= w[1])
        }
        for d in days
    ]
    union = set().union(*active)
    selected, crop_year = None, None
    if not source.calendar_country_code_matches_current_scope:
        status = "COUNTRY_UNIT_MISMATCH"
    elif not templates:
        status = "NO_POSITIVE_NOMINAL_TEMPLATE"
    elif any(len(groups) > 1 for groups in active):
        status = "OVERLAPPING_NOMINAL_TEMPLATES"
    elif len(union) > 1:
        status = "MULTI_TEMPLATE_TRANSITION_COMPOSITE_SPAN"
    elif not union and len(templates) > 1:
        status = "MULTI_TEMPLATE_OFFSEASON_UNRESOLVED"
    else:
        selected = next(iter(union or templates))
        plantings = {
            max(
                event
                for event in (date(d.year - 1, selected[0], 1), date(d.year, selected[0], 1))
                if event <= d
            )
            for d in days
        }
        if len(plantings) != 1:
            status = "NOMINAL_PLANTING_YEAR_BOUNDARY_COMPOSITE_SPAN"
        else:
            status, crop_year = "UNIQUE_NOMINAL_TEMPLATE", next(iter(plantings)).year
    if status != "UNIQUE_NOMINAL_TEMPLATE":
        return status, None, None
    planting, harvest = selected
    growing = (
        planting <= midpoint.month <= harvest
        if planting <= harvest
        else (midpoint.month >= planting or midpoint.month <= harvest)
    )
    stage = "GROWING" if growing else "OFFSEASON"
    label = f"MIRCA_WINDOW_{planting:02d}_{harvest:02d}::NOMINAL_{stage}_MONTH_OFFSET_"
    label += f"{(midpoint.month - planting) % 12:02d}"
    return status, crop_year, label


def same_nullable(left, right):
    return (left.isna() & right.isna()) | left.eq(right).fillna(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    manifest_path = args.pack / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert (
        manifest["status"]
        == "COMPLETE_FOREIGN_REQUIREMENT_PACK_NOT_OBSERVATIONS_OR_SOURCE_ADMISSION"
    )
    for name, expected in manifest["input_sha256"].items():
        assert sha(name) == expected
    for name, expected in manifest["output_sha256"].items():
        assert sha(args.pack / name) == expected
    source_path = next(
        Path(n)
        for n in manifest["input_sha256"]
        if n.endswith("site_calendar_source_audit.parquet")
    )
    request_path = next(
        Path(n) for n in manifest["input_sha256"] if n.endswith("observation_requests.csv")
    )
    sites = pd.read_parquet(source_path).set_index("site_id")
    original = pd.read_csv(request_path)
    routed = pd.read_parquet(args.pack / "origin_to_composite.parquet")
    assert len(routed) == 2356 and not routed.duplicated(["row_id", "satellite_lag"]).any()
    original = original.set_index(["row_id", "satellite_lag"])
    assert set(original.index) == set(zip(routed.row_id, routed.satellite_lag, strict=True))
    periods, envelopes = {}, {}
    chicago = ZoneInfo("America/Chicago")
    for row in routed.itertuples():
        source = original.loc[row.row_id, row.satellite_lag]
        origin = instant(source.forecast_origin)
        if row.satellite_lag == "1d":
            cutoff = origin - timedelta(hours=24)
        else:
            cutoff = (
                origin.astimezone(chicago)
                - timedelta(days={"1w": 7, "2w": 14, "4w": 28}[row.satellite_lag])
            ).astimezone(UTC)
        assert cutoff == instant(row.cutoff)
        provider = []
        for year in (cutoff.year - 1, cutoff.year):
            cursor, stop_year = (
                datetime(year, 1, 1, tzinfo=UTC),
                datetime(year + 1, 1, 1, tzinfo=UTC),
            )
            while cursor < stop_year:
                stop = min(cursor + timedelta(days=8), stop_year)
                if stop < cutoff:
                    provider.append((cursor, stop))
                cursor = stop
        expected = provider[-4:]
        dates = ";".join(start.strftime("A%Y%j") for start, _ in expected)
        assert row.source_dates == dates
        assert hashlib.sha256(dates.encode()).hexdigest() == row.composite_key
        assert row.composite_key not in periods or periods[row.composite_key] == expected
        periods[row.composite_key] = expected
    assert len(periods) == 209
    for key, interval in periods.items():
        begin, end = interval[0][0], interval[-1][1]
        hours = [
            begin + timedelta(hours=h) for h in range(int((end - begin).total_seconds() / 3600))
        ]
        hours.append(end - timedelta(microseconds=1))
        civil_dates = {
            (moment + timedelta(hours=offset)).date()
            for moment in hours
            for offset in range(-12, 15)
        }
        envelopes[key] = (civil_dates, (begin + (end - begin) / 2).date())
    labels = pd.read_parquet(args.pack / "foreign_composite_calendar_requirements.parquet")
    assert len(labels) == 33858 and not labels.duplicated(["composite_key", "region_id"]).any()
    assert set(labels.composite_key) == set(periods)
    assert labels.groupby("composite_key").region_id.nunique().eq(162).all()
    status_counts = Counter()
    for row in labels.itertuples():
        source = sites.loc[row.region_id]
        assert row.geography == source.country
        assert Decimal(str(row.within_country_weight)) == Decimal(str(source.within_country_weight))
        assert row.crop_system == "HISTORICAL_SPAM2005_MAIZE_SUPPORT_CELL"
        assert row.source_dates == ";".join(
            p[0].strftime("A%Y%j") for p in periods[row.composite_key]
        )
        assert row.observation_id == f"MOD09A1_061_{row.region_id}_{row.composite_key}"
        status, crop_year, stage = calendar_oracle(*envelopes[row.composite_key], source)
        assert row.calendar_status == status
        assert row.calendar_assignment_resolved == (status == "UNIQUE_NOMINAL_TEMPLATE")
        if crop_year is None:
            assert pd.isna(row.local_crop_year) and pd.isna(row.crop_stage)
        else:
            assert row.local_crop_year == crop_year and row.crop_stage == stage
        status_counts[status] += 1
    market = pd.read_csv(args.pack / "market_origin_authority.csv")
    assert len(market) == 589 and market.row_id.nunique() == 589
    support = pd.read_parquet(args.pack / "foreign_support.parquet")
    assert len(support) == 95418 and not support.duplicated(["row_id", "region_id"]).any()
    assert set(support.row_id) == set(market.row_id)
    assert support.groupby("row_id").region_id.nunique().eq(162).all()
    for row in (
        support[["geography", "region_id", "represented_weight", "country_coverage_minimum"]]
        .drop_duplicates()
        .itertuples()
    ):
        source = sites.loc[row.region_id]
        assert row.geography == source.country and row.country_coverage_minimum == 0.7
        assert Decimal(str(row.represented_weight)) == Decimal(str(source.within_country_weight))
    observations = pd.read_parquet(args.pack / "foreign_observation_requirements.parquet")
    assert len(observations) == 135432
    assert not observations.duplicated(["observation_id", "index"]).any()
    assert observations.groupby("observation_id")["index"].nunique().eq(4).all()
    assert set(observations.observation_id) == set(labels.observation_id)
    assert "value" not in observations and "quality_pass" not in observations
    label_by_id = labels.set_index("observation_id")
    expected_cases = routed.set_index(["row_id", "satellite_lag"])
    seen_cases, requests_checked = set(), 0
    request_file = pq.ParquetFile(args.pack / "foreign_requests.parquet")
    for number in range(request_file.num_row_groups):
        frame = request_file.read_row_group(number).to_pandas()
        assert not frame.duplicated(["row_id", "satellite_lag", "region_id", "index"]).any()
        assert set(frame["index"]) == {"ndvi", "evi", "ndmi", "nbr2"}
        for case, group in frame.groupby(["row_id", "satellite_lag"]):
            # This pack's streaming format retains complete cases per row group.
            assert case not in seen_cases and case in expected_cases.index
            assert len(group) == 648 and group.region_id.nunique() == 162
            assert group.region_id.map(sites.country).eq(group.geography).all()
            assert (
                group.expected_observation_id.map(label_by_id.composite_key)
                .eq(expected_cases.loc[case, "composite_key"])
                .all()
            )
            seen_cases.add(case)
        matched = label_by_id.loc[frame.expected_observation_id].reset_index(drop=True)
        for column in (
            "geography",
            "region_id",
            "crop_system",
            "crop_stage",
            "local_crop_year",
            "calendar_assignment_resolved",
        ):
            assert same_nullable(frame[column].reset_index(drop=True), matched[column]).all()
        requests_checked += len(frame)
    assert seen_cases == set(expected_cases.index) and requests_checked == 1526688
    report = dict(
        status="PASS_EXHAUSTIVE_FOREIGN_REQUIREMENTS_AND_FULL_SPAN_CALENDAR_REPLAY",
        foreign_request_rows=requests_checked,
        calendar_site_spans=len(labels),
        calendar_status_counts=dict(status_counts),
        foreign_support_rows=len(support),
        foreign_observation_requirements=len(observations),
        no_unresolved_calendar_support_removed=True,
        raw_measurements_or_forecast_outcomes_read=False,
        physical_source_admitted=False,
        calendar_agronomic_accuracy_established=False,
        input_manifest_sha256=sha(manifest_path),
        verifier_sha256=sha(Path(__file__)),
    )
    args.output.mkdir(parents=True)
    shutil.copyfile(Path(__file__), args.output / "verifier_as_run.py")
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
