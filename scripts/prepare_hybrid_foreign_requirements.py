"""Seal full-cohort foreign obligations and full-composite nominal calendars.

This is a complete requirement pack, not observations, source admission or a
feature bundle. No unavailable source is silently labelled an observed absence.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aicrops.hybrid_modis_measurements import (  # noqa: E402
    nominal_composite_calendar,
    window_for_origin,
)
from aicrops.regional_feature_provider import REQUEST_COLUMNS_V2  # noqa: E402
from aicrops.research_design import FullCohortStudyDesign  # noqa: E402
from aicrops.source_cache import SOURCE_CACHE, resources  # noqa: E402

PHYSICAL_STRATUM = "HISTORICAL_SPAM2005_MAIZE_SUPPORT_CELL"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--market-metadata", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--calendar-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    manifest_path = args.source_plan / "manifest.json"
    assert sha(manifest_path) == "9f4c8dfd99ba135315aed6b80edfa882db1bbf60cea9cd1d7f7b0a08a1fe1500"
    assert (
        sha(args.market_metadata)
        == "c687c082c2d98724e386e8581f0b5006744fdc9c383755215a222a3b2f952da7"
    )
    assert sha(args.requests) == "f0c6164249e124333b3c0a46dd7dce677304521df8d33bd197f6e9ed2022acdc"
    source_manifest = load(manifest_path)
    mapping_path = args.source_plan / "request_to_periods.csv"
    assert sha(mapping_path) == source_manifest["output_sha256"][mapping_path.name]
    calendar_path = args.calendar_audit / "site_calendar_source_audit.parquet"
    calendar_manifest_path = args.calendar_audit / "manifest.json"
    calendar_manifest = load(calendar_manifest_path)
    assert sha(calendar_path) == calendar_manifest["output_sha256"][calendar_path.name]
    spatial_path = args.calendar_audit / "independent_spatial_check_replay.json"
    spatial = load(spatial_path)
    assert spatial["status"] == "PASS_ALL_162_NATIVE_CELL_CODES"
    assert spatial["audit_sha256"] == sha(calendar_path)
    design = FullCohortStudyDesign(
        ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    )
    context = design.provenance()
    requests, metadata = pd.read_csv(args.requests), pd.read_csv(args.market_metadata)
    mapping = pd.read_csv(mapping_path)
    mapping = mapping.loc[mapping.composite_count.eq(4)]
    assert len(requests) == len(mapping) == 2356
    assert len(metadata) == metadata.row_id.nunique() == 589
    for frame in (requests, metadata, mapping):
        assert not frame.row_id.isna().any()
    assert requests.crop_year.isin(range(2017, 2025)).all()
    origins = requests.merge(
        metadata, on="row_id", suffixes=("", "_market"), validate="many_to_one"
    )
    assert origins.crop_year.eq(origins.season).all()
    assert origins.horizon_weeks.eq(origins.horizon_weeks_market).all()
    assert (
        pd.to_datetime(origins.forecast_origin, utc=True)
        .eq(pd.to_datetime(origins.feature_cutoff, utc=True))
        .all()
    )
    assert (
        pd.to_datetime(origins.target_end, utc=True)
        .eq(pd.to_datetime(origins.target_end_market, utc=True))
        .all()
    )
    routed = origins.merge(
        mapping[["row_id", "satellite_lag", "cutoff", "source_dates"]],
        on=["row_id", "satellite_lag"],
        validate="one_to_one",
    )
    assert len(routed) == 2356
    routed["composite_key"] = routed.source_dates.map(
        lambda dates: hashlib.sha256(dates.encode()).hexdigest()
    )
    spans = routed.drop_duplicates("composite_key")
    assert len(spans) == 209
    sites = pd.read_parquet(calendar_path)
    assert len(sites) == sites.site_id.nunique() == 162
    assert sites.country.nunique() == 27
    labels = []
    for span in spans.itertuples():
        window = window_for_origin(span.forecast_origin, span.satellite_lag, design=design)
        assert ";".join(window.dates) == span.source_dates
        for site in sites.itertuples():
            label = nominal_composite_calendar(
                window,
                json.loads(site.timing_windows),
                country_matches=bool(site.calendar_country_code_matches_current_scope),
            )
            nominal_system = label.pop("crop_system")
            stage = label.pop("crop_stage")
            labels.append(
                dict(
                    composite_key=span.composite_key,
                    source_dates=span.source_dates,
                    geography=site.country,
                    region_id=site.site_id,
                    crop_system=PHYSICAL_STRATUM,
                    crop_stage=f"{nominal_system}::{stage}"
                    if label["calendar_assignment_resolved"]
                    else None,
                    nominal_template_system=nominal_system,
                    within_country_weight=site.within_country_weight,
                    calendar_unit_id=site.calendar_unit_id,
                    calendar_unit_name=site.calendar_unit_name,
                    observation_id=f"MOD09A1_061_{site.site_id}_{span.composite_key}",
                    **label,
                )
            )
    labels = pd.DataFrame(labels)
    labels["local_crop_year"] = labels.local_crop_year.astype("Int64")
    assert len(labels) == 33858
    assert not labels.duplicated(["composite_key", "region_id"]).any()
    unresolved = ~labels.calendar_assignment_resolved
    assert labels.loc[unresolved, ["crop_stage", "local_crop_year"]].isna().all().all()
    assert resources(args.output.parent) + 64 * 1024**2 < SOURCE_CACHE
    args.output.mkdir(parents=True)
    shutil.copyfile(args.market_metadata, args.output / "market_origin_authority.csv")
    labels.to_parquet(args.output / "foreign_composite_calendar_requirements.parquet", index=False)
    routed[["row_id", "satellite_lag", "composite_key", "source_dates", "cutoff"]].to_parquet(
        args.output / "origin_to_composite.parquet", index=False
    )
    physical = sites[["site_id", "country", "within_country_weight"]].rename(
        columns={
            "site_id": "region_id",
            "country": "geography",
            "within_country_weight": "represented_weight",
        }
    )
    support = metadata[["row_id"]].merge(physical, how="cross")
    support["crop_system"], support["country_coverage_minimum"] = PHYSICAL_STRATUM, 0.7
    support.to_parquet(args.output / "foreign_support.parquet", index=False)
    indices = pd.DataFrame({"index": ["ndvi", "evi", "ndmi", "nbr2"]})
    observations = labels.merge(indices, how="cross")
    observations.to_parquet(args.output / "foreign_observation_requirements.parquet", index=False)
    schema = pa.schema(
        [
            pa.field(
                c,
                pa.int64()
                if c == "local_crop_year"
                else pa.bool_()
                if c == "calendar_assignment_resolved"
                else pa.string(),
            )
            for c in REQUEST_COLUMNS_V2
        ]
    )
    count = 0
    with pq.ParquetWriter(args.output / "foreign_requests.parquet", schema) as writer:
        for begin in range(0, len(routed), 50):
            current = routed.iloc[begin : begin + 50][["row_id", "satellite_lag", "composite_key"]]
            current = current.merge(labels, on="composite_key", validate="many_to_many")
            current = current.merge(indices, how="cross").rename(
                columns={"observation_id": "expected_observation_id"}
            )
            table = pa.Table.from_pandas(
                current[REQUEST_COLUMNS_V2], schema=schema, preserve_index=False
            )
            writer.write_table(table)
            count += len(current)
    assert count == 1526688
    code = [
        Path(__file__),
        ROOT / "src/aicrops/hybrid_modis_measurements.py",
        ROOT / "src/aicrops/nominal_calendars.py",
    ]
    for path in code:
        shutil.copyfile(path, args.output / path.name)
    record = dict(
        status="COMPLETE_FOREIGN_REQUIREMENT_PACK_NOT_OBSERVATIONS_OR_SOURCE_ADMISSION",
        study_design=context,
        original_market_origins=589,
        original_foreign_sites=162,
        distinct_four_period_spans=209,
        site_span_calendar_rows=len(labels),
        calendar_resolved_site_spans=int(labels.calendar_assignment_resolved.sum()),
        calendar_unresolved_site_spans=int(unresolved.sum()),
        foreign_support_rows=len(support),
        foreign_observation_requirements=len(observations),
        foreign_request_rows=count,
        raw_measurements_or_outcomes_read=False,
        unresolved_calendar_drops_raw_support=False,
        physical_source_processing_complete=False,
        scientific_source_or_calendar_admission=False,
        input_sha256={
            str(p): sha(p)
            for p in (
                manifest_path,
                mapping_path,
                args.market_metadata,
                args.requests,
                calendar_path,
                calendar_manifest_path,
                spatial_path,
            )
        },
        code_sha256={str(p): sha(p) for p in code},
        output_sha256={p.name: sha(p) for p in args.output.iterdir()},
    )
    record["retained_output_bytes"] = sum(p.stat().st_size for p in args.output.iterdir())
    assert record["retained_output_bytes"] < 64 * 1024**2
    (args.output / "manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in record.items() if not k.endswith("sha256")}))


if __name__ == "__main__":
    main()
