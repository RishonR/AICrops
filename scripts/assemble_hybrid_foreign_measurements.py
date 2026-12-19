"""Materialize real four-period measurements, retaining every unresolved obligation.

This candidate table does not certify spatial interpretation or promote a real
canonical model bundle. Retrieval gaps remain UNRESOLVED_PROCESSING, not QA NaNs.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aicrops.hybrid_modis_measurements import (  # noqa: E402
    compose_native_four_periods,
    window_for_origin,
)
from aicrops.modis_absence_only import reconcile_absence_only_response_pair  # noqa: E402
from aicrops.modis_certified_absence import (  # noqa: E402
    NativePeriodAbsence,
    reconcile_pair_with_absence,
    resolve_four_period_sources,
)
from aicrops.modis_source_packets import reconcile_pair  # noqa: E402
from aicrops.research_design import FullCohortStudyDesign  # noqa: E402
from aicrops.source_archives import read_retained_response, unpack_response  # noqa: E402
from aicrops.source_cache import SOURCE_CACHE, resources  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def legacy_bytes(group, fmt):
    path = Path(group[f"{fmt}_path"])
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == group[f"{fmt}_sha256"]
    if group[f"{fmt}_storage_format"] == "gzip":
        raw = unpack_response(
            raw,
            raw_sha256=group[f"{fmt}_raw_response_sha256"],
            raw_bytes=group[f"{fmt}_raw_response_bytes"],
            max_raw_bytes=4 * 1024**2,
        )
    assert len(raw) == group[f"{fmt}_raw_response_bytes"] <= 4 * 1024**2
    assert hashlib.sha256(raw).hexdigest() == group[f"{fmt}_raw_response_sha256"]
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--requirements-replay", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--additional-stage-replay", type=Path, action="append", default=[])
    parser.add_argument("--absence-replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    base = args.audit_root
    manifest_path = args.requirements / "manifest.json"
    manifest, proof = load(manifest_path), load(args.requirements_replay)
    assert proof["status"] == "PASS_EXHAUSTIVE_FOREIGN_REQUIREMENTS_AND_FULL_SPAN_CALENDAR_REPLAY"
    assert proof["input_manifest_sha256"] == sha(manifest_path)
    inputs = {
        str(manifest_path): sha(manifest_path),
        str(args.requirements_replay): sha(args.requirements_replay),
    }
    absence = NativePeriodAbsence(args.absence_replay) if args.absence_replay else None
    if absence is not None:
        inputs[str(args.absence_replay)] = absence.sha256
    for name, digest in manifest["input_sha256"].items():
        assert sha(name) == digest
        inputs[name] = digest
    for name, digest in manifest["output_sha256"].items():
        assert sha(args.requirements / name) == digest
    source_plan_path = base / "modis_full_study_source_plan_v4/manifest.json"
    source_plan = load(source_plan_path)
    original_path = base / "primary_whole_cell_week_pilot_v2/plan.json"
    assert sha(original_path) == source_plan["input_sha256"][str(original_path)]
    jobs = {j["site"]["site_id"]: j for j in load(original_path)["spec"]["jobs"]}
    assert len(jobs) == 162
    legacy_path = base / "modis_complete_2017_full_roster_analysis_v1/summary.json"
    legacy_proof_path = base / "modis_complete_2017_full_roster_replay_v1.json"
    assert sha(legacy_path) == source_plan["input_sha256"][str(legacy_path)]
    legacy, legacy_proof = load(legacy_path), load(legacy_proof_path)
    assert legacy_proof["summary_sha256"] == sha(legacy_path)
    assert not legacy["unknown_source_chunks"]
    groups = defaultdict(list)
    for chunk in legacy["source_chunks"]:
        groups[chunk["site_id"]].append(
            dict(
                kind="VERIFIED_2017_SUMMARY",
                descriptor=chunk,
                dates=chunk["dates"],
                keep_dates=chunk["required_dates"],
            )
        )
    china_plan_path = base / "modis_multiyear_china_nomination_v1/plan.json"
    china_summary_path = base / "modis_multiyear_china_analysis_v2/summary.json"
    china_status_path = base / "modis_multiyear_china_capture_v1/status.json"
    china_plan, china_summary, china_status = map(
        load, (china_plan_path, china_summary_path, china_status_path)
    )
    assert sha(china_plan_path) == china_summary["plan_sha256"]
    assert sha(china_status_path) == china_summary["status_sha256"]
    omitted = defaultdict(set)
    for row in china_summary["unknown_chunks"]:
        assert row["error"] == "SOURCE_PERIOD_NOT_RETURNED"
        omitted[row["site_id"], row["chunk"]].update(row["dates"])
    china_lookup = {(r["site_id"], r["chunk"], r["format"]): r for r in china_status["receipts"]}
    for job in china_plan["jobs"]:
        sid, number = job["site"]["site_id"], job["chunk"]
        dates = [d for d in job["dates"] if d not in omitted[sid, number]]
        groups[sid].append(
            dict(
                kind="VERIFIED_CHINA_RETURNED_DATES_WITH_OMISSIONS_UNRESOLVED",
                descriptor=dict(
                    job=job,
                    json_capture=str(china_status_path.parent),
                    csv_capture=str(china_status_path.parent),
                    json_receipt=china_lookup[sid, number, "json"],
                    csv_receipt=china_lookup[sid, number, "csv"],
                ),
                dates=dates,
                keep_dates=dates,
            )
        )
    prefix_path = args.prefix / "result.json"
    prefix = load(prefix_path)
    assert prefix["status"] == "VERIFIED_APPROVED_HISTORY_PREFIX_PACKET_REPLAY_NOT_ADMISSION"
    if prefix.get("native_absence_replay_sha256") is not None:
        assert absence is not None and prefix["native_absence_replay_sha256"] == absence.sha256
    packet_path = args.prefix / "packets.json"
    assert sha(packet_path) == prefix["output_sha256"][packet_path.name]
    for packet in load(packet_path):
        sid = packet["job"]["site"]["site_id"]
        groups[sid].append(
            dict(
                kind=(
                    "CATALOGUE_CERTIFIED_ABSENCE_ONLY"
                    if packet.get("absence_only")
                    else "VERIFIED_REPAIRED_ACQUISITION_PREFIX"
                ),
                descriptor=packet,
                dates=packet.get("returned_dates", packet["job"]["dates"]),
                keep_dates=packet.get("returned_dates", packet["job"]["dates"]),
            )
        )
    extra_periods = 0
    for replay_folder in args.additional_stage_replay:
        replay_path = replay_folder / "result.json"
        replay = load(replay_path)
        assert replay["status"] == "PASS_EXHAUSTIVE_REPAIRED_STAGE_PACKET_AND_SCALAR_REPLAY"
        for name, digest in replay["input_sha256"].items():
            assert sha(name) == digest
            inputs[name] = digest
        for name, digest in replay["output_sha256"].items():
            assert sha(replay_folder / name) == digest
            inputs[str(replay_folder / name)] = digest
        packets = load(replay_folder / "packets.json")
        unresolved = load(replay_folder / "unresolved.json")
        assert len(packets) == replay["resolved_jobs"]
        assert len(unresolved) == replay["unresolved_jobs"]
        assert replay["complete_original_stage"] == (len(unresolved) == 0)
        assert sum(len(p["job"]["dates"]) for p in packets) == replay["source_period_site_pairs"]
        inputs[str(replay_path)] = sha(replay_path)
        extra_periods += replay["source_period_site_pairs"]
        for packet in packets:
            sid = packet["job"]["site"]["site_id"]
            assert sid in jobs
            groups[sid].append(
                dict(
                    kind="SCALAR_REPLAYED_COMPLETE_PAIRS_FROM_EXPLICITLY_PARTIAL_STAGE",
                    descriptor=packet,
                    dates=packet["job"]["dates"],
                    keep_dates=packet["job"]["dates"],
                )
            )
    for path in (
        source_plan_path,
        original_path,
        legacy_path,
        legacy_proof_path,
        china_plan_path,
        china_summary_path,
        china_status_path,
        prefix_path,
        packet_path,
    ):
        inputs[str(path)] = sha(path)
    labels = pd.read_parquet(args.requirements / "foreign_composite_calendar_requirements.parquet")
    routed = pd.read_parquet(args.requirements / "origin_to_composite.parquet")
    origins = pd.read_csv(base / "exact_four_lag_observation_requests/observation_requests.csv")
    routed = routed.merge(
        origins[["row_id", "satellite_lag", "forecast_origin"]],
        on=["row_id", "satellite_lag"],
        validate="one_to_one",
    )
    design = FullCohortStudyDesign(
        ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    )
    assert design.provenance() == manifest["study_design"]
    windows = {
        row.composite_key: window_for_origin(row.forecast_origin, row.satellite_lag, design=design)
        for row in routed.drop_duplicates("composite_key").itertuples()
    }
    assert resources(base) + 64 * 1024**2 < SOURCE_CACHE
    args.output.mkdir(parents=True)
    code = [
        Path(__file__),
        ROOT / "src/aicrops/hybrid_modis_measurements.py",
        ROOT / "src/aicrops/modis_source_packets.py",
        ROOT / "src/aicrops/modis_diagnostic.py",
    ]
    if absence is not None:
        code.append(ROOT / "src/aicrops/modis_certified_absence.py")
        code.append(ROOT / "src/aicrops/modis_absence_only.py")
    for path in code:
        shutil.copyfile(path, args.output / path.name)
    started = time.perf_counter()
    state = dict(
        status="RUNNING_REAL_NATIVE_MEASUREMENT_CANDIDATE_WITH_EXPLICIT_UNRESOLVED_ROWS",
        sites_completed=0,
        sites_required=162,
        observed_period_site_pairs=0,
        measurement_status_counts={},
        inputs_sha256=inputs,
        scientific_source_admitted=False,
        forecasts_or_outcomes_read=False,
        native_absence_replay_sha256=absence.sha256 if absence is not None else None,
    )

    def write():
        (args.output / "status.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )

    write()
    all_counts, provenance, period_rows, timings = Counter(), [], [], []
    writer = None
    try:
        for sid in sorted(jobs):
            site_started = time.perf_counter()
            job = jobs[sid]
            values, headers, products = {}, {}, {}
            for group in groups[sid]:
                descriptor = group["descriptor"]
                if group["kind"] == "CATALOGUE_CERTIFIED_ABSENCE_ONLY":
                    assert absence is not None and group["dates"] == group["keep_dates"] == []
                    verified = reconcile_absence_only_response_pair(
                        Path(descriptor["json_capture"]),
                        descriptor["json_receipt"],
                        descriptor["csv_receipt"],
                        descriptor["job"],
                        evidence=absence,
                    )
                    assert (
                        verified["certified_absent_periods"]
                        == descriptor["certified_absent_periods"]
                    )
                    group_id = hashlib.sha256(
                        (
                            descriptor["json_receipt"]["raw_response_sha256"]
                            + descriptor["csv_receipt"]["raw_response_sha256"]
                        ).encode()
                    ).hexdigest()
                    provenance.append(dict(site_id=sid, source_group_id=group_id, **group))
                    continue
                if group["kind"] == "VERIFIED_2017_SUMMARY":
                    raw_json, raw_csv = (
                        legacy_bytes(descriptor, "json"),
                        legacy_bytes(descriptor, "csv"),
                    )
                else:
                    raw_json = read_retained_response(
                        Path(descriptor["json_capture"]),
                        descriptor["json_receipt"],
                        max_raw_bytes=4 * 1024**2,
                    )
                    raw_csv = read_retained_response(
                        Path(descriptor["csv_capture"]),
                        descriptor["csv_receipt"],
                        max_raw_bytes=4 * 1024**2,
                    )
                if absence is not None and group["kind"] != "VERIFIED_2017_SUMMARY":
                    decoded = reconcile_pair_with_absence(
                        json.loads(raw_json),
                        raw_csv.decode("utf-8"),
                        descriptor["job"]["dates"],
                        job["site"],
                        job["bbox"],
                        evidence=absence,
                    )
                else:
                    decoded = reconcile_pair(
                        json.loads(raw_json),
                        raw_csv.decode("utf-8"),
                        group["dates"],
                        job["site"],
                        job["bbox"],
                    )
                group_id = hashlib.sha256(
                    (
                        hashlib.sha256(raw_json).hexdigest() + hashlib.sha256(raw_csv).hexdigest()
                    ).encode()
                ).hexdigest()
                provenance.append(dict(site_id=sid, source_group_id=group_id, **group))
                for date in group["keep_dates"]:
                    if date in values:
                        assert products[date] == decoded["products"][date]
                        assert headers[date] == decoded["header"]
                        assert all(
                            np.array_equal(
                                values[date][k], decoded["periods"][date][k], equal_nan=True
                            )
                            for k in values[date]
                        )
                        continue
                    values[date], headers[date] = decoded["periods"][date], decoded["header"]
                    products[date] = decoded["products"][date]
                    period_rows.append(
                        dict(
                            site_id=sid,
                            source_date=date,
                            source_group_id=group_id,
                            product_id=products[date],
                            resolution="RECONCILED_NATIVE_ARRAYS",
                        )
                    )
            loaded_at = time.perf_counter()
            records = []
            for row in labels.loc[labels.region_id.eq(sid)].to_dict("records"):
                window = windows[row["composite_key"]]
                missing = sorted(set(window.dates) - set(values))
                availability = (
                    resolve_four_period_sources(
                        window.dates, values, job["site"], job["bbox"], evidence=absence
                    )
                    if absence is not None
                    else None
                )
                certified_absent = availability["certified_absent_dates"] if availability else []
                unresolved = availability["unresolved_dates"] if availability else missing
                if missing:
                    measurements = [
                        dict(
                            index=index,
                            value=None,
                            quality_pass=None,
                            source_resolution=(
                                availability["resolution"]
                                if availability
                                else "UNRESOLVED_PROCESSING"
                            ),
                            quality_reason=(
                                "FOUR_PERIOD_WINDOW_CONTAINS_CERTIFIED_PRODUCT_ABSENCE"
                                if certified_absent and not unresolved
                                else "REQUIRED_NATIVE_SOURCE_NOT_IN_VERIFIED_PREFIX"
                            ),
                        )
                        for index in ("ndvi", "evi", "ndmi", "nbr2")
                    ]
                else:
                    _, measurements = compose_native_four_periods(
                        {d: values[d] for d in window.dates},
                        {d: headers[d] for d in window.dates},
                        job["bbox"],
                        window=window,
                    )
                for measured in measurements:
                    records.append(
                        {
                            **row,
                            **measured,
                            "unresolved_source_dates": ";".join(unresolved),
                            "available_source_products": ";".join(
                                products[d] for d in window.dates if d in products
                            ),
                        }
                    )
                    if absence is not None:
                        records[-1]["certified_absent_source_dates"] = ";".join(certified_absent)
                        records[-1]["native_absence_replay_sha256"] = absence.sha256
                    all_counts[measured["source_resolution"]] += 1
            frame = pd.DataFrame(records)
            frame["local_crop_year"] = frame.local_crop_year.astype("Int64")
            frame["quality_pass"] = frame.quality_pass.astype("boolean")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    args.output / "foreign_measurement_candidates.parquet", table.schema
                )
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)
            timings.append(
                dict(
                    site_id=sid,
                    source_packet_seconds=loaded_at - site_started,
                    composite_and_write_seconds=time.perf_counter() - loaded_at,
                    source_periods=len(values),
                    observation_index_rows=len(frame),
                )
            )
            state.update(
                sites_completed=state["sites_completed"] + 1,
                observed_period_site_pairs=len(period_rows),
                measurement_status_counts=dict(all_counts),
            )
            write()
        writer.close()
        writer = None
        assert sum(all_counts.values()) == 135432
        assert len(period_rows) == 5104 + prefix["source_period_site_pairs"] + extra_periods
        pd.DataFrame(period_rows).to_parquet(
            args.output / "resolved_native_periods.parquet", index=False
        )
        pd.DataFrame(timings).to_csv(args.output / "site_runtime.csv", index=False)
        (args.output / "source_groups.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        state.update(
            status="TERMINAL_REAL_MEASUREMENT_CANDIDATE_WITH_UNRESOLVED_SOURCE_OBLIGATIONS",
            elapsed_seconds=time.perf_counter() - started,
            study_design=design.provenance(),
            model_bundle_ready=False,
            code_sha256={str(p): sha(p) for p in code},
            output_sha256={
                p.name: sha(p) for p in args.output.iterdir() if p.name != "status.json"
            },
        )
        assert sum(p.stat().st_size for p in args.output.iterdir()) < 64 * 1024**2
        write()
    except Exception as error:
        state.update(
            status="TERMINAL_INCOMPLETE_NATIVE_MEASUREMENT_ASSEMBLY",
            error_type=type(error).__name__,
            error_message=str(error),
        )
        write()
        raise
    finally:
        if writer is not None:
            writer.close()
    print(json.dumps({k: v for k, v in state.items() if not k.endswith("sha256")}))


if __name__ == "__main__":
    main()
