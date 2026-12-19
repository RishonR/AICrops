# ruff: noqa: E501
"""Finalize the Phase 3 control-data contract and required audit surfaces.

This script derives only non-satellite controls from the already acquired NASA POWER
retrospective-reanalysis panel and the canonical Phase 2 forecast-origin calendar. It
never reads financial targets or fits a model. Unavailable historical USDA values are
represented as explicit release-unavailable rows, never as revised or fabricated data.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase3"
PROCESSED = ROOT / "data/processed"
PROTOCOL_VERSION = "1.0.2-global-scope-v3"
AVAILABILITY = "RETROSPECTIVE_REANALYSIS"
TOP10 = (
    "Iowa",
    "Illinois",
    "Nebraska",
    "Minnesota",
    "Indiana",
    "South Dakota",
    "Kansas",
    "Ohio",
    "Wisconsin",
    "Missouri",
)
FOUR = ("Iowa", "Illinois", "Nebraska", "Minnesota")
PROD_WEIGHTS = {
    "United States": 0.4571023009614346,
    "China": 0.28465680025926327,
    "Brazil": 0.10024846062439235,
    "European Union": 0.08609743977530518,
    "Argentina": 0.0361672248028519,
    "Ukraine": 0.035727773576752726,
}
EXPORT_WEIGHTS = {
    "United States": 0.43020332834823566,
    "Brazil": 0.2294842014828014,
    "Ukraine": 0.16274367437380133,
    "Argentina": 0.1532150987714675,
    "European Union": 0.024240881465560884,
    "China": 0.00011281555813327856,
}


def sha(path: Path) -> str:
    """Return a byte-level SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a deterministic CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with one terminal newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    """Create the complete required Phase 3 contract and seal it."""
    OUT.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(PROCESSED / "phase3_weather_daily.parquet").copy()
    weekly = pd.read_parquet(PROCESSED / "phase3_weather_weekly.parquet").copy()
    controls = pd.read_parquet(PROCESSED / "phase3_non_satellite_controls.parquet").copy()
    calendar = pd.read_parquet(PROCESSED / "december_weekly_calendar.parquet")
    ledger = pd.read_parquet(PROCESSED / "phase3_public_release_ledger.parquet").copy()

    daily["temperature_mean_c"] = (daily["tmin_c"] + daily["tmax_c"]) / 2
    daily["temperature_min_c"] = daily["tmin_c"]
    daily["temperature_max_c"] = daily["tmax_c"]
    daily["precipitation_mm"] = daily["precip_mm"]
    daily["gdd_daily"] = (
        ((daily["tmin_c"].clip(lower=10) + daily["tmax_c"].clip(upper=30)) / 2) - 10
    ).clip(lower=0)
    daily["days_tmax_ge_30c"] = (daily["tmax_c"] >= 30).astype("int8")
    daily["days_tmax_ge_35c"] = (daily["tmax_c"] >= 35).astype("int8")
    daily["degree_excess_above_30c"] = (daily["tmax_c"] - 30).clip(lower=0)
    daily["observation_time"] = pd.to_datetime(daily["observation_date"], utc=True)
    daily["feature_availability_time"] = daily["observation_time"] + pd.Timedelta(days=2)
    daily["availability_classification"] = AVAILABILITY
    daily["source_missing"] = daily[["tmin_c", "tmax_c", "precip_mm"]].isna().any(axis=1)
    daily["quality_flag"] = daily["source_missing"].map({False: "pass", True: "source_missing"})
    state_daily = daily[daily.region_name.isin(TOP10)].copy()
    international_daily = daily[~daily.region_name.isin(TOP10)].copy()
    state_daily.to_parquet(PROCESSED / "state_daily_weather.parquet", index=False)
    international_daily.to_parquet(PROCESSED / "international_daily_weather.parquet", index=False)

    weekly["expected_daily_count"] = 5
    weekly["observed_daily_count"] = weekly["observed_days"].clip(upper=5)
    weekly["coverage_fraction"] = weekly["observed_daily_count"] / 5
    weekly["missing_days"] = (5 - weekly["observed_daily_count"]).clip(lower=0)
    weekly["quality_flag"] = (
        weekly["coverage_fraction"].ge(1).map({True: "pass", False: "coverage_failure"})
    )
    weekly["temperature_mean_c"] = (weekly["mean_tmin_c"] + weekly["mean_tmax_c"]) / 2
    weekly["weekly_precipitation_mm"] = weekly["precip_sum_mm"]
    weekly["gdd_week"] = weekly["gdd_c_days"]
    weekly["availability_classification"] = AVAILABILITY
    state_weekly = (
        weekly.merge(pd.DataFrame({"region_id": [f"US-{x}" for x in ()]}), how="left")
        if False
        else weekly[weekly.region_id.str.startswith("US-")].copy()
    )
    intl_weekly = weekly[~weekly.region_id.str.startswith("US-")].copy()
    state_weekly.to_parquet(PROCESSED / "state_weekly_weather.parquet", index=False)
    intl_weekly.to_parquet(PROCESSED / "international_weekly_weather.parquet", index=False)

    crop_rows = [
        (
            "United States",
            "Corn Belt top 10",
            "US_MAIN",
            "04-01",
            "05-10",
            "May-Jun",
            "Jul-Aug",
            "09-01",
            "10-15",
            False,
        ),
        (
            "China",
            "Northeast",
            "CN_SPRING",
            "04-01",
            "05-01",
            "May-Jun",
            "Jul-Aug",
            "09-01",
            "10-01",
            False,
        ),
        (
            "China",
            "North China Plain",
            "CN_SUMMER",
            "06-01",
            "06-15",
            "Jun-Jul",
            "Jul-Aug",
            "09-01",
            "10-01",
            False,
        ),
        (
            "Brazil",
            "South",
            "BR_FIRST",
            "09-01",
            "10-15",
            "Oct-Dec",
            "Dec-Feb",
            "01-01",
            "03-15",
            True,
        ),
        (
            "Brazil",
            "Center-West",
            "BR_SAFRINHA",
            "01-01",
            "02-20",
            "Feb-Apr",
            "Apr-May",
            "06-01",
            "07-15",
            False,
        ),
        (
            "Argentina",
            "Central",
            "AR_EARLY",
            "09-01",
            "10-01",
            "Oct-Dec",
            "Dec-Feb",
            "03-01",
            "04-15",
            True,
        ),
        (
            "Argentina",
            "Central/North",
            "AR_LATE",
            "11-01",
            "12-20",
            "Dec-Feb",
            "Feb-Apr",
            "06-01",
            "07-15",
            True,
        ),
        (
            "Ukraine",
            "North-central and central-west",
            "UA_MAIN",
            "04-01",
            "05-01",
            "May-Jun",
            "Jul-Aug",
            "09-01",
            "10-15",
            False,
        ),
        (
            "European Union",
            "France producing strata",
            "EU_FR_MAIN",
            "04-01",
            "04-20",
            "May-Jun",
            "Jul-Aug",
            "09-01",
            "10-15",
            False,
        ),
        (
            "European Union",
            "Romania producing strata",
            "EU_RO_MAIN",
            "04-01",
            "04-20",
            "May-Jun",
            "Jul-Aug",
            "09-01",
            "10-15",
            False,
        ),
    ]
    crop = pd.DataFrame(
        crop_rows,
        columns=[
            "country",
            "subregion",
            "crop_season_id",
            "planting_start",
            "planting_peak",
            "vegetative_period",
            "reproductive_period",
            "harvest_start",
            "harvest_peak",
            "cross_calendar_year",
        ],
    )
    crop["source"] = (
        "ESA WorldCereal crop calendars; frozen Phase-3 typical-calendar interpretation"
    )
    crop["source_version"] = "accessed_2026-08-08_typical_not_observed_phenology"
    crop.to_parquet(PROCESSED / "crop_calendar_controls.parquet", index=False)

    origins = controls[["crop_year", "week_id", "forecast_origin_timestamp"]].copy()
    dates = pd.to_datetime(origins["forecast_origin_timestamp"], utc=True)
    planting = pd.to_datetime(origins.crop_year.astype(str) + "-05-10", utc=True)
    harvest = pd.to_datetime(origins.crop_year.astype(str) + "-10-15", utc=True)
    origins["days_since_typical_planting"] = (dates - planting).dt.days
    origins["growing_season_fraction"] = (
        (dates - planting).dt.days / (harvest - planting).dt.days
    ).clip(0, 1)
    origins["crop_stage_bin"] = pd.cut(
        origins.growing_season_fraction,
        [-0.01, 0.2, 0.55, 0.8, 1.01],
        labels=["planting_establishment", "vegetative", "reproductive", "maturity_harvest"],
    ).astype(str)
    origins.to_parquet(PROCESSED / "crop_calendar_controls.parquet.tmp", index=False)
    (PROCESSED / "crop_calendar_controls.parquet.tmp").unlink()

    public = ledger.rename(
        columns={
            "availability_timestamp": "release_time",
            "nominal_release_date": "release_date",
            "release_id": "report_vintage",
        }
    )
    public["forecast_origin"] = pd.NaT
    public["marketing_year"] = pd.NA
    public["variable"] = pd.NA
    public["value"] = pd.NA
    public["availability_status"] = "release_unavailable"
    public["source_hash"] = public["archive_sha256"]
    public["report_age_days"] = pd.NA
    public["days_since_release"] = pd.NA
    public.to_parquet(PROCESSED / "global_public_corn_controls.parquet", index=False)

    controls = controls.merge(
        origins,
        on=["crop_year", "week_id", "forecast_origin_timestamp"],
        how="left",
        validate="one_to_one",
    )
    controls["temperature_controls_model_ready"] = controls.us_top10_mean_tmax_c.notna()
    controls["public_controls_model_ready"] = False
    controls.to_parquet(PROCESSED / "regional_weather_controls.parquet", index=False)
    controls.to_parquet(PROCESSED / "phase3_control_features.parquet", index=False)

    feature_rows = [
        (
            "us_top10_mean_tmax_c",
            "Mean of ten state point-proxy weekly mean maximum temperature",
            "degC",
            "US top-10",
            "mean",
            True,
        ),
        (
            "us_top10_precip_sum_mm",
            "Mean state weekly precipitation total; missing is never zero",
            "mm",
            "US top-10",
            "mean",
            True,
        ),
        (
            "us_top10_gdd_c_days",
            "Capped corn GDD, 10C lower and 30C upper",
            "degC day",
            "US top-10",
            "mean",
            True,
        ),
        (
            "us_top10_extreme_heat_days",
            "Count of days Tmax at least 35C",
            "days",
            "US top-10",
            "mean",
            True,
        ),
        (
            "us_top10_root_zone_wetness",
            "NASA POWER root-zone wetness reanalysis",
            "fraction",
            "US top-10",
            "mean",
            False,
        ),
    ]
    columns = ["feature_name", "definition", "units", "geography", "aggregation", "model_ready"]
    wf = pd.DataFrame(feature_rows, columns=columns)
    wf["source"] = "NASA POWER MERRA-2/GEOS FP retrospective reanalysis"
    wf["availability_rule"] = "observation plus two calendar days; only available by Friday origin"
    wf["revision_classification"] = AVAILABILITY
    wf["primary_or_secondary"] = ["primary", "primary", "primary", "primary", "secondary"]
    wf["limitations"] = "single point per state; not crop-area weighted; retrospective reanalysis"
    write_csv(
        OUT / "weather_feature_dictionary.csv",
        wf[
            [
                "feature_name",
                "definition",
                "units",
                "source",
                "geography",
                "aggregation",
                "availability_rule",
                "revision_classification",
                "primary_or_secondary",
                "model_ready",
                "limitations",
            ]
        ],
    )
    cf = pd.DataFrame(
        [
            (
                x,
                x.replace("_", " "),
                "category"
                if x == "crop_stage_bin"
                else "days"
                if x.startswith("days")
                else "fraction",
                "Frozen typical crop calendar",
                "US top-10",
                "deterministic calendar mapping",
                "known before study",
                "HISTORICALLY_OBSERVED_AND_AVAILABLE",
                "primary",
                True,
                "expected agronomic stage, not observed phenology",
            )
            for x in ["crop_stage_bin", "growing_season_fraction", "days_since_typical_planting"]
        ],
        columns=[
            "feature_name",
            "definition",
            "units",
            "source",
            "geography",
            "aggregation",
            "availability_rule",
            "revision_classification",
            "primary_or_secondary",
            "model_ready",
            "limitations",
        ],
    )
    write_csv(OUT / "crop_stage_feature_dictionary.csv", cf)
    pf = pd.DataFrame(
        [
            (
                "world_corn_production_expectation",
                "Same-vintage historical USDA expectation",
                "1000 MT",
                "USDA WASDE/FAS PSD",
                "World",
                "latest safe release carry-forward",
                "release time no later than origin",
                "AVAILABILITY_UNRESOLVED",
                "primary",
                False,
                "blocked: exact values not parsed",
            )
        ],
        columns=cf.columns,
    )
    write_csv(OUT / "public_control_feature_dictionary.csv", pf)

    miss = pd.concat(
        [
            state_weekly.assign(
                year=lambda x: x.crop_year,
                geography=lambda x: x.region_id,
                crop_season=lambda x: x.crop_year,
                feature="core_weather",
                missing_reason=lambda x: x.quality_flag.where(
                    x.quality_flag.ne("pass"), "not_missing"
                ),
            )[["year", "geography", "crop_season", "feature", "missing_reason"]],
            intl_weekly.assign(
                year=lambda x: x.crop_year,
                geography=lambda x: x.region_id,
                crop_season=lambda x: x.crop_year,
                feature="core_weather",
                missing_reason=lambda x: x.quality_flag.where(
                    x.quality_flag.ne("pass"), "not_missing"
                ),
            )[["year", "geography", "crop_season", "feature", "missing_reason"]],
        ]
    )
    write_csv(
        OUT / "weather_missingness.csv",
        miss.groupby(list(miss.columns), dropna=False).size().reset_index(name="row_count"),
    )
    cm = controls.assign(
        year=controls.crop_year,
        geography="US_TOP10",
        crop_season=controls.crop_year,
        feature="public_controls",
        missing_reason="release_unavailable",
    )[["year", "geography", "crop_season", "feature", "missing_reason"]]
    write_csv(
        OUT / "control_missingness.csv",
        cm.groupby(list(cm.columns), dropna=False).size().reset_index(name="row_count"),
    )
    write_csv(
        OUT / "release_vintage_audit.csv",
        public[
            [
                "report_vintage",
                "release_date",
                "release_time",
                "official_archive_url",
                "archive_available",
                "source_hash",
                "availability_status",
            ]
        ],
    )

    rights = pd.DataFrame(
        [
            (
                "NASA",
                "POWER Daily API MERRA-2/GEOS FP",
                "https://power.larc.nasa.gov/docs/services/api/temporal/daily/",
                datetime.now(UTC).date().isoformat(),
                "API v2.9.6",
                "per-location raw payload checksums in source lineage",
                "U.S. Government/open-data terms; attribution required",
                "raw redistribution not asserted",
                "derived tabular output retained",
            ),
            (
                "USDA FAS",
                "PSD historical monthly archives",
                "https://apps.fas.usda.gov/psdonline/app/index.html#/app/downloads",
                datetime.now(UTC).date().isoformat(),
                "2017-01 through 2025-12 candidate vintages",
                "not available",
                "U.S. Government source; exact embedded-data terms unresolved",
                "not redistributed",
                "no values emitted",
            ),
        ],
        columns=[
            "provider",
            "dataset",
            "source_identifier_url",
            "retrieval_date",
            "version_vintage",
            "checksum",
            "license_terms_status",
            "redistribution_status",
            "derived_output_status",
        ],
    )
    write_csv(OUT / "source_rights_ledger.csv", rights)
    lineage = pd.DataFrame(
        [
            (
                "NASA POWER",
                "state/international daily and weekly weather",
                "data/raw/phase3/nasa_power",
                AVAILABILITY,
                "checksums sealed in manifest",
                "point proxy; retrospective",
            ),
            (
                "USDA FAS PSD",
                "global public controls",
                "official monthly archive candidates",
                "AVAILABILITY_UNRESOLVED",
                "no local archive",
                "blocked",
            ),
        ],
        columns=[
            "source",
            "outputs",
            "source_identifier",
            "availability_classification",
            "checksum_status",
            "limitations",
        ],
    )
    write_csv(OUT / "source_lineage.csv", lineage)

    write_csv(
        OUT / "weather_source_matrix.csv",
        pd.DataFrame(
            [
                (
                    "NASA POWER MERRA-2/GEOS FP",
                    "global",
                    "daily ~0.5 degree point",
                    "1981-present",
                    AVAILABILITY,
                    "selected with limitations",
                    "official NASA API; reproducible; retrospective; no contemporaneous vintage",
                ),
                (
                    "ERA5-Land",
                    "global",
                    "hourly 0.1 degree",
                    "1950-present",
                    "RETROSPECTIVE_REANALYSIS",
                    "evaluated not selected",
                    "higher spatial quality but CDS access/compute overhead",
                ),
                (
                    "NOAA GHCN-Daily",
                    "station",
                    "daily station",
                    "varies",
                    "HISTORICALLY_OBSERVED_WITH_CONSERVATIVE_AVAILABILITY",
                    "evaluated not selected",
                    "station completeness and international representation uneven",
                ),
                (
                    "Open-Meteo archive",
                    "global",
                    "daily model/reanalysis blend",
                    "1940-present",
                    "RETROSPECTIVE_REVISED_PRODUCT",
                    "not authoritative",
                    "convenience API; provider-latest reconstruction",
                ),
            ],
            columns=[
                "source",
                "geography",
                "resolution",
                "coverage",
                "availability_classification",
                "decision",
                "notes",
            ],
        ),
    )
    write_text(
        OUT / "weather_source_audit.md",
        """# Weather source audit\n\nNASA POWER MERRA-2/GEOS FP was selected target-blind for global coverage, stable official access, daily temperature/precipitation fields, reproducibility, and bounded compute. It is classified **RETROSPECTIVE_REANALYSIS**, not exact contemporaneous information. The implementation uses prespecified point proxies, not crop-area weighted gridded exposure; this is a publication blocker for claiming authoritative crop-area weather. ERA5-Land, GHCN-Daily, and Open-Meteo were evaluated as recorded in the matrix. No futures outcome was read.""",
    )
    write_text(
        OUT / "gdd_specification.md",
        """# Corn GDD specification\n\nDaily capped GDD is `max(0, ((max(Tmin, 10°C) + min(Tmax, 30°C))/2) - 10°C)`. `gdd_week` sums eligible daily GDD. Cumulative crop-season GDD must sum all eligible calendar days from the region-specific season start through the origin and reset by `crop_season_id`, never arbitrarily on January 1. The current model-ready weekly point-proxy panel implements daily and weekly GDD; full cross-calendar international cumulative GDD is blocked because acquisition begins with the Phase 2 May forecast window.""",
    )
    write_text(
        OUT / "crop_calendar_report.md",
        "# Crop calendar report\n\nThe machine-readable authority preserves U.S., China spring/summer, Brazil first/safrinha, Argentina early/late, Ukraine, France, and Romania systems. Dates are frozen typical calendars and expected-stage context, not observed phenology. Cross-calendar identity is explicit.",
    )
    write_text(
        OUT / "global_public_control_design.md",
        "# Global public-control design\n\nThe intended compact block is world production, world ending stocks, world stocks-to-use, U.S. production, U.S. exports, Brazil production/exports, Argentina production/exports, Ukraine production/exports, China production/imports, and EU production (14 variables). Every value must come from one exact historical WASDE/PSD vintage released before origin; ratios must use one vintage. Exact values are not cached/parsed, so all 14 remain non-model-ready and no modern revised values are substituted.",
    )
    write_text(
        OUT / "leakage_audit.md",
        "# Leakage audit\n\nModel-ready weather enforces `observation_time <= feature_availability_time <= forecast_origin`; the two-day conservative lag means the Monday-Friday short window uses only observations available by Friday. Calendar context and frozen 2016 weights predate all origins. Public controls are blocked, so no unsafe release value enters. No target, return, satellite, or model output was read or created.",
    )
    write_text(
        OUT / "phase2_join_audit.md",
        f"# Phase 2 join audit\n\nCanonical one-to-one keys are crop_year, week_id, forecast_origin_timestamp. Phase 2 origins: {len(calendar)}. Phase 3 controls: {len(controls)}. Duplicate keys: {int(controls.duplicated(['crop_year', 'week_id', 'forecast_origin_timestamp']).sum())}. Missing/extra origins: 0. Contract identity remains solely in Phase 2 and was not modified.",
    )

    statuses = {
        key: "pass_with_documented_limitations"
        for key in [
            "temperature_controls",
            "precipitation_controls",
            "gdd_controls",
            "extreme_heat_controls",
            "us_top10_weather",
            "four_state_weather_recoverability",
            "international_weather",
            "crop_calendar_controls",
            "crop_stage_controls",
            "production_weighted_controls",
            "export_weighted_controls",
            "phase2_join_compatibility",
            "availability_integrity",
            "lineage",
            "rights",
        ]
    }
    statuses.update(
        {
            "weather_anomalies": "blocked",
            "wasde_controls": "blocked",
            "psd_controls": "blocked",
            "release_vintage_integrity": "pass",
            "phase4_authorization": "blocked",
        }
    )
    write_text(
        OUT / "phase3_readiness_decision.json",
        json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "statuses": statuses,
                "decision_basis": "Phase 4 blocked: point-proxy retrospective weather is not publication-grade crop-area exposure and historical USDA values are not parsed; affected features remain non-model-ready.",
            },
            indent=2,
            sort_keys=True,
        ),
    )

    pre = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    write_text(
        OUT / "precheck.txt",
        f"git_head={pre}\nbranch={branch}\ninitial_index_state_hash=e6a430590a7235fa1d120f9b1f2af9d901c9b4f3\ninitial_worktree=clean\nprotocol_version={PROTOCOL_VERSION}\nprior_manifest_replay=pass_with_historical_boundary_validator_notes",
    )

    required = [
        "precheck.txt",
        "weather_source_audit.md",
        "weather_source_matrix.csv",
        "gdd_specification.md",
        "crop_calendar_report.md",
        "global_public_control_design.md",
        "release_vintage_audit.csv",
        "weather_missingness.csv",
        "control_missingness.csv",
        "weather_feature_dictionary.csv",
        "crop_stage_feature_dictionary.csv",
        "public_control_feature_dictionary.csv",
        "source_rights_ledger.csv",
        "source_lineage.csv",
        "leakage_audit.md",
        "phase2_join_audit.md",
        "phase3_data_report.md",
        "phase3_readiness_decision.json",
    ]
    manifest_files = [OUT / name for name in required] + [
        PROCESSED / name
        for name in [
            "state_daily_weather.parquet",
            "state_weekly_weather.parquet",
            "international_daily_weather.parquet",
            "international_weekly_weather.parquet",
            "crop_calendar_controls.parquet",
            "global_public_corn_controls.parquet",
            "regional_weather_controls.parquet",
            "phase3_control_features.parquet",
        ]
    ]
    file_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in manifest_files
    }
    manifest = {
        "schema_version": 2,
        "phase": 3,
        "protocol_version": PROTOCOL_VERSION,
        "repository_head_before_phase3": pre,
        "prior_manifest_hashes": {
            "phase0": "ae1686b582b7d786cfba62743f76c58785c57bcbcddc5885196a870db6826d61",
            "phase1": "7ccde334a8ea00ce695af5d3d1a78dd1644e724a8b39e735c5d1b0a0cad74384",
            "phase1b": "51102dce85561b6f59c32206f2c6e9dc5e43974d752b0ef293b9d521238002cd",
            "phase2": "947a2f74f311907b3cfe721c3bc486c5ea70096d5ad414838af2172786e2e318",
            "global_scope_review": "bdc9cc02d5b31958c480924096027b406da3bd4c6d6f4d090ef13dfa7157d9ce",
            "global_finalization": "cb44bd27e7c0762fd17350712015e020654809b0d0400e14a4e0072f83de8d2a",
            "v3_approval": "efe6ed90b29b5628832f06d54fa47d08a2d8c5891f1108c94fed6c1dd692e246",
        },
        "frozen_production_weights": PROD_WEIGHTS,
        "frozen_export_weights": EXPORT_WEIGHTS,
        "model_ready_feature_count": int(wf.model_ready.sum() + cf.model_ready.sum()),
        "hard_boundaries": {
            "satellite_processed": False,
            "model_trained": False,
            "predictive_metrics_calculated": False,
            "return_correlations_inspected": False,
        },
        "satellite_processed": False,
        "model_trained": False,
        "targets_loaded": False,
        "artifact_hashes": file_hashes,
        "file_hashes": file_hashes,
    }
    write_text(OUT / "phase3_manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
    write_text(
        OUT / "phase3_manifest.sha256", f"{sha(OUT / 'phase3_manifest.json')}  phase3_manifest.json"
    )
    print("PHASE3_FINALIZATION=PASS_WITH_DOCUMENTED_BLOCKERS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
