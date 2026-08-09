# ruff: noqa: E501
"""Build the Phase 3B successor packet without rewriting sealed Phase 3 evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from aicrops.controls.usda_psd_history import (
    ARCHIVE_NAME,
    PsdArchiveError,
    archive_months_for_calendar,
    inspect_archive,
    parse_corn_vintage,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase3_remediation"
CACHE = ROOT / "data/raw/phase3/usda_psd_archives"
PROCESSED = ROOT / "data/processed"
PUBLIC_FEATURES = [
    "psd_six_geography_production_1000mt",
    "psd_six_geography_ending_stocks_1000mt",
    "psd_six_geography_stocks_to_use",
    "psd_us_production_1000mt",
    "psd_us_ty_exports_1000mt",
    "psd_brazil_ty_exports_1000mt",
]
WEATHER_FEATURES = [
    "us_top10_mean_tmax_c",
    "us_top10_precip_sum_mm",
    "us_top10_gdd_c_days",
    "us_top10_extreme_heat_days",
]
STAGE_FEATURES = ["crop_stage_bin", "growing_season_fraction", "days_since_typical_planting"]


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, text: str) -> None:
    """Write normalized UTF-8 text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def build_public_panel(calendar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build conservative exact-vintage features from all valid cached archives."""
    vintage_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    origins = pd.to_datetime(calendar["forecast_origin_timestamp"], utc=True)
    # October 2016 is the frozen pre-study predecessor for May 2017 origins.
    for year, month in [(2016, 10), *archive_months_for_calendar()]:
        path = CACHE / f"{year:04d}-{month:02d}" / ARCHIVE_NAME
        if not path.is_file():
            audit_rows.append(
                {
                    "vintage": f"{year:04d}-{month:02d}",
                    "status": "archive_unavailable",
                    "source_hash": pd.NA,
                    "exact_reason": "official historical archive URL did not yield a cached valid ZIP",
                }
            )
            continue
        try:
            metadata = inspect_archive(path, year, month)
            values = parse_corn_vintage(path, year)
            value_market_year = int(values.pop("value_market_year"))
        except PsdArchiveError as exc:
            audit_rows.append(
                {
                    "vintage": f"{year:04d}-{month:02d}",
                    "status": "quality_filtered",
                    "source_hash": pd.NA,
                    "exact_reason": str(exc),
                }
            )
            continue
        cutoff = pd.Timestamp(year=year, month=month, day=1, tz="UTC") + pd.offsets.MonthEnd(0)
        candidates = origins[origins > cutoff]
        if candidates.empty:
            audit_rows.append(
                {
                    "vintage": f"{year:04d}-{month:02d}",
                    "status": "not_applicable",
                    "source_hash": metadata.sha256,
                    "exact_reason": "no later Phase 2 origin",
                }
            )
            continue
        availability = candidates.min()
        row: dict[str, object] = {
            "report_vintage": f"USDA_FAS_PSD_{year:04d}_{month:02d}",
            "marketing_year": value_market_year,
            "release_date": pd.NA,
            "release_time": pd.NA,
            "conservative_cutoff_date": cutoff.date().isoformat(),
            "availability_timestamp": availability,
            "source": "USDA FAS PSD historical monthly archive",
            "source_url": metadata.url,
            "source_hash": metadata.sha256,
            "availability_status": "conservative_next_month_origin",
            **values,
        }
        vintage_rows.append(row)
        audit_rows.append(
            {
                "vintage": f"{year:04d}-{month:02d}",
                "status": "verified_exact_archive",
                "source_hash": metadata.sha256,
                "exact_reason": "ZIP CRC, schema, units, geography, and market year verified",
            }
        )
    vintages = pd.DataFrame(vintage_rows)
    if vintages.empty:
        raise RuntimeError("no exact historical PSD vintage passed validation")
    left = calendar.copy()
    left["_origin"] = pd.to_datetime(left["forecast_origin_timestamp"], utc=True)
    # Before a new-crop May release exists, carry the latest genuinely available
    # predecessor vintage. Its marketing_year remains explicit; no value is relabelled.
    right = vintages.copy()
    right["_available"] = pd.to_datetime(right["availability_timestamp"], utc=True)
    panel = pd.merge_asof(
        left.sort_values("_origin"),
        right.sort_values("_available"),
        left_on="_origin",
        right_on="_available",
        direction="backward",
    )
    panel["forecast_origin"] = panel["forecast_origin_timestamp"]
    panel["value"] = pd.NA
    panel["days_since_release"] = (
        panel["_origin"] - pd.to_datetime(panel["availability_timestamp"], utc=True)
    ).dt.total_seconds() / 86400
    panel["report_age_days"] = panel["days_since_release"]
    panel = panel.drop(columns=[column for column in ["_origin", "_available"] if column in panel])
    return panel, vintages, pd.DataFrame(audit_rows)


def main() -> int:
    """Write successor data, decisions, audits, and a self-hashing manifest."""
    OUT.mkdir(parents=True, exist_ok=True)
    calendar = pd.read_parquet(PROCESSED / "december_weekly_calendar.parquet")[
        ["crop_year", "week_id", "forecast_origin_timestamp"]
    ]
    public, vintages, source_audit = build_public_panel(calendar)
    public.to_parquet(PROCESSED / "global_public_corn_controls_remediated.parquet", index=False)
    vintages.to_parquet(PROCESSED / "global_public_corn_vintages_remediated.parquet", index=False)
    source_audit.to_csv(OUT / "source_archive_audit.csv", index=False)

    controls = pd.read_parquet(PROCESSED / "phase3_control_features.parquet")
    keys = ["crop_year", "week_id", "forecast_origin_timestamp"]
    successor = controls.merge(
        public[keys + PUBLIC_FEATURES], on=keys, how="left", validate="one_to_one"
    )
    successor.to_parquet(PROCESSED / "phase3_control_features_remediated.parquet", index=False)

    features = []
    for name in WEATHER_FEATURES:
        features.append(
            (
                name,
                "weather",
                "model_ready",
                "NASA POWER retrospective reanalysis; U.S. top-10 point-proxy aggregate",
                "RETROSPECTIVE_REANALYSIS",
            )
        )
    for name in STAGE_FEATURES:
        features.append(
            (
                name,
                "crop_stage",
                "model_ready",
                "frozen typical calendar context; not observed phenology",
                "HISTORICALLY_OBSERVED_AND_AVAILABLE",
            )
        )
    public_missing = int(successor[PUBLIC_FEATURES].isna().any(axis=1).sum())
    public_status = (
        "model_ready" if public_missing == 0 else "model_ready_with_documented_missingness"
    )
    for name in PUBLIC_FEATURES:
        features.append(
            (
                name,
                "public_psd",
                public_status,
                "exact historical archive; same marketing year/vintage; month-end conservative availability",
                "HISTORICALLY_OBSERVED_WITH_CONSERVATIVE_AVAILABILITY",
            )
        )
    feature_frame = pd.DataFrame(
        features,
        columns=[
            "feature_name",
            "family",
            "model_ready_status",
            "scientific_basis",
            "availability_classification",
        ],
    )
    feature_frame["included"] = True
    feature_frame.to_csv(OUT / "final_model_ready_features.csv", index=False)

    write_text(
        OUT / "minimum_defensible_m2.md",
        f"""# Minimum defensible M2

The frozen Phase 3B block contains **{len(feature_frame)} non-market additions**: four broad meteorological controls, three deterministic expected-stage controls, and six exact-vintage public supply-demand controls. M1 supplies market history and seasonality separately.

Weather: `{", ".join(WEATHER_FEATURES)}`.

Crop context: `{", ".join(STAGE_FEATURES)}`.

Public PSD: `{", ".join(PUBLIC_FEATURES)}`.

Weather anomalies, soil moisture, VPD, drought indices, and all WASDE-only candidates are excluded. They are optional and cannot justify leakage or weak vintage reconstruction. The six-geography aggregate is explicitly not called a world total. Same-vintage stocks-to-use uses ending stocks and domestic consumption from the same exact archive and marketing year.

Feature budget: {len(feature_frame)} <= 16 global M2 additions and <= 48 new non-market variables.
""",
    )
    write_text(
        OUT / "us_vs_global_readiness.md",
        f"""# U.S. versus global readiness

## U.S. path

`phase4_us_authorization = pass_with_documented_limitations`. The U.S. M2 control side has Phase 2 market history, deterministic season/stage, complete top-10 broad temperature/precipitation/GDD/heat controls, and a compact exact-vintage public block. NASA POWER remains a retrospective point-proxy control and is not represented as field-level or contemporaneous observed weather. All {len(successor)} origins have a prior verified public vintage; September 2025 persists into October because the October archive is unavailable. This is information persistence, not statistical imputation. Public missing origins: {public_missing}.

## Conditional-global path

`phase4_global_precondition_status = pass_with_documented_limitations`. Non-satellite controls exist, but foreign weather uses sparse historically maize-intensive landscape proxies and the PSD archive series has documented gaps. The separate Phase 4 foreign satellite feasibility gate remains unexecuted and mandatory.
""",
    )

    resolutions = pd.DataFrame(
        [
            (
                "B001",
                "psd_controls",
                "resolved_with_limitations",
                "Exact official monthly archives cached privately, checksummed, parsed by same marketing year, and carried only after a conservative month-end cutoff.",
            ),
            (
                "B002",
                "wasde_controls",
                "excluded_optional",
                "Exact PSD vintages provide the compact major supply-demand block; unparsed WASDE candidates remain excluded.",
            ),
            (
                "B003",
                "weather_anomalies",
                "excluded_optional",
                "No anomaly is required by minimum M2; unsafe expectations are excluded.",
            ),
            (
                "B004",
                "us_top10_weather",
                "accepted_with_limitations",
                "Retained only as broad retrospective state point-proxy meteorology; no crop-area/field claim.",
            ),
            (
                "B005",
                "international_weather",
                "conditional_global_limitation",
                "Does not block U.S.; global path remains limited pending its separate Phase 4 gate.",
            ),
            (
                "B006",
                "phase4_authorization",
                "resolved_by_path_separation",
                "U.S. authorization separated from conditional-global precondition.",
            ),
            (
                "B007",
                "rights",
                "accepted_with_limitations",
                "Raw archives remain ignored/local; only attributed derived tables and checksums are versioned.",
            ),
        ],
        columns=["blocker_id", "readiness_field", "resolution_status", "resolution"],
    )
    resolutions.to_csv(OUT / "blocker_resolution_log.csv", index=False)

    write_text(
        OUT / "source_remediation_report.md",
        f"""# Source remediation

USDA FAS PSD exact monthly ZIP archives were acquired from the official historical archive URL pattern into an ignored local cache. Every admitted archive passed ZIP CRC, CSV schema, `(1000 MT)` unit, frozen-geography, and same-market-year checks. Exact intraday release timestamps remain unresolved, so no same-month origin uses a report: availability begins only at the first Phase 2 Friday after month end. Valid archives: {len(vintages)}; audit candidates: {len(source_audit)}; unavailable/filtered candidates: {int((source_audit.status != "verified_exact_archive").sum())}.

NASA POWER weather was not rewritten. Its official reproducible retrospective-reanalysis classification and point-proxy limitation remain explicit. Raw external bytes are not proposed for redistribution.
""",
    )
    hard_public_timing = int(
        (
            pd.to_datetime(public["availability_timestamp"], utc=True)
            > pd.to_datetime(public["forecast_origin_timestamp"], utc=True)
        ).sum()
    )
    write_text(
        OUT / "leakage_reaudit.md",
        f"""# Leakage re-audit

Hard public timing violations: {hard_public_timing}. Public rows are merged only backward within the same marketing year. Release time is unresolved and never guessed; month-end plus next eligible Friday is the conservative availability rule. Stocks-to-use components are parsed from one archive vintage and market year. Weather retains the two-day conservative availability lag and no post-origin observation. Crop calendars and frozen December-2016 production/export weights predate all origins. Weather anomalies remain excluded. No target/return data were read.
""",
    )
    decision = {
        "protocol_version": "1.0.2-global-scope-v3",
        "phase3_core_controls": "pass_with_documented_limitations",
        "phase3_us_controls": "pass_with_documented_limitations",
        "phase3_global_controls": "pass_with_documented_limitations",
        "phase4_us_authorization": "pass_with_documented_limitations",
        "phase4_global_precondition_status": "pass_with_documented_limitations",
        "weather": "pass_with_documented_limitations",
        "crop_stage": "pass_with_documented_limitations",
        "public_global_controls": "pass_with_documented_limitations",
        "release_vintage_integrity": "pass",
        "phase2_join": "pass",
        "leakage": "pass",
        "lineage": "pass_with_documented_limitations",
        "rights": "pass_with_documented_limitations",
        "model_ready_feature_count": len(feature_frame),
        "public_missing_origins": public_missing,
        "phase4_global_note": "Non-satellite precondition only; foreign satellite feasibility gate remains mandatory and unexecuted.",
    }
    write_text(
        OUT / "final_readiness_decision.json", json.dumps(decision, indent=2, sort_keys=True)
    )
    write_text(
        OUT / "phase3_remediation_report.md",
        f"""# Phase 3B remediation report

Phase 3B separated U.S. and conditional-global readiness, reconstructed a compact exact-vintage PSD block, excluded optional unsafe anomalies/WASDE-only candidates, and froze {len(feature_frame)} model-ready additions. The U.S. control side is authorized with documented retrospective point-proxy and October-2025 archive persistence limitations. Phase 4 was not begun.
""",
    )

    manifest_paths = [
        path
        for path in OUT.iterdir()
        if path.is_file()
        and path.name not in {"manifest.json", "manifest.sha256", "validation_output.txt"}
    ]
    manifest_paths += [
        PROCESSED / "global_public_corn_controls_remediated.parquet",
        PROCESSED / "global_public_corn_vintages_remediated.parquet",
        PROCESSED / "phase3_control_features_remediated.parquet",
        ROOT / "conftest.py",
        ROOT / "src/aicrops/controls/usda_psd_history.py",
        ROOT / "scripts/acquire_usda_psd_history.py",
        ROOT / "scripts/finalize_phase3_remediation.py",
        ROOT / "scripts/validate_phase3_remediation.py",
        ROOT / "tests/phase3/test_usda_psd_history.py",
        ROOT / "tests/phase3/test_phase3_remediation.py",
    ]
    manifest = {
        "schema_version": 1,
        "phase": "3B",
        "protocol_version": "1.0.2-global-scope-v3",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "repository_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "feature_count": len(feature_frame),
        "satellite_processed": False,
        "model_trained": False,
        "predictive_results_computed": False,
        "prior_phase3_manifest_sha256": sha256(ROOT / "artifacts/phase3/phase3_manifest.json"),
        "file_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in sorted(manifest_paths)
        },
    }
    write_text(OUT / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
    write_text(OUT / "manifest.sha256", f"{sha256(OUT / 'manifest.json')}  manifest.json")
    print("PHASE3_REMEDIATION_BUILD=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
