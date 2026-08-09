# ruff: noqa: E501
"""Independent fail-closed validator for Phase 3 non-satellite controls."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase3"
PROCESSED = ROOT / "data/processed"


def digest(path: Path) -> str:
    """Return SHA-256 of persisted bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    """Raise a validation error when a contract is false."""
    if not condition:
        raise ValueError(message)


def replay_mapping(manifest_path: Path, keys: tuple[str, ...]) -> None:
    """Replay the first artifact-hash mapping found in a prior manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapping = next((manifest.get(key) for key in keys if isinstance(manifest.get(key), dict)), None)
    if mapping is None:
        return
    for relative, expected in mapping.items():
        path = ROOT / relative
        require(path.is_file(), f"prior artifact missing: {relative}")
        require(digest(path) == expected, f"prior artifact changed: {relative}")


def validate() -> list[str]:
    """Validate authority, invariance, schemas, timing, budgets, lineage and boundaries."""
    details: list[str] = []
    authority = yaml.safe_load(
        (ROOT / "configs/global_scope_amendment_v3_APPROVED.yaml").read_text(encoding="utf-8")
    )
    require(authority["protocol_version"] == "1.0.2-global-scope-v3", "wrong governing protocol")
    require(authority["approved"] and authority["active"], "v3 authority not active")
    details.append("governing_v3_authority=pass")

    prior = [
        ("artifacts/phase0/phase0_manifest.json", ("authoritative_artifact_hashes", "file_hashes")),
        ("artifacts/phase1/phase1_manifest.json", ("authoritative_artifact_hashes",)),
        (
            "artifacts/phase1_remediation/phase1_remediation_manifest.json",
            ("authoritative_output_hashes",),
        ),
        ("artifacts/phase2/phase2_manifest.json", ("output_hashes",)),
        (
            "artifacts/global_scope_review/global_scope_review_manifest.json",
            ("review_file_hashes",),
        ),
        ("artifacts/global_scope_finalization/manifest.json", ("file_hashes",)),
        ("artifacts/global_scope_v3_approval/manifest.json", ("file_hashes",)),
    ]
    for relative, keys in prior:
        replay_mapping(ROOT / relative, keys)
    details.append("prior_artifact_invariance=pass")

    manifest = json.loads((OUT / "phase3_manifest.json").read_text(encoding="utf-8"))
    require(manifest["protocol_version"] == "1.0.2-global-scope-v3", "manifest authority mismatch")
    for relative, expected in manifest["file_hashes"].items():
        path = ROOT / relative
        require(
            path.is_file() and digest(path) == expected, f"Phase 3 checksum mismatch: {relative}"
        )
    require(
        float(sum(manifest["frozen_production_weights"].values())) == 1.0,
        "production weights do not sum exactly",
    )
    require(
        abs(sum(manifest["frozen_export_weights"].values()) - 1.0) < 1e-14,
        "export weights do not sum to one",
    )
    require(manifest["model_ready_feature_count"] <= 16, "global M2 feature budget exceeded")
    details.append("manifest_and_weights=pass")

    daily_paths = [
        PROCESSED / "state_daily_weather.parquet",
        PROCESSED / "international_daily_weather.parquet",
    ]
    weekly_paths = [
        PROCESSED / "state_weekly_weather.parquet",
        PROCESSED / "international_weekly_weather.parquet",
    ]
    daily = pd.concat([pd.read_parquet(path) for path in daily_paths], ignore_index=True)
    weekly = pd.concat([pd.read_parquet(path) for path in weekly_paths], ignore_index=True)
    require(not daily.duplicated(["region_id", "observation_date"]).any(), "duplicate daily key")
    require(
        not weekly.duplicated(["region_id", "crop_year", "week_id"]).any(), "duplicate weekly key"
    )
    require(
        (daily.temperature_min_c <= daily.temperature_mean_c).all()
        and (daily.temperature_mean_c <= daily.temperature_max_c).all(),
        "temperature ordering invalid",
    )
    require(daily.precipitation_mm.dropna().ge(0).all(), "negative precipitation")
    require(
        not ((daily.precipitation_mm == 0) & daily.source_missing).any(),
        "missing precipitation converted to zero",
    )
    expected_gdd = (
        ((daily.temperature_min_c.clip(lower=10) + daily.temperature_max_c.clip(upper=30)) / 2) - 10
    ).clip(lower=0)
    require((daily.gdd_daily - expected_gdd).abs().max() < 1e-12, "GDD formula mismatch")
    require(
        set(daily.availability_classification) == {"RETROSPECTIVE_REANALYSIS"},
        "weather classification mismatch",
    )
    require((weekly.expected_daily_count == 5).all(), "weekly expectation mismatch")
    require((weekly.coverage_fraction.between(0, 1)).all(), "invalid weekly coverage")
    require(
        (
            pd.to_datetime(weekly.max_observation_date, utc=True)
            <= pd.to_datetime(weekly.forecast_origin_timestamp, utc=True)
        ).all(),
        "post-origin weather",
    )
    details.append("weather_schema_quality_timing=pass")

    calendar = pd.read_parquet(PROCESSED / "december_weekly_calendar.parquet")
    controls = pd.read_parquet(PROCESSED / "phase3_control_features.parquet")
    keys = ["crop_year", "week_id", "forecast_origin_timestamp"]
    require(not controls.duplicated(keys).any(), "duplicate Phase 3 origins")
    require(
        set(map(tuple, controls[keys].astype(str).to_numpy()))
        == set(map(tuple, calendar[keys].astype(str).to_numpy())),
        "Phase 2 origin mismatch",
    )
    forbidden = (
        "target",
        "return_",
        "ndvi",
        "evi",
        "red_edge",
        "swir",
        "prithvi",
        "prediction",
        "rmse",
        "mae",
        "correlation",
        "p_value",
    )
    require(
        not any(any(token in column.lower() for token in forbidden) for column in controls.columns),
        "forbidden target/satellite/model column",
    )
    details.append("phase2_join_and_boundaries=pass")

    public = pd.read_parquet(PROCESSED / "global_public_corn_controls.parquet")
    require(
        (public.availability_status == "release_unavailable").all(),
        "unverified public value admitted",
    )
    require(public.value.isna().all(), "fabricated/revised public value present")
    details.append("public_vintage_fail_closed=pass")

    crop = pd.read_parquet(PROCESSED / "crop_calendar_controls.parquet")
    require(
        {"BR_FIRST", "BR_SAFRINHA", "AR_EARLY", "AR_LATE"}.issubset(set(crop.crop_season_id)),
        "multi-crop identities missing",
    )
    require(crop.crop_season_id.is_unique, "duplicate crop-season identity")
    details.append("crop_calendar_identity=pass")

    for name in [
        "weather_missingness.csv",
        "control_missingness.csv",
        "source_rights_ledger.csv",
        "source_lineage.csv",
        "weather_feature_dictionary.csv",
        "crop_stage_feature_dictionary.csv",
        "public_control_feature_dictionary.csv",
    ]:
        require(
            (OUT / name).is_file() and (OUT / name).stat().st_size > 0, f"missing audit: {name}"
        )
    readiness = json.loads((OUT / "phase3_readiness_decision.json").read_text(encoding="utf-8"))
    allowed = {"pass", "pass_with_documented_limitations", "blocked", "not_applicable"}
    require(set(readiness["statuses"].values()).issubset(allowed), "invalid readiness status")
    require(
        readiness["statuses"]["phase4_authorization"] == "blocked", "unsafe Phase 4 authorization"
    )
    details.append("lineage_rights_missingness_readiness=pass")
    return details


def main() -> int:
    """Print validation detail and exact required terminal status."""
    try:
        for detail in validate():
            print(detail)
    except Exception as exc:
        print(f"PHASE3_VALIDATION_ERROR={exc}")
        print("PHASE3_CONTROL_DATA_VALIDATION=FAIL")
        return 1
    print("PHASE3_CONTROL_DATA_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
