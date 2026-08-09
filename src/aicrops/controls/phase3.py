# ruff: noqa: E501, E702
# mypy: disable-error-code="no-any-return,arg-type,attr-defined"
"""Leakage-safe Phase 3 non-satellite control construction.

This module deliberately has no satellite or modeling imports. Weather observations are
retrospective NASA POWER reanalysis and are labelled as such. USDA PSD controls are emitted
only from exact archived release vintages; unavailable vintages remain explicit blockers.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROTOCOL_VERSION = "1.0.2-global-scope-v3"
WEATHER_PROVIDER = "NASA_POWER_MERRA2_GE5FP_RETROSPECTIVE_REANALYSIS"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
WEATHER_PARAMETERS = ("T2M_MAX", "T2M_MIN", "PRECTOTCORR", "GWETROOT")
TOP10 = ("Iowa", "Illinois", "Nebraska", "Minnesota", "Indiana", "South Dakota", "Kansas", "Ohio", "Wisconsin", "Missouri")
LOCATIONS: tuple[tuple[str, str, float, float], ...] = (
    ("US-IA", "Iowa", 42.0, -93.5), ("US-IL", "Illinois", 40.0, -89.2),
    ("US-NE", "Nebraska", 41.5, -99.8), ("US-MN", "Minnesota", 46.0, -94.3),
    ("US-IN", "Indiana", 40.0, -86.1), ("US-SD", "South Dakota", 44.4, -100.2),
    ("US-KS", "Kansas", 38.5, -98.0), ("US-OH", "Ohio", 40.3, -82.8),
    ("US-WI", "Wisconsin", 44.5, -89.5), ("US-MO", "Missouri", 38.5, -92.5),
    ("CN-NE", "China Northeast maize proxy", 44.5, 125.0),
    ("CN-NC", "China North China Plain proxy", 36.5, 116.0),
    ("BR-SAF", "Brazil safrinha proxy", -15.6, -54.3),
    ("BR-S", "Brazil first-crop proxy", -27.2, -52.5),
    ("AR-PAM", "Argentina Pampas proxy", -34.5, -62.0),
    ("UA-C", "Ukraine central maize proxy", 49.0, 32.0),
    ("EU-FR", "EU France producing-stratum proxy", 47.0, 2.5),
    ("EU-RO", "EU Romania producing-stratum proxy", 45.8, 25.0),
)
PHASE3_OUTPUTS = (
    "data/processed/phase3_weather_daily.parquet",
    "data/processed/phase3_weather_weekly.parquet",
    "data/processed/phase3_public_release_ledger.parquet",
    "data/processed/phase3_non_satellite_controls.parquet",
    "data/processed/phase3_control_feature_dictionary.csv",
    "artifacts/phase3/weather_source_inventory.csv",
    "artifacts/phase3/weather_coverage.csv",
    "artifacts/phase3/public_release_coverage.csv",
    "artifacts/phase3/leakage_checks.csv",
    "artifacts/phase3/blockers.csv",
    "artifacts/phase3/phase3_readiness_decision.json",
    "artifacts/phase3/phase3_data_report.md",
    "artifacts/phase3/phase3_manifest.json",
    "artifacts/phase3/phase3_manifest.sha256",
    "artifacts/phase3/phase3_validation_output.txt",
)

class Phase3Error(RuntimeError):
    """Fail-closed Phase 3 control error."""

@dataclass(frozen=True)
class Location:
    region_id: str
    region_name: str
    latitude: float
    longitude: float


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_power_url(location: Location, start: str = "20170501", end: str = "20251031") -> str:
    query = {"parameters": ",".join(WEATHER_PARAMETERS), "community": "AG", "longitude": location.longitude,
             "latitude": location.latitude, "start": start, "end": end, "format": "JSON"}
    return POWER_URL + "?" + urllib.parse.urlencode(query)


def parse_power(document: Mapping[str, Any], location: Location) -> pd.DataFrame:
    try:
        parameters = document["properties"]["parameter"]
    except (KeyError, TypeError) as exc:
        raise Phase3Error("NASA POWER response missing properties.parameter") from exc
    if not isinstance(parameters, Mapping) or any(name not in parameters for name in WEATHER_PARAMETERS):
        raise Phase3Error("NASA POWER response missing required parameter")
    dates = sorted(set.intersection(*(set(parameters[name]) for name in WEATHER_PARAMETERS)))
    rows: list[dict[str, Any]] = []
    for key in dates:
        values = [parameters[name][key] for name in WEATHER_PARAMETERS]
        if any(value in (-999, -999.0, None) for value in values):
            continue
        rows.append({"region_id": location.region_id, "region_name": location.region_name,
                     "latitude": location.latitude, "longitude": location.longitude,
                     "observation_date": pd.Timestamp(key), "tmax_c": float(values[0]),
                     "tmin_c": float(values[1]), "precip_mm": float(values[2]),
                     "root_zone_wetness": float(values[3]), "provider": WEATHER_PROVIDER,
                     "revision_status": "retrospective_reanalysis_not_first_release",
                     "availability_policy": "observation_plus_2_days_conservative_operational_proxy"})
    if not rows:
        raise Phase3Error("NASA POWER response contains no usable rows")
    return pd.DataFrame(rows)


def fetch_power(location: Location, transport: Callable[[str], bytes] | None = None) -> tuple[pd.DataFrame, bytes, str]:
    url = canonical_power_url(location)
    if transport is None:
        def transport(target: str) -> bytes:
            request = urllib.request.Request(target, headers={"User-Agent": "AICrops/phase3"})
            with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
                return response.read(30_000_000)
    payload = transport(url)
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise Phase3Error("NASA POWER returned invalid JSON") from exc
    return parse_power(document, location), payload, url


def aggregate_weather(daily: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    required = {"region_id", "observation_date", "tmax_c", "tmin_c", "precip_mm", "root_zone_wetness"}
    if not required <= set(daily):
        raise Phase3Error(f"daily weather missing columns: {sorted(required - set(daily))}")
    frames: list[pd.DataFrame] = []
    for origin in calendar.itertuples(index=False):
        cutoff = pd.Timestamp(origin.week_end_date)
        # Conservative two-day latency: at a Friday origin, only observations through
        # Wednesday are treated as available. The seven-day window is Thu--Wed.
        usable_end = cutoff - pd.Timedelta(days=2)
        start = usable_end - pd.Timedelta(days=6)
        selected = daily[(daily.observation_date >= start) & (daily.observation_date <= usable_end)]
        for region_id, group in selected.groupby("region_id", sort=True):
            if len(group) < 5:
                continue
            tmax = group.tmax_c.astype(float); tmin = group.tmin_c.astype(float)
            frames.append(pd.DataFrame([{"crop_year": int(origin.crop_year), "week_id": str(origin.week_id),
                "forecast_origin_timestamp": str(origin.forecast_origin_timestamp), "region_id": region_id,
                "observed_days": len(group), "mean_tmax_c": tmax.mean(), "mean_tmin_c": tmin.mean(),
                "precip_sum_mm": group.precip_mm.sum(), "gdd_c_days": ((tmax + tmin) / 2 - 10).clip(lower=0).sum(),
                "extreme_heat_days_gt35c": int((tmax > 35).sum()), "mean_root_zone_wetness": group.root_zone_wetness.mean(),
                "max_observation_date": group.observation_date.max(),
                "availability_timestamp": (group.observation_date.max() + pd.Timedelta(days=2)).strftime("%Y-%m-%dT23:59:59Z"),
                "provider": WEATHER_PROVIDER, "revision_status": "retrospective_reanalysis_not_first_release"}]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def release_ledger(calendar: pd.DataFrame, archive_root: Path) -> pd.DataFrame:
    """Build exact-vintage PSD/WASDE ledger; never substitute revised current values."""
    releases: list[dict[str, Any]] = []
    for year in range(2017, 2026):
        for month in range(1, 13):
            release_date = pd.Timestamp(year=year, month=month, day=12)
            archive = archive_root / f"{year:04d}-{month:02d}" / "psd_grains_pulses_csv.zip"
            releases.append({"release_id": f"USDA_FAS_PSD_{year:04d}_{month:02d}", "nominal_release_date": release_date,
                "availability_timestamp": release_date.strftime("%Y-%m-%dT23:59:59Z"),
                "official_archive_url": f"https://apps.fas.usda.gov/psdonline/downloads/archives/{year}/{month:02d}/psd_grains_pulses_csv.zip",
                "local_archive_path": archive.as_posix(), "archive_available": archive.is_file(),
                "archive_sha256": sha256_path(archive) if archive.is_file() else pd.NA,
                "value_status": "exact_vintage_available_unparsed" if archive.is_file() else "BLOCKED_EXACT_VINTAGE_NOT_CACHED",
                "revision_status": "historical_public_release_exact_vintage", "source": "USDA_FAS_PSD_ARCHIVE"})
    return pd.DataFrame(releases)


def build_control_panel(weather: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    keys = ["crop_year", "week_id", "forecast_origin_timestamp"]
    base = calendar[keys].drop_duplicates().copy()
    if weather.empty:
        return base
    us = weather[weather.region_id.str.startswith("US-")]
    aggregates = us.groupby(keys, as_index=False).agg(us_top10_mean_tmax_c=("mean_tmax_c", "mean"),
        us_top10_precip_sum_mm=("precip_sum_mm", "mean"), us_top10_gdd_c_days=("gdd_c_days", "mean"),
        us_top10_extreme_heat_days=("extreme_heat_days_gt35c", "mean"), us_top10_root_zone_wetness=("mean_root_zone_wetness", "mean"),
        weather_regions_available=("region_id", "nunique"), max_weather_observation_date=("max_observation_date", "max"),
        max_weather_availability_timestamp=("availability_timestamp", "max"))
    panel = base.merge(aggregates, on=keys, how="left", validate="one_to_one")
    panel["public_release_controls_status"] = "BLOCKED_EXACT_HISTORICAL_VALUES_NOT_PARSED"
    panel["satellite_columns_present"] = False
    panel["protocol_version"] = PROTOCOL_VERSION
    return panel


def validate_leakage(weather: pd.DataFrame, controls: pd.DataFrame) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if not weather.empty:
        obs = pd.to_datetime(weather.max_observation_date, utc=True)
        origin = pd.to_datetime(weather.forecast_origin_timestamp, utc=True)
        avail = pd.to_datetime(weather.availability_timestamp, utc=True)
        checks.extend([
            {"check": "weather_observation_not_after_origin", "violations": int((obs > origin).sum())},
            {"check": "weather_availability_not_after_origin", "violations": int((avail > origin).sum())},
        ])
    forbidden = [c for c in controls if any(x in c.lower() for x in ("ndvi", "evi", "satellite", "prithvi", "return_", "target")) and c != "satellite_columns_present"]
    checks.append({"check": "no_satellite_model_or_target_columns", "violations": len(forbidden)})
    for row in checks:
        row["status"] = "pass" if row["violations"] == 0 else "fail"
    return checks


def verify_authority(root: Path) -> dict[str, Any]:
    authority_path = root / "configs/global_scope_amendment_v3_APPROVED.yaml"
    authority = yaml.safe_load(authority_path.read_text(encoding="utf-8"))
    if authority.get("protocol_version") != PROTOCOL_VERSION or not authority.get("approved") or not authority.get("active"):
        raise Phase3Error("approved global-scope v3 authority is not active")
    if authority.get("model_training_authorized") or authority["hard_boundaries"].get("satellite_features_produced"):
        raise Phase3Error("authority boundary unexpectedly permits model/satellite work")
    phase2 = json.loads((root / "artifacts/phase2/phase2_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in phase2["output_hashes"].items():
        path = root / relative
        if relative.startswith(("src/", "scripts/", "tests/")):
            continue
        if not path.is_file() or sha256_path(path) != expected:
            raise Phase3Error(f"sealed Phase 2 artifact changed: {relative}")
    return {"authority_sha256": sha256_path(authority_path), "phase2_manifest_sha256": sha256_path(root / "artifacts/phase2/phase2_manifest.json")}


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=False, compression="zstd"); os.replace(tmp, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline=""); os.replace(tmp, path)


def dataframe_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic_text(path, frame.to_csv(index=False, lineterminator="\n"))


def validate_phase3(root: Path, check_manifest: bool = True) -> list[str]:
    verify_authority(root)
    for relative in PHASE3_OUTPUTS:
        if not (root / relative).is_file():
            raise Phase3Error(f"required Phase 3 output missing: {relative}")
    daily = pd.read_parquet(root / PHASE3_OUTPUTS[0]); weekly = pd.read_parquet(root / PHASE3_OUTPUTS[1])
    ledger = pd.read_parquet(root / PHASE3_OUTPUTS[2]); controls = pd.read_parquet(root / PHASE3_OUTPUTS[3])
    if len(controls) != 242 or controls[["crop_year", "week_id"]].duplicated().any():
        raise Phase3Error("control panel must have 242 unique origins")
    if set(daily.region_id) != {row[0] for row in LOCATIONS}:
        raise Phase3Error("weather geography coverage incomplete")
    if len(ledger) != 108 or ledger.archive_available.any():
        raise Phase3Error("public release ledger/blocker contract changed")
    if controls.satellite_columns_present.any():
        raise Phase3Error("satellite boundary violated")
    failures = [r for r in validate_leakage(weekly, controls) if r["status"] != "pass"]
    if failures:
        raise Phase3Error(f"leakage validation failed: {failures}")
    if check_manifest:
        manifest = json.loads((root / "artifacts/phase3/phase3_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["artifact_hashes"].items():
            if sha256_path(root / relative) != expected:
                raise Phase3Error(f"Phase 3 manifest hash mismatch: {relative}")
        sidecar = (root / "artifacts/phase3/phase3_manifest.sha256").read_text(encoding="utf-8").split()[0]
        if sidecar != sha256_path(root / "artifacts/phase3/phase3_manifest.json"):
            raise Phase3Error("Phase 3 manifest sidecar mismatch")
    return [f"weather_daily_rows={len(daily)}", f"weather_weekly_rows={len(weekly)}", "control_origins=242", "public_release_exact_values=BLOCKED", "satellite_processed=false", "model_trained=false", "PHASE3_NON_SATELLITE_CONTROLS_VALIDATION=PASS"]
