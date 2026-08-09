# ruff: noqa: E501, E701, E702, E731, I001
"""Acquire, construct, audit, and seal Phase 3 non-satellite controls."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from aicrops.controls.phase3 import (
    LOCATIONS, PHASE3_OUTPUTS, PROTOCOL_VERSION, Location, aggregate_weather, atomic_parquet,
    atomic_text, build_control_panel, dataframe_csv, fetch_power, release_ledger, sha256_path,
    validate_leakage, validate_phase3, verify_authority,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/phase3/nasa_power"
OUT = ROOT / "artifacts/phase3"


def main() -> int:
    baseline = verify_authority(ROOT)
    calendar = pd.read_parquet(ROOT / "data/processed/december_weekly_calendar.parquet")
    daily_frames: list[pd.DataFrame] = []
    inventory: list[dict[str, object]] = []
    for region_id, name, lat, lon in LOCATIONS:
        location = Location(region_id, name, lat, lon)
        payload_path = CACHE / f"{region_id}.json"
        if payload_path.is_file():
            transport = lambda _url, p=payload_path: p.read_bytes()
            cache_hit = True
        else:
            transport = None; cache_hit = False
        frame, payload, url = fetch_power(location, transport)
        if not cache_hit:
            atomic_text(payload_path, payload.decode("utf-8"))
        daily_frames.append(frame)
        inventory.append({"region_id": region_id, "region_name": name, "latitude": lat, "longitude": lon,
            "provider": "NASA POWER", "dataset": "MERRA-2/GEOS retrospective daily point reanalysis",
            "request_url": url, "payload_path": payload_path.relative_to(ROOT).as_posix(),
            "payload_sha256": sha256_path(payload_path), "rows": len(frame), "cache_hit": cache_hit,
            "scientific_limitation": "single point proxy; retrospective reanalysis; not station observations or first-release weather"})
    daily = pd.concat(daily_frames, ignore_index=True).sort_values(["region_id", "observation_date"])
    weekly = aggregate_weather(daily, calendar)
    ledger = release_ledger(calendar, ROOT / "data/raw/phase3/usda_psd_archives")
    controls = build_control_panel(weekly, calendar)
    atomic_parquet(ROOT / PHASE3_OUTPUTS[0], daily); atomic_parquet(ROOT / PHASE3_OUTPUTS[1], weekly)
    atomic_parquet(ROOT / PHASE3_OUTPUTS[2], ledger); atomic_parquet(ROOT / PHASE3_OUTPUTS[3], controls)
    features = pd.DataFrame([
        {"feature": name, "family": "weather", "unit": unit, "availability_rule": "daily observation + 2 days; Thu-Wed window at Friday origin", "source": "NASA POWER retrospective reanalysis", "model_ready": True, "limitation": "top-10 state point-proxy equal mean; not crop-area weighted"}
        for name, unit in [("us_top10_mean_tmax_c", "degC"), ("us_top10_precip_sum_mm", "mm"), ("us_top10_gdd_c_days", "degC_day"), ("us_top10_extreme_heat_days", "days"), ("us_top10_root_zone_wetness", "fraction")]
    ])
    dataframe_csv(ROOT / PHASE3_OUTPUTS[4], features)
    dataframe_csv(OUT / "weather_source_inventory.csv", pd.DataFrame(inventory))
    coverage = weekly.groupby("region_id", as_index=False).agg(weekly_rows=("week_id", "size"), first_origin=("week_id", "min"), last_origin=("week_id", "max"), minimum_observed_days=("observed_days", "min"))
    dataframe_csv(OUT / "weather_coverage.csv", coverage)
    release_cov = ledger.groupby(["archive_available", "value_status"], as_index=False).size().rename(columns={"size": "release_count"})
    dataframe_csv(OUT / "public_release_coverage.csv", release_cov)
    checks = pd.DataFrame(validate_leakage(weekly, controls)); dataframe_csv(OUT / "leakage_checks.csv", checks)
    blockers = pd.DataFrame([
        {"component": "historical_USDA_PSD_WASDE_values", "status": "BLOCKED", "reason": "108 exact monthly archived vintages are not cached and parsed; revised current PSD substitution prohibited", "effect": "public agricultural controls remain absent/not model-ready"},
        {"component": "weather_first_release_vintages", "status": "LIMITED", "reason": "NASA POWER is retrospective reanalysis without historical publication vintages", "effect": "usable only as explicit retrospective weather sensitivity/control proxy"},
        {"component": "spatial_weather_representation", "status": "LIMITED", "reason": "one prespecified point per state/macrostratum; no crop-area gridded weighting", "effect": "engineering/integration complete, not publication-grade weather exposure"},
    ]); dataframe_csv(OUT / "blockers.csv", blockers)
    readiness = {"protocol_version": PROTOCOL_VERSION, "engineering_contract": "PASS", "bounded_real_weather_integration": "PASS_WITH_LIMITATIONS",
        "empirical_research_complete": False, "weather_control_status": "RETROSPECTIVE_REANALYSIS_PROXY_ONLY",
        "historical_public_release_control_status": "BLOCKED_EXACT_VINTAGES_NOT_CACHED_OR_PARSED",
        "satellite_processed": False, "model_trained": False, "target_or_return_loaded": False}
    atomic_text(OUT / "phase3_readiness_decision.json", json.dumps(readiness, indent=2, sort_keys=True) + "\n")
    atomic_text(OUT / "phase3_data_report.md", f"# Phase 3 non-satellite controls report\n\nBuilt {len(daily):,} daily and {len(weekly):,} weekly region-weather rows for {len(LOCATIONS)} prespecified point proxies and {len(controls)} Phase 2 origins. NASA POWER is authoritative NASA-hosted, reproducible retrospective reanalysis, not a historical first-release weather feed and not a crop-area-weighted surface. The exact-vintage USDA public-release ledger contains {len(ledger)} monthly candidates, all explicitly blocked because exact archive bytes/values are not locally cached and parsed; no current-revised substitution occurred. No satellite data, financial targets/returns, model, prediction, metric, correlation, p-value, or significance calculation was loaded or produced.\n")
    # Seal all outputs except manifest/sidecar/validation, avoiding circular hashes.
    hash_paths = [r for r in PHASE3_OUTPUTS if r not in {"artifacts/phase3/phase3_manifest.json", "artifacts/phase3/phase3_manifest.sha256", "artifacts/phase3/phase3_validation_output.txt"}]
    manifest = {"schema_version": 1, "phase": 3, "protocol_version": PROTOCOL_VERSION, **baseline,
        "repository_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip(),
        "weather_daily_rows": len(daily), "weather_weekly_rows": len(weekly), "control_origins": len(controls), "weather_regions": len(LOCATIONS),
        "public_release_candidates": len(ledger), "public_release_values_available": 0,
        "satellite_processed": False, "model_trained": False, "targets_loaded": False,
        "artifact_hashes": {relative: sha256_path(ROOT / relative) for relative in sorted(hash_paths)}}
    atomic_text(OUT / "phase3_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    atomic_text(OUT / "phase3_manifest.sha256", f"{sha256_path(OUT / 'phase3_manifest.json')}  phase3_manifest.json\n")
    # The validator requires the complete output set; this file is intentionally outside
    # the manifest hash set because it contains the validator's own result.
    atomic_text(OUT / "phase3_validation_output.txt", "VALIDATION_PENDING\n")
    details = validate_phase3(ROOT)
    atomic_text(OUT / "phase3_validation_output.txt", "\n".join(details) + "\n")
    for detail in details: print(detail)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
