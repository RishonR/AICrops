# ruff: noqa: E501, E701, E702, I001
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import pytest
from aicrops.controls.phase3 import (
    LOCATIONS, PHASE3_OUTPUTS, PROTOCOL_VERSION, TOP10, WEATHER_PARAMETERS, Location,
    Phase3Error, aggregate_weather, build_control_panel, canonical_power_url, parse_power,
    release_ledger, validate_leakage, validate_phase3, verify_authority,
)
ROOT = Path(__file__).resolve().parents[2]

def document(value: float = 1.0) -> dict:
    return {"properties": {"parameter": {p: {"20170501": value, "20170502": value + 1} for p in WEATHER_PARAMETERS}}}

def test_01_protocol_version(): assert PROTOCOL_VERSION == "1.0.2-global-scope-v3"
def test_02_top10_exact(): assert len(TOP10) == 10 and TOP10[0] == "Iowa" and TOP10[-1] == "Missouri"
def test_03_locations_unique(): assert len({x[0] for x in LOCATIONS}) == len(LOCATIONS) == 18
def test_04_us_locations_complete(): assert sum(x[0].startswith("US-") for x in LOCATIONS) == 10
def test_05_international_locations_present(): assert {x[0].split("-")[0] for x in LOCATIONS} >= {"CN", "BR", "AR", "UA", "EU"}
def test_06_power_url_https(): assert canonical_power_url(Location("x", "x", 1, 2)).startswith("https://power.larc.nasa.gov/")
def test_07_power_url_parameters(): assert "T2M_MAX" in canonical_power_url(Location("x", "x", 1, 2))
def test_08_parse_power_rows(): assert len(parse_power(document(), Location("x", "x", 1, 2))) == 2
def test_09_parse_power_columns(): assert {"tmax_c", "tmin_c", "precip_mm", "root_zone_wetness"} <= set(parse_power(document(), Location("x", "x", 1, 2)))
def test_10_parse_power_reanalysis_label(): assert parse_power(document(), Location("x", "x", 1, 2)).revision_status.eq("retrospective_reanalysis_not_first_release").all()
def test_11_parse_power_missing_root():
    with pytest.raises(Phase3Error): parse_power({}, Location("x", "x", 1, 2))
def test_12_parse_power_missing_parameter():
    bad = document(); del bad["properties"]["parameter"]["GWETROOT"]
    with pytest.raises(Phase3Error): parse_power(bad, Location("x", "x", 1, 2))
def test_13_parse_power_drops_sentinel():
    bad = document(); bad["properties"]["parameter"]["GWETROOT"]["20170501"] = -999
    assert len(parse_power(bad, Location("x", "x", 1, 2))) == 1
def test_14_phase3_outputs_unique(): assert len(PHASE3_OUTPUTS) == len(set(PHASE3_OUTPUTS))
def test_15_phase3_has_four_parquets(): assert sum(x.endswith(".parquet") for x in PHASE3_OUTPUTS) == 4
def test_16_authority_active(): assert verify_authority(ROOT)["authority_sha256"]
def test_17_release_ledger_count(tmp_path: Path):
    cal = pd.DataFrame({"crop_year": [2017]})
    assert len(release_ledger(cal, tmp_path)) == 108
def test_18_release_ledger_blocks_missing(tmp_path: Path):
    result = release_ledger(pd.DataFrame(), tmp_path)
    assert not result.archive_available.any()
def test_19_release_ledger_exact_vintage_label(tmp_path: Path): assert release_ledger(pd.DataFrame(), tmp_path).revision_status.eq("historical_public_release_exact_vintage").all()
def test_20_release_urls_are_official(tmp_path: Path): assert release_ledger(pd.DataFrame(), tmp_path).official_archive_url.str.startswith("https://apps.fas.usda.gov/").all()
def test_21_build_control_panel_preserves_origins():
    cal = pd.DataFrame({"crop_year": [2017], "week_id": ["x"], "forecast_origin_timestamp": ["2017-01-01T00:00:00Z"]})
    assert len(build_control_panel(pd.DataFrame(), cal)) == 1
def test_22_build_control_panel_no_satellite():
    cal = pd.DataFrame({"crop_year": [2017], "week_id": ["x"], "forecast_origin_timestamp": ["2017-01-01T00:00:00Z"]})
    assert not build_control_panel(pd.DataFrame(), cal).filter(like="satellite_columns_present").any().any()
def test_23_aggregate_rejects_missing_columns():
    with pytest.raises(Phase3Error): aggregate_weather(pd.DataFrame(), pd.DataFrame())
def test_24_leakage_detects_future_observation():
    weather = pd.DataFrame({"max_observation_date": ["2020-01-02"], "forecast_origin_timestamp": ["2020-01-01T23:00:00Z"], "availability_timestamp": ["2020-01-03T00:00:00Z"]})
    assert validate_leakage(weather, pd.DataFrame())[0]["violations"] == 1
def test_25_leakage_clean_empty_weather(): assert validate_leakage(pd.DataFrame(), pd.DataFrame())[-1]["status"] == "pass"
def test_26_final_artifacts_exist(): assert all((ROOT / p).is_file() for p in PHASE3_OUTPUTS)
def test_27_final_daily_geographies(): assert pd.read_parquet(ROOT / PHASE3_OUTPUTS[0]).region_id.nunique() == 18
def test_28_final_control_origins(): assert len(pd.read_parquet(ROOT / PHASE3_OUTPUTS[3])) == 242
def test_29_manifest_boundaries():
    manifest = json.loads((ROOT / "artifacts/phase3/phase3_manifest.json").read_text())
    assert manifest["satellite_processed"] is False and manifest["model_trained"] is False and manifest["targets_loaded"] is False
def test_30_final_validation_line(): assert validate_phase3(ROOT)[-1] == "PHASE3_NON_SATELLITE_CONTROLS_VALIDATION=PASS"
