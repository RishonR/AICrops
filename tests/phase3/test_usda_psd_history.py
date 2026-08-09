from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from aicrops.controls.usda_psd_history import (
    PsdArchiveError,
    archive_months_for_calendar,
    build_historical_psd_features,
    inspect_archive,
    next_phase2_origin,
    parse_corn_vintage,
)


def _archive(path: Path, rows: list[dict[str, object]]) -> Path:
    columns = [
        "Commodity_Description",
        "Country_Name",
        "Market_Year",
        "Attribute_ID",
        "Attribute_Description",
        "Unit_Description",
        "Value",
    ]
    payload = pd.DataFrame(rows, columns=columns).to_csv(index=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("psd_grains_pulses.csv", payload)
    return path


def _rows(year: int, multiplier: int = 1) -> list[dict[str, object]]:
    countries = ["United States", "China", "Brazil", "Argentina", "Ukraine", "European Union"]
    rows: list[dict[str, object]] = []
    for index, country in enumerate(countries, 1):
        for attribute, attribute_id, value in [
            ("Production", 28, 100 * index * multiplier),
            ("Ending Stocks", 176, 10 * index * multiplier),
            ("Domestic Consumption", 125, 80 * index * multiplier),
            ("TY Exports", 88, 5 * index * multiplier),
        ]:
            rows.append(
                {
                    "Commodity_Description": "Corn",
                    "Country_Name": country,
                    "Market_Year": year,
                    "Attribute_ID": attribute_id,
                    "Attribute_Description": attribute,
                    "Unit_Description": "(1000 MT)",
                    "Value": value,
                }
            )
    return rows


def test_archive_months_cover_predecessor_and_may_october() -> None:
    months = archive_months_for_calendar(2017, 2025)
    assert months[0] == (2017, 4)
    assert months[-1] == (2025, 10)
    assert len(months) == 63


def test_next_origin_is_strictly_after_nominal_release() -> None:
    calendar = pd.DataFrame(
        {"forecast_origin_timestamp": ["2017-05-12T23:59:59-05:00", "2017-05-19T23:59:59-05:00"]}
    )
    assert next_phase2_origin(pd.Timestamp("2017-05-12"), calendar) == pd.Timestamp(
        "2017-05-19T23:59:59-05:00"
    )


def test_parse_corn_vintage_is_same_market_year_and_compact(tmp_path: Path) -> None:
    path = _archive(tmp_path / "archive.zip", _rows(2017))
    metadata = inspect_archive(path)
    values = parse_corn_vintage(path, crop_year=2017)
    assert metadata.member == "psd_grains_pulses.csv"
    assert metadata.sha256
    assert values["psd_six_geography_production_1000mt"] == 2100
    assert values["psd_six_geography_ending_stocks_1000mt"] == 210
    assert values["psd_six_geography_stocks_to_use"] == pytest.approx(210 / 1680)
    assert values["psd_us_production_1000mt"] == 100
    assert values["psd_brazil_ty_exports_1000mt"] == 15
    assert len(values) <= 16


def test_schema_mismatch_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("psd_grains_pulses.csv", "Commodity_Description,Value\nCorn,1\n")
    with pytest.raises(PsdArchiveError, match="missing required columns"):
        inspect_archive(path)


def test_predecessor_uses_latest_market_year_without_future_backfill(tmp_path: Path) -> None:
    path = _archive(tmp_path / "april.zip", _rows(2016, 3))
    values = parse_corn_vintage(path, crop_year=2017)
    assert values["value_market_year"] == 2016
    assert values["psd_us_production_1000mt"] == 300


def test_panel_carries_only_latest_available_prior_vintage(tmp_path: Path) -> None:
    root = tmp_path / "archives"
    _archive(root / "2017-04" / "psd_grains_pulses_csv.zip", _rows(2017, 1))
    _archive(root / "2017-05" / "psd_grains_pulses_csv.zip", _rows(2017, 2))
    calendar = pd.DataFrame(
        {
            "crop_year": [2017, 2017, 2017],
            "week_id": ["a", "b", "c"],
            "forecast_origin_timestamp": [
                "2017-05-05T23:59:59-05:00",
                "2017-05-19T23:59:59-05:00",
                "2017-06-02T23:59:59-05:00",
            ],
        }
    )
    panel, vintages = build_historical_psd_features(calendar, root, months=[(2017, 4), (2017, 5)])
    assert list(panel["report_vintage"]) == ["USDA_FAS_PSD_2017_04"] * 2 + ["USDA_FAS_PSD_2017_05"]
    assert list(panel["psd_us_production_1000mt"]) == [100, 100, 200]
    assert (
        pd.to_datetime(panel["availability_timestamp"], utc=True)
        <= pd.to_datetime(panel["forecast_origin_timestamp"], utc=True)
    ).all()
    assert set(vintages["source_hash"])
