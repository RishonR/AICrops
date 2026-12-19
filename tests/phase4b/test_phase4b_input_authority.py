"""Regression for future CDL silently inherited from the Iowa 2020 probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aicrops.phase4b_input_authority import (
    IOWA_PROBE_CDL_SHA256,
    is_superseded_iowa_result,
    resolve_boundary,
    resolve_cdl,
    verify_support_reference,
)
from aicrops.phase4b_state import SHARED_CDL_ROOT, StateYearContext


@pytest.mark.parametrize(
    ("state", "year", "window"),
    [
        ("Iowa", 2017, "2017_20170703"),
        ("Iowa", 2017, "2017_20170710"),
        ("Iowa", 2017, "2017_20170717"),
        ("Iowa", 2018, "2018_20180416"),
        ("Iowa", 2021, "2021_20210419"),
        ("Illinois", 2018, "2018_20180917"),
    ],
)
def test_generalized_windows_cannot_inherit_2019_cdl(
    state: str, year: int, window: str, tmp_path: Path
) -> None:
    context = cast(
        StateYearContext,
        SimpleNamespace(
            state=state,
            crop_year=year,
            cdl_year=year - 1,
            cdl_path=tmp_path / f"CDL_{year - 1}.tif",
        ),
    )
    assert int(window[:4]) == year
    assert resolve_cdl(context) == context.cdl_path
    with pytest.raises(ValueError, match="CDL input authority mismatch"):
        resolve_cdl(context, SHARED_CDL_ROOT / "2019_30m_cdls.tif")


def test_iowa_2020_preserves_adopted_source() -> None:
    context = cast(
        StateYearContext,
        SimpleNamespace(
            state="Iowa",
            crop_year=2020,
            cdl_year=2019,
            cdl_path=Path("CDL_2019_19.tif"),
        ),
    )
    assert resolve_cdl(context) == SHARED_CDL_ROOT / "2019_30m_cdls.tif"


def test_wrong_crop_specific_boundary_fails_before_raster_processing(tmp_path: Path) -> None:
    cdl = tmp_path / "CDL_2016_19.tif"
    cdl.write_bytes(b"prior-year source")
    reference = tmp_path / "boundary.json"
    reference.write_text(
        json.dumps(
            {
                "reference_scope": "crop_support_region_boundary_pixels",
                "support_raster_sha256": hashlib.sha256(b"future 2019 source").hexdigest(),
            }
        )
    )
    with pytest.raises(ValueError, match="Boundary input authority mismatch"):
        verify_support_reference(cdl, reference)


def test_matching_crop_specific_boundary_passes(tmp_path: Path) -> None:
    cdl = tmp_path / "CDL_2016_19.tif"
    cdl.write_bytes(b"prior-year source")
    digest = hashlib.sha256(cdl.read_bytes()).hexdigest()
    reference = tmp_path / "boundary.json"
    reference.write_text(
        json.dumps(
            {
                "reference_scope": "crop_support_region_boundary_pixels",
                "support_raster_sha256": digest,
            }
        )
    )
    assert verify_support_reference(cdl, reference) == digest


def test_corrected_year_requires_its_own_boundary_reference() -> None:
    context = cast(
        StateYearContext,
        SimpleNamespace(
            state="Iowa",
            crop_year=2017,
            cdl_year=2016,
            boundary_reference=Path("frozen/iowa_epsg5070_boundary_weights.json"),
        ),
    )
    assert resolve_boundary(context) == Path("frozen/iowa_epsg5070_boundary_weights_cdl_2016.json")


def test_wrong_year_pass_cannot_be_reused_as_valid_week(tmp_path: Path) -> None:
    from scripts.run_phase4b_state_year import _valid_week

    payload = {
        "status": "PASS",
        "mismatch_count": 0,
        "authority_key": "Iowa|2017_20170703",
        "cdl_sha256": IOWA_PROBE_CDL_SHA256,
        "candidate_weekly_row": {"crop_year": 2017, "crop_support_year": 2016},
    }
    path = tmp_path / "week.json"
    path.write_text(json.dumps(payload))
    assert is_superseded_iowa_result(payload)
    assert not _valid_week(path, "Iowa|2017_20170703")
    payload["cdl_sha256"] = "f3cbed030c76b6208833609e70f3122fbab21fcaaaee0461f72bcc6dad40c15a"
    path.write_text(json.dumps(payload))
    assert _valid_week(path, "Iowa|2017_20170703")


def test_wrong_year_pass_cannot_be_reused_from_unit_checkpoint(tmp_path: Path) -> None:
    from aicrops.phase4b_production import ProductionUnit, checkpoint_valid

    weekly = tmp_path / "weekly.json"
    weekly.write_text(
        json.dumps(
            {
                "authority_key": "Iowa|2018_20180416",
                "cdl_sha256": IOWA_PROBE_CDL_SHA256,
            }
        )
    )
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "status": "PASS",
                "unit_key": "iowa_2018",
                "expected_windows": 1,
                "completed_windows": 1,
                "outputs": [
                    {"path": str(weekly), "sha256": hashlib.sha256(weekly.read_bytes()).hexdigest()}
                ],
            }
        )
    )
    assert not checkpoint_valid(checkpoint, ProductionUnit("Iowa", 2018))


def test_adopted_2020_output_is_not_invalidated() -> None:
    assert not is_superseded_iowa_result(
        {
            "authority_key": "Iowa|2020_20200413",
            "cdl_sha256": IOWA_PROBE_CDL_SHA256,
        }
    )
