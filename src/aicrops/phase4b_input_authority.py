"""Fail closed when a generalized window inherits the Iowa 2020 probe inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from aicrops.phase4b_state import SHARED_CDL_ROOT, StateYearContext

IOWA_PROBE_CDL_SHA256 = "44b4f565cf43474254f25f60d5b57979bcf2a3cafcc49d2c4254795868ec1997"


def is_superseded_iowa_result(payload: dict[str, Any]) -> bool:
    """Identify the proven wrong-year input, including historical PASS outputs."""
    key = str(payload.get("authority_key", ""))
    return (
        key.startswith("Iowa|")
        and not key.startswith("Iowa|2020_")
        and payload.get("cdl_sha256") == IOWA_PROBE_CDL_SHA256
    )


def resolve_cdl(context: StateYearContext, override: Path | None = None) -> Path:
    """Use prior-year state CDL; retain the adopted national 2019 Iowa-2020 input."""
    expected = context.cdl_path
    if context.state == "Iowa" and context.crop_year == 2020:
        expected = SHARED_CDL_ROOT / "2019_30m_cdls.tif"
    if override is not None and override.resolve() != expected.resolve():
        raise ValueError(
            f"CDL input authority mismatch for {context.state}|{context.crop_year}: "
            f"expected prior-year {context.cdl_year} source {expected}, got {override}"
        )
    return expected


def resolve_boundary(context: StateYearContext, override: Path | None = None) -> Path:
    """Select the crop-specific Iowa reference without altering its weight method."""
    if override is not None:
        return override
    if context.state == "Iowa" and context.crop_year != 2020:
        return context.boundary_reference.with_name(
            f"iowa_epsg5070_boundary_weights_cdl_{context.cdl_year}.json"
        )
    return context.boundary_reference


def verify_support_reference(cdl_path: Path, boundary_path: Path) -> str:
    """Reject a crop-specific sparse reference bound to a different support raster.

    A reference covering only 2019 corn boundary cells cannot authorize a 2016
    mask, even when both use the same state geometry and analysis grid. This
    check runs before any HLS localization or temporary workspace mutation.
    """
    with cdl_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    reference = json.loads(boundary_path.read_text(encoding="utf-8"))
    if reference.get("reference_scope") == "crop_support_region_boundary_pixels":
        expected = reference.get("support_raster_sha256")
        if expected != digest:
            raise ValueError(
                "Boundary input authority mismatch: the adopted sparse reference "
                f"is bound to support SHA256 {expected}, but prior-year CDL is {digest}. "
                "Obtain a reference covering this support under the adopted methodology; "
                "do not substitute local sensitivity weights."
            )
    return digest
