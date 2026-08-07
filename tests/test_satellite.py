"""TDD coverage for bounded satellite-index preprocessing contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from aicrops.satellite import (
    SatelliteValidationError,
    compute_indices,
    weekly_composite,
)


def test_index_formulas_and_weekly_composite_are_deterministic() -> None:
    frame = pd.DataFrame(
        [{"scene_id": "s1", "date": "2024-06-03", "blue": 0.10, "green": 0.20,
          "red": 0.10, "nir": 0.50, "red_edge": 0.30, "swir": 0.20}]
    )
    indexed = compute_indices(frame)
    assert indexed.loc[0, "ndvi"] == pytest.approx((0.5 - 0.1) / 0.6)
    assert indexed.loc[0, "ndwi"] == pytest.approx((0.5 - 0.2) / 0.7)
    composite = weekly_composite(indexed)
    assert composite.loc[0, "scene_count"] == 1
    assert composite.loc[0, "ndvi"] == pytest.approx(indexed.loc[0, "ndvi"])


def test_duplicate_scene_ids_fail_loudly() -> None:
    frame = pd.DataFrame(
        [{"scene_id": "duplicate", "date": "2024-06-03", "red": 0.1, "nir": 0.5},
         {"scene_id": "duplicate", "date": "2024-06-03", "red": 0.1, "nir": 0.5}]
    )
    with pytest.raises(SatelliteValidationError, match="duplicate"):
        compute_indices(frame)


def test_missing_bands_and_future_normal_fail_loudly() -> None:
    with pytest.raises(SatelliteValidationError, match="bands"):
        compute_indices(pd.DataFrame([{"scene_id": "s1", "red": 0.1}]))
    from aicrops.satellite import fold_safe_anomaly
    with pytest.raises(SatelliteValidationError, match="future"):
        fold_safe_anomaly(0.5, 0.4, "2024-06-10", "2024-06-03")
