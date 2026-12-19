"""Offline tests for four-state geography, crop-mask policy, and non-hindsight weights."""

from __future__ import annotations

import pytest

from aicrops.geo import (
    CornMaskPolicy,
    GeographyError,
    GridSpec,
    build_fixture_coverage,
    production_weighted_mean,
    states,
)


def test_four_state_registry_has_stable_fips_and_configurable_grid() -> None:
    """The research scope has stable IDs and a reproducible 25-km fixture grid."""
    registry = states()
    assert tuple(state.name for state in registry) == ("Iowa", "Illinois", "Nebraska", "Minnesota")
    assert tuple(state.fips for state in registry) == ("19", "17", "31", "27")
    assert GridSpec(cell_size_km=25).cell_size_km == 25


def test_prior_year_mask_policy_rejects_same_year_hindsight() -> None:
    """Primary real-time mask policy rejects final same-year CDL masks."""
    policy = CornMaskPolicy.prior_year()
    assert policy.mask_year(observation_year=2024) == 2023
    with pytest.raises(GeographyError, match="prior-year"):
        policy.validate(mask_year=2024, observation_year=2024)


def test_fixture_coverage_and_weights_are_reproducible_without_final_production() -> None:
    """Coverage preserves all states and uses available prior-year weights."""
    coverage = build_fixture_coverage(GridSpec(cell_size_km=25), CornMaskPolicy.prior_year(), 2024)
    assert set(coverage["state"]) == {"Iowa", "Illinois", "Nebraska", "Minnesota"}
    assert (coverage["mask_year"] == 2023).all()
    result = production_weighted_mean(
        values={"Iowa": 1.0, "Illinois": 2.0, "Nebraska": 3.0, "Minnesota": 4.0},
        weights={"Iowa": 4.0, "Illinois": 3.0, "Nebraska": 2.0, "Minnesota": 1.0},
        weight_year=2023,
        observation_year=2024,
    )
    assert result == pytest.approx(2.0)
    with pytest.raises(GeographyError, match="prior to"):
        production_weighted_mean({"Iowa": 1.0}, {"Iowa": 1.0}, 2024, 2024)
