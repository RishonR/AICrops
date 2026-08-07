"""Four-state geography, mask-policy, and weighting contracts.

Fixture coverage is non-geospatial until validated boundary/CDL adapters exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd


class GeographyError(ValueError):
    """Raised when geographic scope, mask timing, or weighting violates policy."""


@dataclass(frozen=True)
class State:
    """Stable study-state identity independent of boundary providers."""

    name: str
    fips: str


_STATES = (
    State("Iowa", "19"),
    State("Illinois", "17"),
    State("Nebraska", "31"),
    State("Minnesota", "27"),
)


def states() -> tuple[State, ...]:
    """Return the immutable four-state study scope in configured order."""
    return _STATES


@dataclass(frozen=True)
class GridSpec:
    """Candidate equal-area grid spacing."""

    cell_size_km: int

    def __post_init__(self) -> None:
        if self.cell_size_km not in {20, 25}:
            raise GeographyError("cell_size_km must be either 20 or 25.")


class MaskPolicyName(StrEnum):
    """Annual mask availability policies."""

    PRIOR_YEAR = "prior_year"
    RETROSPECTIVE_SAME_YEAR = "retrospective_same_year"


@dataclass(frozen=True)
class CornMaskPolicy:
    """Explicit annual corn-mask availability policy."""

    name: MaskPolicyName

    @classmethod
    def prior_year(cls) -> CornMaskPolicy:
        """Return the primary real-time-safe policy."""
        return cls(MaskPolicyName.PRIOR_YEAR)

    def mask_year(self, observation_year: int) -> int:
        """Return the annual mask year allowed under this policy."""
        return observation_year - 1 if self.name is MaskPolicyName.PRIOR_YEAR else observation_year

    def validate(self, mask_year: int, observation_year: int) -> None:
        """Reject an annual mask year that violates availability policy."""
        expected = self.mask_year(observation_year)
        if mask_year != expected:
            raise GeographyError(
                f"{self.name.value} policy requires prior-year mask {expected}; got {mask_year}."
            )


def build_fixture_coverage(
    spec: GridSpec, policy: CornMaskPolicy, observation_year: int
) -> pd.DataFrame:
    """Return deterministic one-cell-per-state fixture coverage for tests only."""
    mask_year = policy.mask_year(observation_year)
    rows = [
        {
            "state": item.name,
            "state_fips": item.fips,
            "grid_id": f"{item.fips}-000",
            "cell_size_km": spec.cell_size_km,
            "mask_year": mask_year,
            "corn_coverage_fraction": 0.5,
        }
        for item in states()
    ]
    return pd.DataFrame(rows)


def production_weighted_mean(
    values: Mapping[str, float],
    weights: Mapping[str, float],
    weight_year: int,
    observation_year: int,
) -> float:
    """Aggregate only with weights available before the observation year."""
    if weight_year >= observation_year:
        raise GeographyError(
            "Weight year must be prior to the observation year to avoid hindsight."
        )
    missing = set(values).difference(weights)
    if missing:
        raise GeographyError(f"Missing weights for states: {sorted(missing)}")
    total_weight = sum(weights[state] for state in values)
    if total_weight <= 0:
        raise GeographyError("Weights must sum to a positive value.")
    return sum(values[state] * weights[state] for state in values) / total_weight
