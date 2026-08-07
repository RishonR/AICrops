"""Frozen, side-effect-free configuration for publication research runs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import yaml


class ResearchConfigurationError(ValueError):
    """Raised when a research design is missing or scientifically invalid."""


@dataclass(frozen=True)
class ResearchStudyConfig:
    """Frozen temporal, geographic, and target-horizon scope."""

    seasons: tuple[int, ...]
    states: tuple[str, ...]
    cutoff_weekday: Literal["Friday"]
    horizons_trading_days: tuple[int, ...]


@dataclass(frozen=True)
class ResearchTargetConfig:
    """Explicit identity and limitations of the exploratory finance target."""

    provider: Literal["yahoo_finance_chart_exploratory"]
    symbol: Literal["ZC=F"]
    official_settlement: Literal[False]
    contract_identity: Literal["not_available_from_continuous_symbol"]
    availability_policy: Literal["exploratory_assumed_next_day"]


@dataclass(frozen=True)
class ResearchSatelliteConfig:
    """Bounded satellite acquisition and no-hindsight mask policy."""

    grid_km: tuple[int, ...]
    primary_mask_policy: Literal["prior_year"]
    sensitivity_mask_policy: Literal["training_history_frequency"]
    max_scenes_per_request: int
    max_export_bytes: int
    max_concurrent_tasks: int


@dataclass(frozen=True)
class ResearchEvaluationConfig:
    """Frozen final-test isolation and primary comparison settings."""

    final_test_seasons: tuple[int, ...]
    model_seeds: tuple[int, ...]
    primary_metric: Literal["rmse"]
    primary_comparison: Literal["conventional_vs_conventional_plus_indices"]


@dataclass(frozen=True)
class ResearchPathConfig:
    """Resolved local data and experiment roots."""

    data_root: Path
    experiment_root: Path


@dataclass(frozen=True)
class ResearchConfig:
    """Complete immutable design for one publication research program."""

    schema_version: int
    study: ResearchStudyConfig
    target: ResearchTargetConfig
    satellite: ResearchSatelliteConfig
    evaluation: ResearchEvaluationConfig
    paths: ResearchPathConfig
    source_path: Path
    identity_sha256: str
    resolved_document: Mapping[str, Any]


def load_research_config(path: str | Path) -> ResearchConfig:
    """Load, validate, resolve, and hash a publication research configuration."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise ResearchConfigurationError(f"research configuration does not exist: {source_path}")
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ResearchConfigurationError("research configuration contains invalid YAML") from error
    document = _mapping(raw, "configuration")
    if document.get("schema_version") != 1:
        raise ResearchConfigurationError("schema_version must be 1")

    study = _study(_mapping(_required(document, "study"), "study"))
    target = _target(_mapping(_required(document, "target"), "target"))
    satellite = _satellite(_mapping(_required(document, "satellite"), "satellite"))
    evaluation = _evaluation(
        _mapping(_required(document, "evaluation"), "evaluation"), study.seasons
    )
    path_data = _mapping(_required(document, "paths"), "paths")
    base = source_path.parent
    paths = ResearchPathConfig(
        data_root=_resolved_path(_required(path_data, "data_root"), base, "data_root"),
        experiment_root=_resolved_path(
            _required(path_data, "experiment_root"), base, "experiment_root"
        ),
    )
    resolved = json.loads(json.dumps(document))
    resolved["paths"] = {
        "data_root": str(paths.data_root),
        "experiment_root": str(paths.experiment_root),
    }
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ResearchConfig(
        schema_version=1,
        study=study,
        target=target,
        satellite=satellite,
        evaluation=evaluation,
        paths=paths,
        source_path=source_path,
        identity_sha256=sha256(canonical.encode("utf-8")).hexdigest(),
        resolved_document=resolved,
    )


def _study(data: Mapping[str, Any]) -> ResearchStudyConfig:
    seasons = _positive_unique_ints(_required(data, "seasons"), "study.seasons")
    expected_states = ("Iowa", "Illinois", "Nebraska", "Minnesota")
    if tuple(data.get("states", ())) != expected_states:
        raise ResearchConfigurationError("study.states must be the canonical four-state order")
    if data.get("cutoff_weekday") != "Friday":
        raise ResearchConfigurationError("study.cutoff_weekday must be Friday")
    horizons = _positive_unique_ints(
        _required(data, "horizons_trading_days"), "study.horizons_trading_days"
    )
    if horizons != (1, 3, 5, 10, 20):
        raise ResearchConfigurationError("study horizons must be exactly 1, 3, 5, 10, and 20")
    return ResearchStudyConfig(seasons, expected_states, "Friday", horizons)


def _target(data: Mapping[str, Any]) -> ResearchTargetConfig:
    if data.get("provider") != "yahoo_finance_chart_exploratory" or data.get("symbol") != "ZC=F":
        raise ResearchConfigurationError("target must identify the exploratory Yahoo ZC=F proxy")
    if data.get("official_settlement") is not False:
        raise ResearchConfigurationError("target cannot claim official settlement status")
    if data.get("contract_identity") != "not_available_from_continuous_symbol":
        raise ResearchConfigurationError("target contract identity must remain unavailable")
    if data.get("availability_policy") != "exploratory_assumed_next_day":
        raise ResearchConfigurationError("target availability policy must remain explicit")
    return ResearchTargetConfig(
        "yahoo_finance_chart_exploratory",
        "ZC=F",
        False,
        "not_available_from_continuous_symbol",
        "exploratory_assumed_next_day",
    )


def _satellite(data: Mapping[str, Any]) -> ResearchSatelliteConfig:
    grids = _positive_unique_ints(_required(data, "grid_km"), "satellite.grid_km")
    if grids != (20, 25):
        raise ResearchConfigurationError("satellite grid sizes must be 20 and 25 km")
    if data.get("primary_mask_policy") != "prior_year":
        raise ResearchConfigurationError("satellite primary mask policy must be prior_year")
    if data.get("sensitivity_mask_policy") != "training_history_frequency":
        raise ResearchConfigurationError("satellite sensitivity mask policy is invalid")
    limits = tuple(
        _positive_int(data.get(key), f"satellite.{key}")
        for key in ("max_scenes_per_request", "max_export_bytes", "max_concurrent_tasks")
    )
    return ResearchSatelliteConfig(
        grids, "prior_year", "training_history_frequency", *limits
    )


def _evaluation(data: Mapping[str, Any], seasons: tuple[int, ...]) -> ResearchEvaluationConfig:
    final = _positive_unique_ints(
        _required(data, "final_test_seasons"), "evaluation.final_test_seasons"
    )
    if any(season not in seasons for season in final):
        raise ResearchConfigurationError("final test seasons must belong to study seasons")
    seeds = _nonnegative_unique_ints(_required(data, "model_seeds"), "evaluation.model_seeds")
    if data.get("primary_metric") != "rmse":
        raise ResearchConfigurationError("evaluation primary metric must be rmse")
    comparison = data.get("primary_comparison")
    if comparison != "conventional_vs_conventional_plus_indices":
        raise ResearchConfigurationError("evaluation primary comparison is invalid")
    return ResearchEvaluationConfig(final, seeds, "rmse", comparison)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ResearchConfigurationError(f"{label} must be a mapping")
    return value


def _required(data: Mapping[str, Any], key: str) -> Any:
    if key not in data:
        raise ResearchConfigurationError(f"{key} is required")
    return data[key]


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ResearchConfigurationError(f"{label} must be a positive integer")
    return value


def _positive_unique_ints(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ResearchConfigurationError(f"{label} must be a non-empty list")
    items = tuple(_positive_int(item, label) for item in value)
    if len(set(items)) != len(items) or items != tuple(sorted(items)):
        raise ResearchConfigurationError(f"{label} must be unique and sorted")
    return items


def _nonnegative_unique_ints(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ResearchConfigurationError(f"{label} must be a non-empty list")
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in value):
        raise ResearchConfigurationError(f"{label} seed values must be non-negative integers")
    items = tuple(value)
    if len(set(items)) != len(items):
        raise ResearchConfigurationError(f"{label} must be unique")
    return items


def _resolved_path(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ResearchConfigurationError(f"{label} must be a non-empty path")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()
