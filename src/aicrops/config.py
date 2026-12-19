"""Typed, side-effect-free external configuration for AICrops."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


class ConfigurationError(ValueError):
    """Raised when a project configuration is missing or scientifically invalid."""


@dataclass(frozen=True)
class StudyConfig:
    """Immutable study scope and target horizon settings."""

    states: tuple[str, ...]
    start_year: int
    end_year: int
    observation_frequency: Literal["weekly"]
    forecast_horizons: tuple[int, ...]


@dataclass(frozen=True)
class PathConfig:
    """Resolved project artifact roots, without creating them on import."""

    data_root: Path
    experiment_root: Path


@dataclass(frozen=True)
class ProjectConfig:
    """Validated project configuration loaded from a YAML document."""

    run_mode: Literal["sample", "full"]
    study: StudyConfig
    paths: PathConfig
    source_path: Path


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{label} must be a mapping.")
    return value


def _required(mapping: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"{label}.{key} is required.")
    return mapping[key]


def _positive_ints(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(f"{label} must be a non-empty list of positive integers.")
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in value):
        raise ConfigurationError(f"{label} must contain only positive integers.")
    return tuple(value)


def _states(value: object) -> tuple[str, ...]:
    expected = ("Iowa", "Illinois", "Nebraska", "Minnesota")
    if not isinstance(value, list) or tuple(value) != expected:
        raise ConfigurationError(f"study.states must be exactly {list(expected)} in that order.")
    return expected


def _resolve_path(value: object, label: str, config_directory: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{label} must be a non-empty path string.")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (config_directory / path).resolve()


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML config without creating directories or contacting services."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {source_path}")

    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in {source_path}: {error}") from error

    document = _mapping(raw, "configuration")
    run_mode = document.get("run_mode", "full")
    if run_mode not in {"sample", "full"}:
        raise ConfigurationError("run_mode must be either 'sample' or 'full'.")

    study_data = _mapping(_required(document, "study", "configuration"), "study")
    start_year = _required(study_data, "start_year", "study")
    end_year = _required(study_data, "end_year", "study")
    if (
        not isinstance(start_year, int)
        or isinstance(start_year, bool)
        or not isinstance(end_year, int)
        or isinstance(end_year, bool)
        or start_year > end_year
    ):
        raise ConfigurationError("study.start_year and study.end_year must be ordered integers.")
    frequency = _required(study_data, "observation_frequency", "study")
    if frequency != "weekly":
        raise ConfigurationError("study.observation_frequency must be 'weekly'.")

    path_data = _mapping(document.get("paths", {}), "paths")
    config_directory = source_path.parent
    paths = PathConfig(
        data_root=_resolve_path(
            path_data.get("data_root", "../data"),
            "paths.data_root",
            config_directory,
        ),
        experiment_root=_resolve_path(
            path_data.get("experiment_root", "../experiments"),
            "paths.experiment_root",
            config_directory,
        ),
    )
    return ProjectConfig(
        run_mode=run_mode,
        study=StudyConfig(
            states=_states(_required(study_data, "states", "study")),
            start_year=start_year,
            end_year=end_year,
            observation_frequency=frequency,
            forecast_horizons=_positive_ints(
                _required(study_data, "forecast_horizons", "study"), "study.forecast_horizons"
            ),
        ),
        paths=paths,
        source_path=source_path,
    )
