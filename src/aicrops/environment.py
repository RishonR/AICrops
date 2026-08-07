"""Safe, allowlisted local provider-environment loading."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

_PROVIDER_KEYS = frozenset(
    {
        "AICROPS_EE_PROJECT",
        "AICROPS_FINANCE_PROVIDER",
        "AICROPS_OPEN_METEO_BASE_URL",
        "AICROPS_WEATHER_PROVIDER",
        "FINANCE_DATA_API_KEY",
        "FRED_API_KEY",
        "NASS_API_KEY",
        "NOAA_API_TOKEN",
        "USDA_MARS_API_KEY",
    }
)


def load_provider_environment(
    env_file: Path = Path(".env"), environment: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Load only allowlisted provider values, preferring explicit process environment values.

    The function does not log, mutate ``os.environ``, execute file contents, or
    expose values in error messages. Missing files and unrecognized entries are
    intentionally ignored.
    """
    process_environment = os.environ if environment is None else environment
    file_values = _parse_allowlisted_env_file(env_file)
    values: dict[str, str] = {}
    for key in _PROVIDER_KEYS:
        explicit = process_environment.get(key, "").strip()
        local = file_values.get(key, "")
        if explicit:
            values[key] = explicit
        elif local:
            values[key] = local
    return values


def _parse_allowlisted_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines without shell expansion or side effects."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        if key not in _PROVIDER_KEYS:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            values[key] = value
    return values
