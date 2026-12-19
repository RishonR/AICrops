"""TDD coverage for safe local provider environment loading."""

from __future__ import annotations

from pathlib import Path

from aicrops.environment import load_provider_environment


def test_local_env_loads_only_allowlisted_provider_values(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NASS_API_KEY=local-key\nUNRELATED_SECRET=do-not-load\nAICROPS_WEATHER_PROVIDER=open_meteo\n",
        encoding="utf-8",
    )

    values = load_provider_environment(env_file, environment={})

    assert values == {"NASS_API_KEY": "local-key", "AICROPS_WEATHER_PROVIDER": "open_meteo"}


def test_explicit_environment_overrides_local_env_without_exposing_values(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("NASS_API_KEY=local-key\n", encoding="utf-8")

    values = load_provider_environment(env_file, environment={"NASS_API_KEY": "shell-key"})

    assert values["NASS_API_KEY"] == "shell-key"
