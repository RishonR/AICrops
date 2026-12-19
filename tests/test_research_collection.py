"""Tests for bounded multi-season source collection planning."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from aicrops.research_collection import CollectionPlan, plan_research_collection
from aicrops.research_config import load_research_config


def test_collection_plan_bounds_every_provider_request(tmp_path: Path) -> None:
    config_path = tmp_path / "research.yaml"
    config_path.write_text(
        Path("config/research_proxy.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = load_research_config(config_path)
    points = {
        "Iowa": (42.0, -93.5),
        "Illinois": (40.0, -89.0),
        "Nebraska": (41.5, -99.8),
        "Minnesota": (46.0, -94.0),
    }

    plan = plan_research_collection(config, points)

    assert isinstance(plan, CollectionPlan)
    assert {request.source for request in plan.finance} == {"finance"}
    assert all(request.end - request.start <= timedelta(days=366) for request in plan.finance)
    assert all(request.end - request.start <= timedelta(days=31) for request in plan.weather)
    assert all(request.parameters["state"] in points for request in plan.weather)
    assert all(len(release.candidate_release_dates) == 2 for release in plan.crop_progress)
    assert plan.seasons == tuple(range(2017, 2026))


def test_collection_plan_is_deterministic(tmp_path: Path) -> None:
    config_path = tmp_path / "research.yaml"
    config_path.write_text(
        Path("config/research_proxy.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = load_research_config(config_path)
    points = {state: (42.0, -93.5) for state in config.study.states}

    first = plan_research_collection(config, points)
    second = plan_research_collection(config, points)

    assert first == second
    assert first.identity_sha256 == second.identity_sha256
