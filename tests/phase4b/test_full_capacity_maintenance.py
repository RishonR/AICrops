"""A full active set must observe maintenance without waiting for a unit to exit."""

import pytest

from aicrops import phase4b_campaign as campaign
from aicrops.phase4b_production import ProductionUnit


@pytest.mark.parametrize("unit_count", [1, 2])
def test_full_capacity_requests_stop_before_polling_a_unit_to_completion(
    tmp_path, monkeypatch, unit_count
):
    units = tuple(ProductionUnit("Iowa", 2017 + index) for index in range(unit_count))
    launches = []
    stop_requests = []

    class Process:
        pid = 43210

        def __init__(self, *args, **kwargs):
            self.polls = 0

        def poll(self):
            self.polls += 1
            assert self.polls <= 10, "Maintenance was not observed with the launch slot full"
            return 0 if stop_requests else None

    def command(unit):
        launches.append(unit.key)
        return ["synthetic-command"]

    monkeypatch.setattr(campaign.subprocess, "Popen", Process)
    supervisor = campaign.Phase4BCampaignSupervisor(
        units=units,
        command_builder=command,
        run_dir=tmp_path / "campaign",
        unit_root=tmp_path / "units",
        max_concurrent_units=1,
        emergency_free_bytes=1,
        poll_seconds=0.001,
        launch_guard=lambda: not launches,
        maintenance_requester=lambda active: stop_requests.append(
            tuple(unit.key for unit in active)
        ),
    )
    monkeypatch.setattr(supervisor, "_checkpoint_valid", lambda unit: False)
    monkeypatch.setattr(
        supervisor, "_unit_status", lambda unit: {"status": "QUIESCED_AFTER_CURRENT"}
    )
    result = supervisor.run()
    assert result["status"] == "MAINTENANCE_ACTIVE"
    assert result["failures"] == {}
    assert launches == [units[0].key]
    assert stop_requests == [(units[0].key,)]
