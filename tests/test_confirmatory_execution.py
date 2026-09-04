from __future__ import annotations

from pathlib import Path

from aicrops.confirmatory import run_confirmatory_toy


def test_toy_confirmatory_execution_seals_required_outputs(tmp_path: Path) -> None:
    result = run_confirmatory_toy(tmp_path / "synthetic-confirmatory")

    assert result["scientific_status"] == "SYNTHETIC_TEST_ONLY"
    assert result["final_partitions"] == ["development", "final"]
    assert result["models"] == ["M0", "M1", "M2", "M3"]
    assert result["holm_lags"] == [0, 1, 2, 4]
    for relative in (
        "tables/predictions.csv",
        "tables/primary_mae.csv",
        "tables/dm_holm.csv",
        "tables/delta_mae_interval.csv",
        "manifests/provenance.json",
        "manifests/artifact_inventory.json",
    ):
        assert (tmp_path / "synthetic-confirmatory" / relative).is_file()
