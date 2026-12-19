"""CLI coverage for the fixture-only sample pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_fixture_sample_module_cli_writes_requested_run_directory(tmp_path: Path) -> None:
    """The documented module command runs the bounded sample without a network service."""
    output = tmp_path / "cli-run"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "aicrops.sample_pipeline",
            "--config",
            "config/sample.yaml",
            "--fixtures",
            "tests/fixtures/sources",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert (output / "manifest.json").is_file()
    assert "fixture_smoke_test_not_scientific" in completed.stdout
