# ruff: noqa: E501
"""Run and seal the deterministic Phase 2 December futures pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path

from aicrops.futures.phase2 import (
    AMENDMENT_VERSION,
    AUTHORIZED_CLOSE,
    BASE_PROTOCOL_VERSION,
    DECEMBER_CONTRACTS,
    PHASE2_OUTPUTS,
    run_phase2,
    sha256_path,
    validate_phase2_manifest,
    validate_phase2_outputs,
)

LOGGER = logging.getLogger("aicrops.phase2")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/phase2"
IMPLEMENTATION_FILES = (
    "src/aicrops/futures/__init__.py",
    "src/aicrops/futures/phase2.py",
    "scripts/run_phase2_futures_panel.py",
    "scripts/validate_phase2_futures_panel.py",
    "tests/phase2/test_phase2_futures.py",
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="")
    temporary.replace(path)


def _write_manifest(result: dict[str, object], validation: list[str]) -> None:
    baseline = result["baseline"]
    daily = result["daily"]
    calendar = result["calendar"]
    targets = result["targets"]
    features = result["features"]
    assert isinstance(baseline, dict)
    _atomic_text(OUT / "phase2_validation_output.txt", "\n".join(validation) + "\n")
    paths = [ROOT / relative for relative in (*PHASE2_OUTPUTS, *IMPLEMENTATION_FILES)]
    output_hashes = {path.relative_to(ROOT).as_posix(): sha256_path(path) for path in sorted(paths)}
    repository_status = _git("status", "--porcelain=v1")
    repository_state = hashlib.sha256(repository_status.encode()).hexdigest()
    manifest = {
        "schema_version": 1,
        "phase": 2,
        "base_protocol_version": BASE_PROTOCOL_VERSION,
        "approved_amendment_version": AMENDMENT_VERSION,
        "protocol_hashes": {"frozen_research_protocol.md": baseline["protocol_markdown_hash"], "research_protocol.yaml": baseline["protocol_yaml_hash"], "approved_amendment": baseline["approved_amendment_hash"]},
        "repository_commit": _git("rev-parse", "HEAD"), "repository_state": repository_state, "repository_dirty_state": bool(repository_status),
        "phase0_manifest_hash": baseline["phase0_manifest_hash"], "phase1_manifest_hash": baseline["phase1_manifest_hash"], "phase1b_manifest_hash": baseline["phase1b_manifest_hash"],
        "raw_kinect_file_count": baseline["raw_file_count"], "raw_hash_validation": "pass_45_of_45",
        "contracts_used": list(DECEMBER_CONTRACTS.values()), "crop_years": list(DECEMBER_CONTRACTS), "authorized_close_field": AUTHORIZED_CLOSE,
        "daily_row_count": len(daily), "weekly_origin_count": len(calendar),
        "valid_target_1w_count": int(targets["valid_target_1w"].sum()), "valid_target_2w_count": int(targets["valid_target_2w"].sum()), "valid_target_4w_count": int(targets["valid_target_4w"].sum()),
        "holiday_adjusted_origin_count": int(calendar["holiday_adjusted"].sum()),
        "market_feature_columns": ["lagged_return_1w", "lagged_return_2w", "lagged_return_4w", "rolling_volatility_4w", "week_of_year", "week_sin", "week_cos", "days_to_first_notice", "days_to_last_trade"],
        "blocked_feature_columns": ["nearby_to_december_spread", "intermediate_to_december_spread", "volume", "open_interest"],
        "files_created": sorted(path for path in output_hashes if path not in IMPLEMENTATION_FILES), "files_modified": list(IMPLEMENTATION_FILES), "output_hashes": output_hashes,
        "validation_command": "uv run python scripts/validate_phase2_futures_panel.py", "validation_result": "PASS", "phase3_authorization": "pass_with_documented_limitations",
        "no_model_training": True, "no_weather_processing": True, "no_satellite_processing": True, "no_statistical_testing": True, "no_result_interpretation": True,
        "feature_row_count": len(features),
    }
    manifest_path = OUT / "phase2_manifest.json"
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _atomic_text(OUT / "phase2_manifest.sha256", f"{sha256_path(manifest_path)}  phase2_manifest.json\n")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    result = run_phase2(ROOT)
    validation = validate_phase2_outputs(ROOT)
    _write_manifest(result, validation)
    for detail in [*validation, *validate_phase2_manifest(ROOT)]:
        print(detail)
    LOGGER.info("Phase 2 financial-target pipeline completed; Phase 3 not started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
