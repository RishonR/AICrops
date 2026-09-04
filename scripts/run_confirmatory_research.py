"""Authoritative entry point for AICrops confirmatory research.

The runner intentionally performs a preflight before loading any panel outcomes.
Absent Phase 2/3/4 provenance is a hard blocker; Yahoo and historical proxy inputs
are never substituted.  A later data-complete invocation will use this same contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from aicrops.confirmatory import (
    ConfirmatoryContract,
    ConfirmatoryError,
    require_confirmatory_authorities,
)

ROOT = Path(__file__).resolve().parents[1]


def _path(document: dict[str, Any], name: str) -> Path:
    value = document["inputs"].get(name)
    if not isinstance(value, str) or not value:
        raise ConfirmatoryError(f"confirmatory configuration requires inputs.{name}")
    return (ROOT / value).resolve()


def preflight(config_path: Path) -> dict[str, Any]:
    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfirmatoryError("confirmatory configuration is unreadable") from error
    if not isinstance(document, dict) or document.get("schema") != "aicrops-confirmatory-config-v1":
        raise ConfirmatoryError("invalid confirmatory configuration schema")
    if document.get("target", {}).get("identity") != "individual_december_contracts":
        raise ConfirmatoryError("confirmatory target must retain individual December identity")
    if document.get("evaluation", {}).get("final_terminal_holdout") != [2025]:
        raise ConfirmatoryError("confirmatory final holdout must be 2025 only")
    if document.get("statistics", {}).get("primary_metric") != "MAE":
        raise ConfirmatoryError("confirmatory primary metric must be MAE")
    contract = ConfirmatoryContract(
        protocol_bundle_sha256=(ROOT / "artifacts/protocol_freeze/amendment.sha256")
        .read_text(encoding="ascii")
        .split()[0],
        target_artifact=(ROOT / document["target"]["authority"]).resolve(),
        market_controls_artifact=_path(document, "market_controls"),
        usda_controls_artifact=_path(document, "usda_controls"),
        satellite_artifact=_path(document, "satellite_features"),
        crop_mask_authority=_path(document, "crop_mask_authority"),
        geography_manifest=_path(document, "geography_manifest"),
        aggregation_contract=_path(document, "global_aggregation_contract"),
    )
    return {
        "status": "PREFLIGHT_PASS",
        "input_sha256": require_confirmatory_authorities(contract),
        "protocol_bundle_sha256": contract.protocol_bundle_sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config/confirmatory_research.yaml")
    parser.add_argument("--preflight-only", action="store_true", default=True)
    args = parser.parse_args()
    # No final execution is wired until preflight authorities have all been sealed.
    result = preflight(args.config.resolve())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
