"""Fail-closed verifier for the AICrops pre-analysis protocol-freeze package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:  # Support both `python scripts/...` and package import in tests.
    from scripts.seal_protocol_amendment import PATHS as AMENDMENT_PATHS
except ModuleNotFoundError:  # pragma: no cover - direct-script path
    from seal_protocol_amendment import PATHS as AMENDMENT_PATHS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "protocol_freeze"
DOCS = ROOT / "docs"
COMPONENTS = (
    "global_scope_rule.json",
    "global_crop_mask_availability_ledger.json",
    "feature_contract.json",
    "model_contract.json",
    "evaluation_contract.json",
    "statistics_contract.json",
    "reporting_contract.json",
    "prithvi_contract.json",
    "timeline.json",
    "reconciliation.json",
)
DOC_NAMES = ("RESEARCH_PROTOCOL_FREEZE.md", "PROJECT_TIMELINE.md", "PROTOCOL_CHANGE_POLICY.md")
EXECUTABLE_FREEZE_FILES = (
    ROOT / "scripts" / "build_protocol_freeze.py",
    ROOT / "scripts" / "validate_protocol_freeze.py",
    ROOT / "tests" / "test_protocol_freeze.py",
)


class ProtocolFreezeError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def bundle_digest() -> str:
    entries: list[dict[str, Any]] = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {
            "protocol.sha256",
            "freeze_inventory.json",
            "amendment.sha256",
            "amendment_inventory.json",
            "protocol_amendment_v2.1.0.json",
            "global_aggregation_contract.json",
        }:
            entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
    for path in sorted(DOCS / name for name in DOC_NAMES):
        entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
    for path in EXECUTABLE_FREEZE_FILES:
        require(path.is_file(), f"missing sealed protocol executable {path.relative_to(ROOT)}")
        entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
    return hashlib.sha256(canonical_bytes(entries)).hexdigest()


def read_json(name: str) -> dict[str, Any]:
    try:
        return json.loads((OUT / name).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProtocolFreezeError(f"invalid JSON artifact {name}: {error}") from error


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolFreezeError(message)


def validate() -> dict[str, Any]:
    protocol = read_json("protocol.json")
    components = {name: read_json(name) for name in COMPONENTS}
    for name, expected in protocol["components"].items():
        require(name in components, f"protocol references unknown component {name}")
        require(sha256(OUT / name) == expected, f"component hash drift: {name}")

    expected_bundle = (OUT / "protocol.sha256").read_text(encoding="ascii").split()[0]
    actual_bundle = bundle_digest()
    require(actual_bundle == expected_bundle, "top-level protocol bundle hash does not reproduce")
    inventory = read_json("freeze_inventory.json")
    require(inventory["top_level_sha256"] == expected_bundle, "inventory top-level hash drift")

    evaluation = components["evaluation_contract.json"]
    statistics = components["statistics_contract.json"]
    features = components["feature_contract.json"]
    models = components["model_contract.json"]
    prithvi = components["prithvi_contract.json"]
    scope = components["global_scope_rule.json"]
    masks = components["global_crop_mask_availability_ledger.json"]

    require(evaluation["split"]["final_terminal_holdout"] == [2025], "2025 is not the sole final terminal holdout")
    require(evaluation["split"]["development_oos"] == [2021, 2022, 2023, 2024], "development OOS years drift")
    require("random_train_test_split" in evaluation["prohibited"], "random final split is not prohibited")
    require("final_outcomes_in_development_input" in evaluation["prohibited"], "development final-outcome protection missing")
    require(features["handcrafted_satellite"]["lags_weeks"] == [0, 1, 2, 4], "satellite lag family must be exactly 0/1/2/4")
    require(statistics["lag_family_weeks"] == [0, 1, 2, 4], "statistical lag family must be exactly 0/1/2/4")
    require(statistics["primary_metric"] == "MAE", "primary metric is not MAE")
    require(statistics["primary_test"]["name"] == "Diebold-Mariano", "DM is not primary paired test")
    require(statistics["primary_test"]["loss"] == "absolute_error", "DM loss is not absolute error")
    require(statistics["alpha"] == 0.05, "alpha is not 0.05")
    require(statistics["multiple_comparison"]["method"] == "Holm", "Holm correction is absent")
    require(statistics["multiple_comparison"]["family"] == "the four pre-specified satellite lags", "Holm family drift")
    require(statistics["confidence_interval"]["level"] == 0.95, "95% paired interval missing")
    require("non-circular" in statistics["confidence_interval"]["method"], "interval is not non-circular temporal/block")
    require("first-release" in features["usda_controls"]["vintage_rule"], "USDA first-release rule missing")
    require("availability_time <= forecast-origin cutoff" in features["usda_controls"]["vintage_rule"], "USDA PIT rule missing")
    require("outer-training" in features["handcrafted_satellite"]["anomaly"], "anomaly rule is not fold safe")
    require("no full-sample climatology" in features["handcrafted_satellite"]["anomaly"], "anomaly full-sample prohibition missing")
    require("No future imagery" in features["handcrafted_satellite"]["missingness"], "future imagery fill is not prohibited")

    model_spec = models["models"]
    for family in ("M0", "M1", "M2"):
        require("satellite" not in json.dumps(model_spec[family]).lower(), f"{family} can contain satellite variables")
    require(model_spec["M3"]["features"].startswith("M2 plus"), "M3 does not explicitly include matched M2 controls")
    require("M0/M1/M2 must reject any satellite variable" in models["nested_feature_family_rule"], "non-satellite guard absent")
    require("M2 versus M3" in prithvi["role"], "Prithvi primary/non-blocking status missing")
    require(prithvi["model"]["embedding_width"] == 192, "Prithvi width is not 192")
    require("element-wise mean" in prithvi["aggregation"], "Prithvi mean aggregation missing")
    require(prithvi["sites"]["candidates_per_macrostratum"] == [24, 32, 48], "Prithvi candidate site counts drift")
    require(">= 0.99" in prithvi["sites"]["stability_rule"] and "<= 0.05" in prithvi["sites"]["stability_rule"], "Prithvi stability threshold drift")
    require("futures_targets" in prithvi["sites"]["prohibited_inputs"], "Prithvi pilot target-blind restriction missing")

    require(scope["target_blind"] is True, "global scope is not target blind")
    require(scope["coverage_threshold"] == 0.90, "global minimum coverage is not 90%")
    require(scope["cumulative_production_coverage"] >= 0.90, "selected country universe is below 90% production")
    require(scope["country_count"] == len(scope["countries_selected"]), "country count mismatch")
    require("futures_returns" in scope["forbidden_inputs"], "global ranking can access futures returns")
    require("national land area" in scope["selection_rule"]["cost_interpretation"], "cost rule does not explicitly reject national land area")
    require(masks["same_year_backfill_prohibited"] is True and masks["status"] == "FROZEN_FAIL_CLOSED", "global mask ledger is not fail closed")
    require(any(record["mask_status"].startswith("BLOCKED") for record in masks["records"]), "foreign mask uncertainty was silently treated as eligible")

    # Freeze artifacts cannot contain result tables or real predictive output paths.
    forbidden_artifact_tokens = ("oos_predictions.csv", "main_performance.csv", "incremental_M2_to_M3.csv", "final_result_value")
    scanned = "\n".join(path.read_text(encoding="utf-8") for path in OUT.rglob("*.json"))
    require(not any(token in scanned for token in forbidden_artifact_tokens), "protocol artifact includes final predictive result material")
    require(protocol["statement"] == "Final predictive results were not used to choose the frozen scientific protocol.", "required final-results declaration drift")
    timeline = (DOCS / "PROJECT_TIMELINE.md").read_text(encoding="utf-8")
    require("Hard deadline" in timeline and "Current ETA" in timeline and "2026-09-30" in timeline and "2026-09-25" in timeline, "timeline lacks hard dates or dynamic ETA columns")

    amendment = read_json("protocol_amendment_v2.1.0.json")
    aggregation = read_json("global_aggregation_contract.json")
    require(amendment["affected_final_outcomes_consulted"] is False, "amendment consulted final outcomes")
    require(amendment["predecessor"]["commit"] == "336bac2caf10b4c61ef4c0608e15d247c991d2eb", "amendment predecessor drift")
    require(aggregation["country_weight_authority"]["years"] == [2012, 2013, 2014, 2015, 2016], "global weights are not frozen 2012-2016 authority")
    require(aggregation["country_weight_authority"]["outcome_independent"] is True, "global weights are outcome dependent")
    require(aggregation["coverage_gate"]["minimum_selected_universe_coverage_fraction"] == 0.9, "global coverage gate drift")
    inventory = read_json("amendment_inventory.json")
    amendment_entries = inventory.get("entries")
    require(isinstance(amendment_entries, list), "amendment inventory is invalid")
    expected_entries = []
    for relative in AMENDMENT_PATHS:
        path = ROOT / relative
        require(path.is_file(), f"amendment input missing: {relative}")
        expected_entries.append({"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size})
    require(amendment_entries == expected_entries, "amendment inventory does not exactly bind executable chain")
    amendment_digest = hashlib.sha256(canonical_bytes(expected_entries)).hexdigest()
    require(inventory.get("top_level_sha256") == amendment_digest, "amendment inventory hash drift")
    require((OUT / "amendment.sha256").read_text(encoding="ascii").split()[0] == amendment_digest, "amendment top-level hash drift")

    return {"status": "PASS", "top_level_sha256": actual_bundle, "amendment_sha256": amendment_digest, "country_count": scope["country_count"], "coverage": scope["cumulative_production_coverage"], "checks": 31}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = validate()
    print(json.dumps(result, sort_keys=True) if args.json else f"PASS: {result}")


if __name__ == "__main__":
    main()
