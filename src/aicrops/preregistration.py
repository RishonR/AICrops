"""Immutable preregistration artifacts for confirmatory research runs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, cast


class PreregistrationError(RuntimeError):
    """Raised when preregistration creation or verification fails."""


_REQUIRED_QUESTIONS = {
    "satellite_incremental_value",
    "stable_predictive_patterns",
    "forecast_horizon_curve",
}


def create_preregistration(
    path: Path,
    config_identity_sha256: str,
    research_design: Mapping[str, Any],
) -> str:
    """Create one non-overwriting preregistration bound to a frozen config hash."""
    _validate_sha256(config_identity_sha256, "config identity")
    design = _validated_design(research_design)
    body = {
        "schema_version": 1,
        "config_identity_sha256": config_identity_sha256,
        "research_design": design,
    }
    identity = _identity(body)
    document = {**body, "preregistration_sha256": identity}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError as error:
        raise PreregistrationError(f"preregistration already exists: {path}") from error
    return identity


def verify_preregistration(path: Path, config_identity_sha256: str) -> str:
    """Verify preregistration content and its binding to the requested configuration."""
    _validate_sha256(config_identity_sha256, "config identity")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PreregistrationError("preregistration is missing or invalid") from error
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise PreregistrationError("preregistration schema is invalid")
    if document.get("config_identity_sha256") != config_identity_sha256:
        raise PreregistrationError("preregistration config identity does not match")
    design = _validated_design(document.get("research_design"))
    body = {
        "schema_version": 1,
        "config_identity_sha256": config_identity_sha256,
        "research_design": design,
    }
    expected = _identity(body)
    if document.get("preregistration_sha256") != expected:
        raise PreregistrationError("preregistration checksum does not match")
    return expected


def _validated_design(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PreregistrationError("research design must be a mapping")
    design = dict(value)
    questions = design.get("questions")
    if not isinstance(questions, list) or set(questions) != _REQUIRED_QUESTIONS:
        raise PreregistrationError("research design must contain the three core questions")
    if design.get("primary_comparison") != "conventional_vs_conventional_plus_indices":
        raise PreregistrationError("research design primary comparison is invalid")
    if design.get("primary_metric") != "rmse":
        raise PreregistrationError("research design primary metric is invalid")
    if design.get("horizons_trading_days") != [1, 3, 5, 10, 20]:
        raise PreregistrationError("research design horizons are invalid")
    if design.get("final_test_seasons") != [2024, 2025]:
        raise PreregistrationError("research design final test seasons are invalid")
    if design.get("results_opened") is not False:
        raise PreregistrationError("preregistration requires unopened final results")
    return cast(
        dict[str, Any],
        json.loads(json.dumps(design, sort_keys=True, allow_nan=False)),
    )


def _identity(document: Mapping[str, Any]) -> str:
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _validate_sha256(value: str, label: str) -> None:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise PreregistrationError(f"{label} must be a SHA-256 identity")
