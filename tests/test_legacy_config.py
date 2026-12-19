"""Regression tests for the compatibility configuration module."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def test_legacy_config_import_does_not_require_optional_torch_or_create_paths() -> None:
    """Legacy constants remain importable in the minimal core environment without side effects."""
    project_root = Path(__file__).resolve().parents[1]
    created_path = project_root / "data" / "side_effect_probe"
    if created_path.exists():
        created_path.rmdir()

    sys.modules.pop("legacy_config_under_test", None)
    spec = importlib.util.spec_from_file_location(
        "legacy_config_under_test", project_root / "config.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    assert module.DEVICE == "cpu"
    assert not created_path.exists()
