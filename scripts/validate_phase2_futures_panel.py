"""Fail-closed validator for Phase 2 futures artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

from aicrops.futures import Phase2Error, validate_phase2_manifest, validate_phase2_outputs

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    try:
        details = [*validate_phase2_outputs(ROOT), *validate_phase2_manifest(ROOT)]
    except (Phase2Error, KeyError, ValueError, OSError) as exc:
        print(f"PHASE2_FUTURES_PANEL_VALIDATION=FAIL: {exc}", file=sys.stderr)
        return 1
    for detail in details:
        print(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
