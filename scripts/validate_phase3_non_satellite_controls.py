"""Fail-closed Phase 3 non-satellite controls validator."""
# ruff: noqa: I001
from __future__ import annotations
import sys
from pathlib import Path
from aicrops.controls import Phase3Error, validate_phase3
ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    try:
        details = validate_phase3(ROOT)
    except (Phase3Error, KeyError, ValueError, OSError) as exc:
        print(f"PHASE3_NON_SATELLITE_CONTROLS_VALIDATION=FAIL: {exc}", file=sys.stderr)
        return 1
    for detail in details:
        print(detail)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
