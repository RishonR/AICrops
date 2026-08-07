"""Fail-closed validator for Phase 1B remediation artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

from aicrops.audit.phase1_remediation import RemediationError, validate_outputs

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    try:
        details = validate_outputs(ROOT)
    except (RemediationError, KeyError, ValueError, OSError) as exc:
        print(f"ERROR={exc}", file=sys.stderr)
        print("PHASE1_REMEDIATION_VALIDATION=FAIL", file=sys.stderr)
        return 1
    print("\n".join(details))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
