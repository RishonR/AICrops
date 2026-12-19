"""Generate and seal Phase 1B settlement-remediation artifacts."""

from __future__ import annotations

from pathlib import Path

from aicrops.audit.phase1_remediation import generate, validate_outputs, write_manifest

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    generate(ROOT)
    preliminary = validate_outputs(ROOT, validate_manifest=False)
    output = ROOT / "artifacts/phase1_remediation/remediation_validation_output.txt"
    output.write_text("\n".join(preliminary) + "\n", encoding="utf-8")
    write_manifest(ROOT, preliminary)
    final = validate_outputs(ROOT)
    if final != preliminary:
        raise RuntimeError("validation changed after manifest sealing")
    print("\n".join(final))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
