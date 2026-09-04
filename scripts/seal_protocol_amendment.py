"""Seal the append-only protocol v2.1.0 executable-alignment amendment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "protocol_freeze"
PATHS = (
    "artifacts/protocol_freeze/protocol_amendment_v2.1.0.json",
    "artifacts/protocol_freeze/global_aggregation_contract.json",
    "config/confirmatory_research.yaml",
    "scripts/run_confirmatory_research.py",
    "src/aicrops/confirmatory.py",
    "scripts/seal_protocol_amendment.py",
    "scripts/validate_protocol_freeze.py",
    "tests/test_confirmatory_conformance.py",
    "docs/RESEARCH_PROTOCOL_FREEZE.md",
    "docs/PROTOCOL_CHANGE_POLICY.md",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal() -> str:
    entries = []
    for relative in PATHS:
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"amendment input missing: {relative}")
        entries.append({"path": relative, "sha256": digest(path), "bytes": path.stat().st_size})
    canonical = (json.dumps(entries, sort_keys=True, indent=2) + "\n").encode("utf-8")
    total = hashlib.sha256(canonical).hexdigest()
    (OUT / "amendment_inventory.json").write_text(
        json.dumps(
            {
                "schema": "aicrops-protocol-amendment-inventory-v1",
                "top_level_sha256": total,
                "entries": entries,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (OUT / "amendment.sha256").write_text(
        f"{total}  PROTOCOL_V2.1.0_AMENDMENT_1\n", encoding="ascii", newline="\n"
    )
    return total


if __name__ == "__main__":
    print(seal())
