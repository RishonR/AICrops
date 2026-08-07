"""Build a human-oriented schema and row-count inventory from a sealed final run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

RUN = Path("experiments/final-exploratory-proxy-v8")
OUTPUT_JSON = Path("docs/FINAL_ARTIFACT_INVENTORY.json")
OUTPUT_CSV = Path("docs/FINAL_ARTIFACT_INVENTORY.csv")


def main() -> None:
    """Write enriched JSON and CSV inventories without modifying the sealed run."""
    manifest = json.loads(
        (RUN / "manifests" / "artifact_inventory.json").read_text(encoding="utf-8")
    )
    rows = [_describe_artifact(RUN, artifact) for artifact in manifest["artifacts"]]
    payload = {
        "run": RUN.as_posix(),
        "scientific_status": "exploratory_proxy_not_official_cme_settlement",
        "artifact_count": len(rows),
        "artifacts": rows,
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
    print(json.dumps({"artifacts": len(rows), "json": str(OUTPUT_JSON), "csv": str(OUTPUT_CSV)}))


def _describe_artifact(run: Path, artifact: dict[str, Any]) -> dict[str, Any]:
    relative = str(artifact["path"])
    path = run / relative
    row_count: int | None = None
    schema = ""
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        row_count = len(frame)
        schema = "|".join(str(column) for column in frame.columns)
    elif path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        schema = "|".join(sorted(value)) if isinstance(value, dict) else type(value).__name__
    return {
        "path": relative,
        "category": relative.split("/", 1)[0],
        "bytes": int(artifact["bytes"]),
        "sha256": str(artifact["sha256"]),
        "row_count": row_count,
        "schema_or_top_level_keys": schema,
    }


if __name__ == "__main__":
    main()
