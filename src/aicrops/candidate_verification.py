"""Verify the byte inventory of a completed descriptive candidate without loading models."""

import argparse
import hashlib
import json
import re
from pathlib import Path

COMPLETED_DESCRIPTIVE = "COMPLETE_REPLAYED_FITTING_AND_DESCRIPTIVE_CANDIDATE"
REQUIRED_FILES = {
    "configuration.json", "schedule.json", "code_as_run.zip", "fold_replays.json",
    "progress.json", "predictions.parquet", "expected_membership.parquet",
    "paired_forecasts.parquet", "paired_losses.parquet", "pooled.parquet", "yearly.parquet",
}
UNAUTHORIZED_FLAGS = (
    "physical_source_admitted", "inferential_statistics_activated",
    "terminal_2025_outcomes_opened", "all_three_research_questions_complete",
)


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_candidate_run(directory: Path, receipt_sha256: str) -> dict:
    """Verify the independently recorded receipt digest and all its listed files."""
    directory = directory.resolve(strict=True)
    receipt_path = directory / "result.json"
    if receipt_path.resolve().parent != directory:
        raise ValueError("Result receipt points outside the run")
    receipt_bytes = receipt_path.read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != receipt_sha256:
        raise ValueError("Result receipt differs from the independently recorded digest")
    receipt = json.loads(receipt_bytes)
    if (
        receipt.get("status") != COMPLETED_DESCRIPTIVE
        or receipt.get("input_classification") != "REAL_SOURCE_CANDIDATE"
        or any(receipt.get(key) is not False for key in UNAUTHORIZED_FLAGS)
        or (receipt.get("completed_folds"), receipt.get("outer_forecast_rows"),
            receipt.get("saved_models")) != (48, 2344, 696)
    ):
        raise ValueError("Receipt does not describe a completed development candidate")
    hashes = receipt.get("artifact_sha256")
    if not isinstance(hashes, dict) or not REQUIRED_FILES.issubset(hashes):
        raise ValueError("Required candidate evidence is missing from the receipt")
    actual = {
        path.relative_to(directory).as_posix(): path
        for path in directory.rglob("*")
        if path != receipt_path and path.is_file()
    }
    if actual.keys() != hashes.keys():
        raise ValueError("Candidate file inventory differs from the receipt")
    for name, path in sorted(actual.items()):
        if not path.resolve(strict=True).is_relative_to(directory):
            raise ValueError(f"Candidate artifact points outside the run: {name}")
        if not isinstance(hashes[name], str) or not re.fullmatch(r"[0-9a-f]{64}", hashes[name]):
            raise ValueError(f"Invalid artifact digest: {name}")
        if _file_digest(path) != hashes[name]:
            raise ValueError(f"Candidate artifact differs from the receipt: {name}")
    return {
        "status": "PASS_CANDIDATE_FILE_INTEGRITY",
        "result_sha256": receipt_sha256,
        "files_checked": len(actual),
        "claim_scope": "DESCRIPTIVE_CANDIDATE_ONLY",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--result-sha256", required=True)
    arguments = parser.parse_args()
    try:
        verification = verify_candidate_run(arguments.run_directory, arguments.result_sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Candidate integrity check failed: {error}\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
