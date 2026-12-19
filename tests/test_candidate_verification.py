import hashlib
import json

import pytest

from aicrops.candidate_verification import (
    COMPLETED_DESCRIPTIVE,
    REQUIRED_FILES,
    UNAUTHORIZED_FLAGS,
    verify_candidate_run,
)


def seal(directory, record):
    payload = json.dumps(record).encode()
    (directory / "result.json").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def candidate(tmp_path):
    payload = b"Placeholder bytes. This fixture contains no forecast data."
    for filename in REQUIRED_FILES:
        (tmp_path / filename).write_bytes(payload)
    record = {
        "status": COMPLETED_DESCRIPTIVE,
        "input_classification": "REAL_SOURCE_CANDIDATE",
        "completed_folds": 48,
        "outer_forecast_rows": 2344,
        "saved_models": 696,
        "artifact_sha256": {
            name: hashlib.sha256(payload).hexdigest() for name in REQUIRED_FILES
        },
        **dict.fromkeys(UNAUTHORIZED_FLAGS, False),
    }
    return record, seal(tmp_path, record)


def test_verifies_inventory_without_loading_forecasts_or_models(tmp_path, candidate):
    _, digest = candidate
    result = verify_candidate_run(tmp_path, digest)
    assert result["claim_scope"] == "DESCRIPTIVE_CANDIDATE_ONLY"
    assert result["files_checked"] == len(REQUIRED_FILES)


@pytest.mark.parametrize("fault", ["changed", "extra", "missing", "resealed"])
def test_refuses_untracked_changes(tmp_path, candidate, fault):
    record, digest = candidate
    artifact = tmp_path / "paired_forecasts.parquet"
    if fault == "extra":
        (tmp_path / "new.txt").write_text("extra")
    elif fault == "missing":
        artifact.unlink()
    else:
        artifact.write_bytes(b"changed")
        if fault == "resealed":
            record["artifact_sha256"][artifact.name] = hashlib.sha256(b"changed").hexdigest()
            seal(tmp_path, record)
    with pytest.raises(ValueError, match="differs"):
        verify_candidate_run(tmp_path, digest)


@pytest.mark.parametrize("field", UNAUTHORIZED_FLAGS)
def test_refuses_implied_scientific_clearance(tmp_path, candidate, field):
    record, _ = candidate
    record[field] = True
    with pytest.raises(ValueError, match="completed development candidate"):
        verify_candidate_run(tmp_path, seal(tmp_path, record))
