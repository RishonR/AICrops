"""Preserve frozen conventional feature/target values in real successor fits."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .m1_m2 import M2_FEATURES
from .m3_training import META, M3TrainingError

RECEIPT_SHA = "63164e783d73ef16f22c13d8bf6d818db3e82ef231432c5f3d0a465f9b4e65f0"
REFERENCE = Path(__file__).resolve().parents[2] / (
    "artifacts/phase5/statistical_readiness_20261022/full_cohort_original_model_inputs_v1"
)


def validate_model_values(panel, reference):
    """Reject altered controls or targets despite unchanged row IDs and timing."""
    columns = list(dict.fromkeys([*META, *M2_FEATURES, "target_return"]))

    def normalized(frame):
        value = frame[columns].copy()
        for column in ("feature_cutoff", "target_end"):
            value[column] = pd.to_datetime(value[column], utc=True).astype("datetime64[ns, UTC]")
        return value.set_index("row_id").sort_index()

    try:
        pd.testing.assert_frame_equal(
            normalized(panel), normalized(reference), check_dtype=False, check_exact=True
        )
    except (AssertionError, KeyError, ValueError) as error:
        raise M3TrainingError(
            "conventional controls or targets differ from frozen M2 inputs"
        ) from error


def validate_real_model_values(panel):
    receipt_path = REFERENCE / "result.json"
    raw = receipt_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECEIPT_SHA:
        raise M3TrainingError("original model-input reconstruction receipt changed")
    receipt = json.loads(raw)
    path = REFERENCE / "original_model_ready_development.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["output_sha256"][path.name]:
        raise M3TrainingError("original model-input values changed")
    reference = pd.read_parquet(path)
    reference = reference.loc[reference.horizon_weeks.eq(panel.horizon_weeks.iloc[0])]
    validate_model_values(panel, reference)
    return {
        "original_model_input_receipt_sha256": RECEIPT_SHA,
        "original_model_panel_sha256": receipt["output_sha256"][path.name],
    }
