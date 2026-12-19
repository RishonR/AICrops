"""Outcome-free common-lag selection followed by exact-scope reference refitting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .m1_m2 import INITIAL_YEARS, M1M2Error, _purged_train
from .m3_training import META, SATELLITE_FEATURES, FeatureBlock, M3TrainingError, validate_block
from .research_design import StudyDesign
from .satellite_admission import INDICES, LAG_DAYS


@dataclass
class CommonLagPreparation:
    ledger: pd.DataFrame
    train: pd.DataFrame
    score: pd.DataFrame
    preliminary_states: dict
    blocks: dict[str, FeatureBlock]
    feasible: bool
    reason: str


def raw_columns():
    return [f"{index}_global_{suffix}" for index in INDICES for suffix in ("raw", "coverage")]


def raw_gate(features):
    raw = features[[f"{index}_global_raw" for index in INDICES]]
    coverage = features[[f"{index}_global_coverage" for index in INDICES]]
    return np.isfinite(raw).all(axis=1) & coverage.ge(0.9).all(axis=1) & coverage.le(1).all(axis=1)


def prepare_common_lag_fold(panel, provider, *, test_year: int, design: StudyDesign | None = None):
    """Select only from raw admission; refit every lag on the common retained train.

    This does not establish physical source/calendar validity or freeze a complete
    study population. The caller still reconciles every outer fold with original
    enrollment. No target or conventional feature column is passed to the provider.
    """
    if set(META) - set(panel) or test_year not in (2021, 2022, 2023, 2024):
        raise M3TrainingError("complete development metadata and approved fold required")
    metadata = panel[META].copy()
    if (
        metadata.empty
        or metadata.isna().any().any()
        or metadata.row_id.duplicated().any()
        or not metadata.season.isin(range(2017, 2025)).all()
        or metadata.horizon_weeks.nunique() != 1
        or metadata.horizon_weeks.iloc[0] not in (1, 2, 4)
    ):
        raise M3TrainingError("one horizon, unique development metadata, no terminal rows required")
    for column in ("feature_cutoff", "target_end"):
        if any(pd.Timestamp(v).tzinfo is None for v in metadata[column]):
            raise M3TrainingError("aware metadata timestamps required")
        metadata[column] = pd.to_datetime(metadata[column], utc=True, errors="raise")
    if (
        not metadata.target_end.gt(metadata.feature_cutoff).all()
        or not metadata.feature_cutoff.dt.year.eq(metadata.season).all()
    ):
        raise M3TrainingError("forward target interval and forecast-year identity required")
    train, score = _purged_train(metadata, test_year)
    train = train.sort_values(["feature_cutoff", "row_id"])
    score = score.sort_values(["feature_cutoff", "row_id"])
    ledger = pd.concat(
        [train.assign(partition="train"), score.assign(partition="score")]
    ).set_index("row_id")
    preliminary, matrices = {}, {}
    for lag in LAG_DAYS:
        block = provider.materialize(train.copy(), score.copy(), lag)
        if len(block.fit_row_ids) != len(train) or set(block.fit_row_ids) != set(train.row_id):
            raise M3TrainingError("preliminary provider fit membership differs")
        for frame, expected in ((block.train, train), (block.score, score)):
            if (
                frame.index.has_duplicates
                or set(frame.index) != set(expected.row_id)
                or set(frame.columns) != set(SATELLITE_FEATURES)
            ):
                raise M3TrainingError("preliminary feature membership/schema differs")
        combined = pd.concat([block.train, block.score])
        ledger[f"raw_eligible_{lag}"] = raw_gate(combined)
        preliminary[lag], matrices[lag] = block.transform_state, combined
    eligible_columns = [f"raw_eligible_{lag}" for lag in LAG_DAYS]
    ledger["raw_eligible_all_lags"] = ledger[eligible_columns].all(axis=1)
    ledger["exclusion_reason"] = [
        ";".join(
            f"RAW_GLOBAL_GATE_FAILED_{lag}" for lag in LAG_DAYS if not row[f"raw_eligible_{lag}"]
        )
        for _, row in ledger.iterrows()
    ]
    keep = ledger.index[ledger.raw_eligible_all_lags]
    retained_train, retained_score = (
        train.loc[train.row_id.isin(keep)],
        score.loc[score.row_id.isin(keep)],
    )
    if retained_score.empty:
        return CommonLagPreparation(
            ledger,
            retained_train,
            retained_score,
            preliminary,
            {},
            False,
            "NO_COMMON_LAG_SCORE_ROWS",
        )
    if not set(INITIAL_YEARS).issubset(set(retained_train.season)):
        return CommonLagPreparation(
            ledger,
            retained_train,
            retained_score,
            preliminary,
            {},
            False,
            "COMMON_LAG_INITIAL_HISTORY_INCOMPLETE",
        )
    try:
        check_train, check_score = _purged_train(
            pd.concat([retained_train, retained_score]), test_year
        )
    except M1M2Error as error:
        raise M3TrainingError("retained metadata fails chronological fold") from error
    if set(check_train.row_id) != set(retained_train.row_id) or set(check_score.row_id) != set(
        retained_score.row_id
    ):
        raise M3TrainingError("common-lag retention changed original purged membership")
    blocks = {}
    for lag in LAG_DAYS:
        block = provider.materialize(retained_train.copy(), retained_score.copy(), lag)
        validate_block(block, retained_train, retained_score, design)
        combined = pd.concat([block.train, block.score])
        if not combined[raw_columns()].equals(matrices[lag].loc[combined.index, raw_columns()]):
            raise M3TrainingError("raw admission values changed after reference-scope refit")
        blocks[lag] = block
    return CommonLagPreparation(
        ledger,
        retained_train,
        retained_score,
        preliminary,
        blocks,
        True,
        "COMMON_RAW_SCOPE_REFIT_NOT_SCIENTIFIC_ACTIVATION",
    )
