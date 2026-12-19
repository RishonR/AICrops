"""Chronological M3 fitting core for a separately admitted GLOBAL feature source.

No provider is silently substituted and no production source is fabricated. This
core is an engineering candidate until a real, source-sealed feature provider and
the statistical-method activation record pass end-to-end admission.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error

from .m1_m2 import ELASTIC_NET_ALPHA_GRID, ESTIMATORS, M2_FEATURES, _pipeline, _purged_train
from .research_design import StudyDesign, design_provenance

LAGS = ("1d", "1w", "2w", "4w")
INDICES = ("ndvi", "evi", "ndmi", "nbr2")
SATELLITE_FEATURES = tuple(
    f"{index}_global_{suffix}"
    for index in INDICES
    for suffix in ("raw", "expected", "anomaly", "expected_missing", "coverage")
)
META = ["row_id", "season", "feature_cutoff", "target_end", "horizon_weeks"]


class M3TrainingError(ValueError):
    """The fold-local source or fitting contract is incomplete."""


@dataclass
class FeatureBlock:
    train: pd.DataFrame
    score: pd.DataFrame
    fit_row_ids: tuple[str, ...]
    source_manifest_sha256: str
    transform_state: dict


class FeatureProvider(Protocol):
    """Materialize country/stage-first GLOBAL features for each exact fit scope.

    Provider receives identity/timing only, never target returns or M2 features.
    It must refit reference expectations for every inner and outer request and
    return replayable reference membership/parameters in transform_state.
    """

    def materialize(self, train: pd.DataFrame, score: pd.DataFrame, lag: str) -> FeatureBlock: ...


def frame_sha(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=True, float_format="%.17g").encode()).hexdigest()


def validate_block(
    block: FeatureBlock,
    train: pd.DataFrame,
    score: pd.DataFrame,
    design: StudyDesign | None = None,
) -> None:
    provenance = design_provenance(design)
    declared = block.transform_state.get("study_design")
    if (design is not None or declared is not None) and declared != provenance:
        raise M3TrainingError("feature provider study design differs from requested study")
    if set(block.fit_row_ids) != set(train.row_id) or len(block.fit_row_ids) != len(train):
        raise M3TrainingError("feature reference fit scope differs from current training rows")
    if (
        len(block.source_manifest_sha256) != 64
        or any(c not in "0123456789abcdef" for c in block.source_manifest_sha256)
        or not block.transform_state
    ):
        raise M3TrainingError("source-sealed transform provenance required")
    try:
        json.dumps(block.transform_state, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise M3TrainingError("transform state must be finite, replayable JSON") from error
    # This is a structural boundary, not a verification of the upstream manifest.
    # The eventual production adapter must independently replay its source hashes.
    for features, metadata in ((block.train, train), (block.score, score)):
        if (
            features.index.has_duplicates
            or set(features.index) != set(metadata.row_id)
            or set(features.columns) != set(SATELLITE_FEATURES)
        ):
            raise M3TrainingError("feature matrix must match exact row IDs and feature family")
        for index in INDICES:
            raw, expected, anomaly, missing, coverage = (
                pd.to_numeric(features[f"{index}_global_{suffix}"], errors="raise")
                for suffix in ("raw", "expected", "anomaly", "expected_missing", "coverage")
            )
            if (
                not np.isfinite(raw).all()
                or not np.isfinite(coverage).all()
                or not coverage.between(0.9, 1).all()
                or not missing.isin([0, 1]).all()
            ):
                raise M3TrainingError("raw complete-case or frozen coverage gate failed")
            absent = missing.eq(1)
            if not expected.loc[absent].isna().all() or not anomaly.loc[absent].isna().all():
                raise M3TrainingError("missing expectation must remain missing with indicator")
            if (
                not np.isfinite(expected.loc[~absent]).all()
                or not np.isfinite(anomaly.loc[~absent]).all()
            ):
                raise M3TrainingError("available expected/anomaly features must be finite")
            # The regional builder enforces anomaly = raw - expectation BEFORE
            # aggregation. Global raw can have wider eligible country support
            # than expected/anomaly, so separately renormalized global means need
            # not satisfy the same arithmetic identity.


def matrices(
    provider: FeatureProvider,
    train: pd.DataFrame,
    score: pd.DataFrame,
    lag: str,
    design: StudyDesign | None = None,
):
    block = provider.materialize(train[META].copy(), score[META].copy(), lag)
    validate_block(block, train, score, design)

    def combine(metadata, satellite):
        conventional = metadata.set_index("row_id")[list(M2_FEATURES)]
        return conventional.join(satellite, how="left", validate="one_to_one")

    return block, combine(train, block.train), combine(score, block.score)


def fit_fold(
    panel: pd.DataFrame,
    provider: FeatureProvider,
    *,
    test_year: int,
    lag: str,
    output: Path,
    seed: int = 1729,
    design: StudyDesign | None = None,
) -> dict:
    """Tune and fit one predeclared annual/horizon/lag fold, preserving fitted objects.

    This function does not calculate inferential statistics. The caller must
    reconcile every fold/lag against the independently admitted common population.
    """
    provenance = design_provenance(design)
    if output.exists() or output.with_name(f".{output.name}.staging").exists():
        raise M3TrainingError("refusing to overwrite immutable fold or staging directory")
    if lag not in LAGS or test_year not in (2021, 2022, 2023, 2024):
        raise M3TrainingError("unapproved lag or development year")
    required = {*META, "target_return", *M2_FEATURES}
    if panel.empty or required - set(panel) or panel.row_id.duplicated().any():
        raise M3TrainingError("unique model-ready development panel required")
    if (
        not panel.season.isin(range(2017, 2025)).all()
        or panel.horizon_weeks.nunique() != 1
        or panel.horizon_weeks.iloc[0] not in (1, 2, 4)
    ):
        raise M3TrainingError("one approved horizon and no terminal rows permitted")
    panel = panel.copy()
    for column in ("feature_cutoff", "target_end"):
        panel[column] = pd.to_datetime(panel[column], utc=True, errors="raise")
    if panel[META].isna().any().any() or not panel.target_end.gt(panel.feature_cutoff).all():
        raise M3TrainingError("complete identities and a forward target interval are required")
    if not panel.feature_cutoff.dt.year.eq(panel.season).all():
        raise M3TrainingError("forecast year identity differs from development season")
    if not np.isfinite(pd.to_numeric(panel.target_return, errors="raise")).all():
        raise M3TrainingError("nonfinite training/scoring development target")
    panel = panel.sort_values(["season", "feature_cutoff", "row_id"]).reset_index(drop=True)
    train, score = _purged_train(panel, test_year)
    tuning = []
    years = sorted(int(year) for year in train.season.unique())
    for validation_year in years[3:]:
        validation = train.loc[train.season.eq(validation_year)]
        inner = train.loc[
            train.season.lt(validation_year) & train.target_end.lt(validation.feature_cutoff.min())
        ]
        if inner.season.nunique() < 3:
            raise M3TrainingError("insufficient chronological inner history")
        block, x_train, x_score = matrices(provider, inner, validation, lag, design)
        for alpha in ELASTIC_NET_ALPHA_GRID:
            fitted = _pipeline(
                M2_FEATURES + SATELLITE_FEATURES, "elastic_net", alpha=alpha, seed=seed
            )
            fitted.fit(x_train, inner.set_index("row_id").loc[x_train.index, "target_return"])
            predicted = fitted.predict(x_score)
            tuning.append(
                {
                    "validation_year": validation_year,
                    "alpha": alpha,
                    "train_row_ids": sorted(inner.row_id.tolist()),
                    "score_row_ids": sorted(validation.row_id.tolist()),
                    "feature_train_sha256": frame_sha(x_train),
                    "feature_score_sha256": frame_sha(x_score),
                    "source_manifest_sha256": block.source_manifest_sha256,
                    "transform_state": block.transform_state,
                    "mae": float(
                        mean_absolute_error(
                            validation.set_index("row_id").loc[x_score.index, "target_return"],
                            predicted,
                        )
                    ),
                }
            )
    if not tuning:
        raise M3TrainingError("no eligible bounded inner-validation fold")
    losses = pd.DataFrame(tuning).groupby("alpha").mae.mean()
    best = float(losses.min())
    alpha = min(float(value) for value, loss in losses.items() if np.isclose(loss, best))
    block, x_train, x_score = matrices(provider, train, score, lag, design)
    staging = output.with_name(f".{output.name}.staging")
    staging.mkdir(parents=True)
    rows = []
    for estimator in ESTIMATORS:
        fitted = _pipeline(M2_FEATURES + SATELLITE_FEATURES, estimator, alpha=alpha, seed=seed)
        fitted.fit(x_train, train.set_index("row_id").loc[x_train.index, "target_return"])
        prediction = np.asarray(fitted.predict(x_score), dtype=float)
        if not np.isfinite(prediction).all():
            raise M3TrainingError("nonfinite M3 forecast")
        artifact = staging / f"{estimator}.joblib"
        joblib.dump(fitted, artifact)
        replayed = joblib.load(artifact).predict(x_score)
        if not np.array_equal(prediction, replayed):
            raise M3TrainingError("serialized fitted-model replay differs")
        result = score[META].set_index("row_id").loc[x_score.index].reset_index()
        result["prediction"], result["estimator"] = prediction, estimator
        result["satellite_lag"], result["model_family"] = lag, "M3_GLOBAL"
        for column, value in provenance.items():
            result[column] = value
        rows.append(result)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(staging / "predictions.csv", index=False)
    x_train.to_parquet(staging / "train_features.parquet")
    x_score.to_parquet(staging / "score_features.parquet")
    record = {
        "study_design": provenance,
        "classification": "M3_TRAINING_CORE_CANDIDATE_NOT_CONFIRMATORY",
        "source_admission_status": "REQUIRES_INDEPENDENT_PRODUCTION_ADAPTER_REPLAY",
        "test_year": test_year,
        "satellite_lag": lag,
        "seed": seed,
        "horizon_weeks": int(panel.horizon_weeks.iloc[0]),
        "selected_alpha": alpha,
        "features": list(M2_FEATURES + SATELLITE_FEATURES),
        "train_row_ids": train.row_id.tolist(),
        "score_row_ids": score.row_id.tolist(),
        "target_overlap_purge": "target_end < first test feature_cutoff",
        "inner_tuning": tuning,
        "transform_state": block.transform_state,
        "source_manifest_sha256": block.source_manifest_sha256,
        "training_target_sha256": frame_sha(train.set_index("row_id")[["target_return"]]),
        "code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_name("m1_m2.py"),
                Path(__file__).with_name("research_design.py"),
            )
        },
        "environment": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "public_release": "PRIVATE_PENDING_RIGHTS_REVIEW",
        "terminal_2025_allowed": False,
    }
    (staging / "lineage.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    inventory = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(staging.iterdir())
        if path.is_file()
    }
    (staging / "manifest.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    staging.rename(output)
    return {"predictions": predictions, "lineage": record, "manifest": inventory}


def replay_fold(output: Path) -> dict:
    """Verify immutable inventory and recompute forecasts from saved fitted objects."""
    inventory = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    actual = {
        path.name for path in output.iterdir() if path.is_file() and path.name != "manifest.json"
    }
    if actual != set(inventory):
        raise M3TrainingError("saved fold inventory differs from manifest")
    for name, expected in inventory.items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise M3TrainingError(f"saved fold checksum mismatch: {name}")
    lineage = json.loads((output / "lineage.json").read_text(encoding="utf-8"))
    if lineage.get("terminal_2025_allowed") is not False:
        raise M3TrainingError("terminal exclusion record missing")
    features = pd.read_parquet(output / "score_features.parquet")
    predictions = pd.read_csv(output / "predictions.csv")
    for estimator in ESTIMATORS:
        saved = predictions.loc[predictions.estimator.eq(estimator)].set_index("row_id")
        if set(saved.index) != set(features.index) or saved.index.has_duplicates:
            raise M3TrainingError("serialized forecast membership mismatch")
        predicted = joblib.load(output / f"{estimator}.joblib").predict(features)
        if not np.allclose(predicted, saved.loc[features.index, "prediction"], atol=1e-12, rtol=0):
            raise M3TrainingError("serialized forecast values differ")
    return {
        "status": "PASS_ENGINEERING_FOLD_REPLAY",
        "prediction_rows": len(predictions),
        "classification": lineage["classification"],
    }
