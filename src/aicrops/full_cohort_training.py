"""Replayable candidate fits for the approved full-cohort successor.

This module does not certify physical sources or activate inferential statistics.
Every fitted object includes its exact-scope satellite imputer. Scientific input
matrices, including their missing values, are saved separately and never filled.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from .full_cohort_features import FULL_COHORT_FEATURES, FullCohortMedianImputer, validate_features
from .full_cohort_model_inputs import validate_real_model_values
from .full_cohort_provider import FullCohortFeatureProvider
from .m1_m2 import ELASTIC_NET_ALPHA_GRID, ESTIMATORS, M2_FEATURES, _pipeline, _purged_train
from .m3_training import LAGS, META, M3TrainingError, frame_sha

FEATURES = M2_FEATURES + FULL_COHORT_FEATURES


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class SatelliteFoldImputer(TransformerMixin, BaseEstimator):
    """Persist satellite-only train-scope filling inside the fitted pipeline."""

    def fit(self, X, y=None):
        self.imputer_ = FullCohortMedianImputer().fit(
            X.loc[:, FULL_COHORT_FEATURES], fit_row_ids=tuple(X.index)
        )
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if tuple(X.columns) != tuple(self.feature_names_in_):
            raise M3TrainingError("fitted feature order changed")
        result = X.copy()
        result[list(FULL_COHORT_FEATURES)] = self.imputer_.transform(
            X.loc[:, FULL_COHORT_FEATURES]
        )
        return result


def _metadata(frame):
    result = frame[META].copy()
    for column in ("feature_cutoff", "target_end"):
        if any(pd.Timestamp(value).tzinfo is None for value in result[column]):
            raise M3TrainingError("timezone-aware development timing required")
        result[column] = pd.to_datetime(result[column], utc=True).astype("datetime64[ns, UTC]")
    return result.sort_values("row_id").reset_index(drop=True)


def _panel(panel, provider, test_year, lag):
    if not isinstance(provider, FullCohortFeatureProvider):
        raise M3TrainingError("canonical full-cohort candidate provider required")
    provider._verify()
    if lag not in LAGS or test_year not in (2021, 2022, 2023, 2024):
        raise M3TrainingError("approved development year and lag required")
    if (
        panel.empty or {*META, *M2_FEATURES, "target_return"} - set(panel)
        or panel.row_id.duplicated().any() or panel[META].isna().any().any()
        or panel.horizon_weeks.nunique() != 1
        or panel.horizon_weeks.iloc[0] not in (1, 2, 4)
        or not panel.season.isin(range(2017, 2025)).all()
    ):
        raise M3TrainingError("unique original development panel for one approved horizon required")
    original = provider.origins.loc[
        provider.origins.horizon_weeks.eq(panel.horizon_weeks.iloc[0])
    ]
    if not _metadata(panel).equals(_metadata(original)):
        raise M3TrainingError("panel differs from full original enrolled horizon population")
    if provider.manifest["classification"] == "REAL_SOURCE_CANDIDATE":
        validate_real_model_values(panel)
    result = panel.copy()
    for column in ("feature_cutoff", "target_end"):
        result[column] = pd.to_datetime(result[column], utc=True)
    if (
        not result.feature_cutoff.dt.year.eq(result.season).all()
        or not result.target_end.gt(result.feature_cutoff).all()
        or not np.isfinite(pd.to_numeric(result.target_return, errors="raise")).all()
    ):
        raise M3TrainingError("invalid forward target, season or nonfinite target")
    return result.sort_values(["season", "feature_cutoff", "row_id"]).reset_index(drop=True)


def _matrices(provider, train, score, lag):
    block = provider.materialize(train[META].copy(), score[META].copy(), lag)
    if (
        block.fit_row_ids != tuple(train.row_id)
        or block.source_manifest_sha256 != provider.sha
        or block.transform_state.get("study_design") != provider.design.provenance()
    ):
        raise M3TrainingError("source or exact training-reference scope changed")
    matrices = []
    for metadata, satellite in ((train, block.train), (score, block.score)):
        validate_features(satellite)
        if tuple(satellite.index) != tuple(metadata.row_id):
            raise M3TrainingError("feature materialization changed enrolled row order")
        matrices.append(metadata.set_index("row_id")[list(M2_FEATURES)].join(
            satellite, how="left", validate="one_to_one"
        ).loc[:, FEATURES])
    return block, *matrices


def _save_fit(folder, name, estimator, alpha, seed, x_train, y_train, x_score):
    fitted = Pipeline([
        ("satellite", SatelliteFoldImputer()),
        ("model", _pipeline(FEATURES, estimator, alpha=alpha, seed=seed)),
    ])
    fitted.fit(x_train, y_train)
    prediction = np.asarray(fitted.predict(x_score), dtype=float)
    if not np.isfinite(prediction).all():
        raise M3TrainingError("nonfinite full-cohort forecast")
    joblib.dump(fitted, folder / f"{name}.joblib")
    if not np.array_equal(prediction, joblib.load(folder / f"{name}.joblib").predict(x_score)):
        raise M3TrainingError("saved full-cohort model replay differs")
    state = fitted.named_steps["satellite"].imputer_.state()
    write_json(folder / f"{name}_imputer.json", state)
    pd.DataFrame({"prediction": prediction}, index=x_score.index).to_parquet(
        folder / f"{name}_predictions.parquet"
    )
    return prediction


def _save_scope(folder, block, train, score, x_train, x_score):
    folder.mkdir()
    x_train.to_parquet(folder / "train_features.parquet")
    x_score.to_parquet(folder / "score_features.parquet")
    train.set_index("row_id")[["target_return"]].to_parquet(folder / "train_targets.parquet")
    score.set_index("row_id")[["target_return"]].to_parquet(folder / "score_targets.parquet")
    train[META].to_parquet(folder / "train_metadata.parquet", index=False)
    score[META].to_parquet(folder / "score_metadata.parquet", index=False)
    write_json(folder / "transform.json", block.transform_state)


def fold_scopes(panel, test_year):
    """One exact chronological plan shared by schedule validation and actual fits."""
    train, score = _purged_train(panel, test_year)
    inner_scopes = []
    for validation_year in sorted(int(y) for y in train.season.unique())[3:]:
        validation = train.loc[train.season.eq(validation_year)]
        inner = train.loc[
            train.season.lt(validation_year) & train.target_end.lt(validation.feature_cutoff.min())
        ]
        if inner.season.nunique() < 3:
            raise M3TrainingError("insufficient purged inner history")
        inner_scopes.append((validation_year, inner, validation))
    if not inner_scopes:
        raise M3TrainingError("no eligible chronological inner tuning fold")
    return train, score, inner_scopes


def fit_full_cohort_fold(panel, provider, *, test_year, lag, output, seed=1729):
    """Fit both frozen learners, retaining every inner alpha model and outer model.

    A successful result remains a candidate until physical-source and full-run
    admission. No confidence interval, p-value or 2025 outcome is computed here.
    """
    output = Path(output)
    staging = output.with_name(f".{output.name}.staging")
    if output.exists() or staging.exists():
        raise M3TrainingError("refusing to overwrite immutable fold or staging evidence")
    panel = _panel(panel, provider, test_year, lag)
    train, score, inner_scopes = fold_scopes(panel, test_year)
    staging.mkdir(parents=True)
    tuning = []
    for validation_year, inner, validation in inner_scopes:
        block, x_train, x_score = _matrices(provider, inner, validation, lag)
        folder = staging / f"inner_{validation_year}"
        _save_scope(folder, block, inner, validation, x_train, x_score)
        for number, alpha in enumerate(ELASTIC_NET_ALPHA_GRID):
            name = f"elastic_net_alpha_{number}"
            predicted = _save_fit(
                folder, name, "elastic_net", alpha, seed, x_train,
                inner.set_index("row_id").loc[x_train.index, "target_return"], x_score,
            )
            tuning.append(dict(
                validation_year=validation_year, alpha=alpha, model=f"{folder.name}/{name}",
                mae=float(mean_absolute_error(
                    validation.set_index("row_id").loc[x_score.index, "target_return"], predicted
                )),
                train_row_ids=inner.row_id.tolist(), score_row_ids=validation.row_id.tolist(),
                feature_train_sha256=frame_sha(x_train), feature_score_sha256=frame_sha(x_score),
            ))
    if not tuning:
        raise M3TrainingError("no eligible chronological inner tuning fold")
    losses = pd.DataFrame(tuning).groupby("alpha").mae.mean()
    best = float(losses.min())
    alpha = min(float(a) for a, value in losses.items() if np.isclose(value, best))
    block, x_train, x_score = _matrices(provider, train, score, lag)
    folder = staging / "outer"
    _save_scope(folder, block, train, score, x_train, x_score)
    rows = []
    context = provider.design.provenance()
    for estimator in ESTIMATORS:
        predicted = _save_fit(
            folder, estimator, estimator, alpha, seed, x_train,
            train.set_index("row_id").loc[x_train.index, "target_return"], x_score,
        )
        result = score[META].copy()
        result["prediction"], result["estimator"] = predicted, estimator
        result["model_family"], result["satellite_lag"] = "M3_GLOBAL", lag
        for key, value in context.items():
            result[key] = value
        rows.append(result)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_parquet(staging / "predictions.parquet", index=False)
    provider._verify()
    record = dict(
        classification="FULL_COHORT_FITTING_CANDIDATE_NOT_SOURCE_OR_INFERENCE_ADMISSION",
        input_classification=provider.manifest["classification"], study_design=context,
        source_manifest_sha256=provider.sha,
        source_manifest=str(provider.path), test_year=test_year, satellite_lag=lag,
        horizon_weeks=int(panel.horizon_weeks.iloc[0]), seed=seed, selected_alpha=alpha,
        features=list(FEATURES), train_row_ids=train.row_id.tolist(),
        score_row_ids=score.row_id.tolist(), inner_tuning=tuning,
        target_overlap_purge="target_end < first score feature_cutoff",
        source_admission_status="REQUIRES_SEPARATE_INDEPENDENT_PHYSICAL_SOURCE_REPLAY",
        terminal_2025_allowed=False, inferential_statistics_activated=False,
        environment=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                         joblib=joblib.__version__),
        code_sha256={p.name: sha(p) for p in (
            Path(__file__), Path(__file__).with_name("full_cohort_features.py"),
            Path(__file__).with_name("full_cohort_provider.py"),
            Path(__file__).with_name("full_cohort_model_inputs.py"),
            Path(__file__).with_name("m1_m2.py"),
        )},
        public_release="PRIVATE_PENDING_RIGHTS_REVIEW",
    )
    if provider.manifest["classification"] == "REAL_SOURCE_CANDIDATE":
        record.update(validate_real_model_values(panel))
    write_json(staging / "lineage.json", record)
    inventory = {p.relative_to(staging).as_posix(): sha(p)
                 for p in sorted(staging.rglob("*")) if p.is_file()}
    write_json(staging / "manifest.json", inventory)
    staging.rename(output)
    return dict(predictions=predictions, lineage=record, manifest=inventory)
