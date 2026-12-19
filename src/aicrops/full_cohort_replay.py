"""Independent saved-fit arithmetic and membership checks for local trusted models.

Joblib files must be trusted local artifacts. This checks fitting, not upstream
physical-source validity or the appropriateness of inferential statistics.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .full_cohort_features import FULL_COHORT_FEATURES
from .m1_m2 import ELASTIC_NET_ALPHA_GRID, ESTIMATORS
from .m3_training import M3TrainingError, frame_sha


def _require(condition, message):
    if not condition:
        raise M3TrainingError(message)


def replay_full_cohort_fold(output):
    import hashlib

    output = Path(output).resolve()
    inventory = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*")
              if p.is_file() and p != output / "manifest.json"}
    _require(actual == set(inventory), "full-cohort saved inventory mismatch")
    for name, digest in inventory.items():
        path = (output / name).resolve()
        _require(path.is_relative_to(output), "saved artifact escapes fold")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                 "full-cohort artifact checksum mismatch")
    lineage = json.loads((output / "lineage.json").read_text(encoding="utf-8"))
    _require(lineage["terminal_2025_allowed"] is False
             and lineage["inferential_statistics_activated"] is False,
             "candidate development-only boundary changed")
    from .research_design import FullCohortStudyDesign

    _require(lineage["study_design"] == FullCohortStudyDesign(
        Path(__file__).resolve().parents[2]
        / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    ).provenance(), "approved successor design mismatch")
    outer_train = pd.read_parquet(output / "outer/train_metadata.parquet")
    outer_score = pd.read_parquet(output / "outer/score_metadata.parquet")
    year = lineage["test_year"]
    _require(tuple(outer_train.row_id) == tuple(lineage["train_row_ids"])
             and tuple(outer_score.row_id) == tuple(lineage["score_row_ids"]),
             "outer membership differs from lineage")
    _require(outer_score.season.eq(year).all() and outer_train.season.lt(year).all()
             and set(range(2017, 2021)).issubset(set(outer_train.season))
             and outer_train.target_end.lt(outer_score.feature_cutoff.min()).all(),
             "outer chronology or purge failed")
    expected_inner = sorted(int(y) for y in outer_train.season.unique())[3:]
    expected_scopes = {"outer", *(f"inner_{y}" for y in expected_inner)}
    _require({p.name for p in output.iterdir() if p.is_dir()} == expected_scopes,
             "inner scope inventory differs from expanding plan")
    forecasts, numerical_checks, losses = {}, 0, []
    for scope in sorted(expected_scopes):
        folder = output / scope
        train = pd.read_parquet(folder / "train_metadata.parquet")
        score = pd.read_parquet(folder / "score_metadata.parquet")
        if scope != "outer":
            inner_year = int(scope.removeprefix("inner_"))
            expected_score = outer_train.loc[outer_train.season.eq(inner_year)]
            expected_train = outer_train.loc[
                outer_train.season.lt(inner_year)
                & outer_train.target_end.lt(expected_score.feature_cutoff.min())
            ]
            _require(train.reset_index(drop=True).equals(expected_train.reset_index(drop=True))
                     and score.reset_index(drop=True).equals(expected_score.reset_index(drop=True)),
                     "inner membership or target-overlap purge differs")
        x_train = pd.read_parquet(folder / "train_features.parquet")
        x_score = pd.read_parquet(folder / "score_features.parquet")
        _require(tuple(x_train.index) == tuple(train.row_id)
                 and tuple(x_score.index) == tuple(score.row_id)
                 and list(x_train) == list(x_score) == lineage["features"],
                 "saved scientific feature identities differ")
        transform = json.loads((folder / "transform.json").read_text(encoding="utf-8"))
        _require(transform["study_design"] == lineage["study_design"]
                 and transform["source_manifest_sha256"] == lineage["source_manifest_sha256"],
                 "saved feature source identity differs")
        fills, counts = [], []
        for column in FULL_COHORT_FEATURES:
            values = sorted(Fraction.from_float(float(v)) for v in x_train[column].dropna())
            n = len(values)
            counts.append(n)
            fills.append(0.0 if n == 0 else float(
                values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2
            ))
        models = list(ESTIMATORS) if scope == "outer" else [
            f"elastic_net_alpha_{n}" for n in range(len(ELASTIC_NET_ALPHA_GRID))
        ]
        _require({p.stem for p in folder.glob("*.joblib")} == set(models),
                 "saved model grid incomplete")
        for name in models:
            fitted = joblib.load(folder / f"{name}.joblib")
            state = json.loads((folder / f"{name}_imputer.json").read_text(encoding="utf-8"))
            _require(state == fitted.named_steps["satellite"].imputer_.state(),
                     "serialized imputer state differs")
            _require(state["fit_row_ids"] == list(x_train.index)
                     and state["training_features_sha256"]
                     == frame_sha(x_train.loc[:, FULL_COHORT_FEATURES])
                     and state["fill_values"] == fills
                     and state["observed_training_counts"] == counts,
                     "independent training-only median or scope check failed")
            model = fitted.named_steps["model"]
            alpha = lineage["selected_alpha"] if scope == "outer" else (
                ELASTIC_NET_ALPHA_GRID[int(name.rsplit("_", 1)[1])]
            )
            if name.startswith("elastic_net"):
                _require(model.regressor_.named_steps["estimator"].alpha == alpha,
                         "saved fitted alpha differs from declared tuning choice")
            filled = x_score.copy()
            filled.loc[:, FULL_COHORT_FEATURES] = filled.loc[:, FULL_COHORT_FEATURES].fillna(
                dict(zip(FULL_COHORT_FEATURES, fills, strict=True))
            )
            predicted = np.asarray(model.predict(filled))
            saved = pd.read_parquet(folder / f"{name}_predictions.parquet")
            _require(tuple(saved.index) == tuple(score.row_id)
                     and np.array_equal(predicted, saved.prediction.to_numpy())
                     and np.array_equal(predicted, fitted.predict(x_score)),
                     "independent model-input reconstruction or forecast replay differs")
            numerical_checks += len(predicted)
            forecasts[scope, name] = predicted
            if scope != "outer":
                targets = pd.read_parquet(folder / "score_targets.parquet")
                _require(tuple(targets.index) == tuple(score.row_id),
                         "validation target IDs differ")
                mae = math.fsum(abs(float(y) - float(p)) for y, p in zip(
                    targets.target_return, predicted, strict=True
                )) / len(predicted)
                losses.append(dict(validation_year=inner_year, alpha=alpha, mae=mae))
                record = [r for r in lineage["inner_tuning"]
                          if r["validation_year"] == inner_year and r["alpha"] == alpha]
                _require(len(record) == 1 and record[0]["train_row_ids"] == list(train.row_id)
                         and record[0]["score_row_ids"] == list(score.row_id)
                         and record[0]["feature_train_sha256"] == frame_sha(x_train)
                         and record[0]["feature_score_sha256"] == frame_sha(x_score)
                         and math.isclose(record[0]["mae"], mae, rel_tol=1e-14, abs_tol=1e-16),
                         "independent tuning loss or membership differs")
    _require(len(lineage["inner_tuning"]) == len(losses), "tuning grid incomplete")
    means = pd.DataFrame(losses).groupby("alpha").mae.mean()
    selected = min(float(a) for a, v in means.items() if np.isclose(v, means.min()))
    _require(selected == lineage["selected_alpha"], "selected alpha failed independent replay")
    predictions = pd.read_parquet(output / "predictions.parquet")
    _require(len(predictions) == len(outer_score) * len(ESTIMATORS),
             "outer prediction count differs")
    for estimator in ESTIMATORS:
        rows = predictions.loc[predictions.estimator.eq(estimator)]
        _require(tuple(rows.row_id) == tuple(outer_score.row_id)
                 and np.array_equal(rows.prediction, forecasts["outer", estimator]),
                 "combined outer forecast table differs")
    return dict(status="PASS_FULL_COHORT_CANDIDATE_FIT_REPLAY",
                saved_models=len(forecasts), replayed_forecasts=numerical_checks,
                original_outer_rows=len(outer_score), physical_source_admitted=False,
                inferential_statistics_activated=False)
