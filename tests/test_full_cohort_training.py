"""Canonical synthetic source -> full-cohort fits -> independent saved replay."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from aicrops.full_cohort_features import FULL_COHORT_FEATURES
from aicrops.full_cohort_model_inputs import validate_model_values
from aicrops.full_cohort_replay import replay_full_cohort_fold
from aicrops.full_cohort_training import fit_full_cohort_fold, sha
from aicrops.m1_m2 import M2_FEATURES
from aicrops.m3_training import M3TrainingError
from test_full_cohort_provider import (
    full_bundle as canonical_bundle,  # noqa: F401
)
from test_full_cohort_provider import (
    provider,
    write_evidence,
)
from test_regional_feature_provider import bundle as legacy_bundle  # noqa: F401


@pytest.fixture
def full_bundle(request):
    return request.getfixturevalue("canonical_bundle")


def model_panel(bundle):
    frame = bundle[2]["origins"].copy()
    rng = np.random.default_rng(1729)
    for column in M2_FEATURES:
        frame[column] = "vegetative" if column == "crop_stage_bin" else rng.normal(size=len(frame))
    frame["target_return"] = rng.normal(scale=0.02, size=len(frame))
    return frame


def fit(panel, adapter, output):
    # Small numerical fixtures otherwise pay excessive machine-wide OpenMP startup.
    with threadpool_limits(limits=1):
        return fit_full_cohort_fold(panel, adapter, test_year=2021, lag="1w", output=output)


def reseal(folder, relative):
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text())
    record[relative] = sha(folder / relative)
    manifest.write_text(json.dumps(record))


def test_canonical_all_missing_training_columns_fit_keep_rows_and_replay(full_bundle, tmp_path):
    manifest, _, tables, ledger = full_bundle
    obs = tables["observations"].copy()
    missing = obs.geography.eq("United States of America") & obs.local_crop_year.lt(2021)
    obs.loc[missing, "quality_pass"] = False
    ids = set(obs.loc[missing, "observation_id"])
    ledger = ledger.copy()
    ledger.loc[ledger.expected_observation_id.isin(ids), "resolution"] = "QA_EXCLUDED"
    write_evidence(manifest, ledger, obs)
    panel = model_panel(full_bundle)
    directory = tmp_path / "fit"
    result = fit(panel, provider(full_bundle, tmp_path), directory)
    assert len(result["predictions"]) == 4  # both original score rows, both learners
    assert result["predictions"].row_id.nunique() == 2
    assert np.isfinite(result["predictions"].prediction).all()
    scientific = pd.read_parquet(directory / "outer/train_features.parquet")
    assert scientific.ndvi_global_raw.isna().all()
    state = json.loads((directory / "outer/elastic_net_imputer.json").read_text())
    assert state["fit_row_ids"] == panel.loc[panel.season.lt(2021), "row_id"].tolist()
    assert state["fill_values"][list(FULL_COHORT_FEATURES).index("ndvi_global_raw")] == 0
    fitted = joblib.load(directory / "outer/elastic_net.joblib")
    filled = fitted.named_steps["satellite"].transform(scientific)
    assert filled.ndvi_global_raw.eq(0).all()
    assert tuple(filled.columns) == tuple(scientific.columns)
    assert scientific.ndvi_global_raw.isna().all()  # scientific inputs were not rewritten
    with threadpool_limits(limits=1):
        replay = replay_full_cohort_fold(directory)
    assert replay["saved_models"] == 7
    assert replay["replayed_forecasts"] == 14
    assert not replay["physical_source_admitted"]
    altered = panel.copy()
    altered.loc[altered.season.eq(2021), "target_return"] += 1000
    changed = fit(altered, provider(full_bundle, tmp_path / "changed"), tmp_path / "changed_fit")
    np.testing.assert_array_equal(
        result["predictions"].prediction, changed["predictions"].prediction
    )
    assert result["lineage"]["selected_alpha"] == changed["lineage"]["selected_alpha"]
    assert result["lineage"]["inner_tuning"] == changed["lineage"]["inner_tuning"]
    # Even matching, freshly rehashed model/state lies must fail scalar medians.
    imputer = directory / "outer/elastic_net_imputer.json"
    model_path = directory / "outer/elastic_net.joblib"
    bad_model = joblib.load(model_path)
    component = bad_model.named_steps["satellite"].imputer_
    component._fills = (123.0, *component._fills[1:])
    joblib.dump(bad_model, model_path)
    imputer.write_text(json.dumps(component.state()))
    reseal(directory, "outer/elastic_net_imputer.json")
    reseal(directory, "outer/elastic_net.joblib")
    with pytest.raises(M3TrainingError, match="independent training-only"):
        replay_full_cohort_fold(directory)


def test_observed_features_have_train_only_scaling_and_target_transform(full_bundle, tmp_path):
    panel = model_panel(full_bundle)
    directory = tmp_path / "observed_fit"
    fit(panel, provider(full_bundle, tmp_path), directory)
    fitted = joblib.load(directory / "outer/elastic_net.joblib")
    scientific = pd.read_parquet(directory / "outer/train_features.parquet")
    filled = fitted.named_steps["satellite"].transform(scientific)
    numeric = [c for c in filled if c != "crop_stage_bin"]
    numeric_fills = filled[numeric].median()
    expected_means = filled[numeric].fillna(numeric_fills).mean().to_numpy()
    trained = fitted.named_steps["model"]
    numeric_pipeline = trained.regressor_.named_steps["preprocess"].named_transformers_["numeric"]
    np.testing.assert_allclose(
        numeric_pipeline.named_steps["scaler"].mean_, expected_means, rtol=1e-14, atol=1e-14
    )
    targets = panel.loc[panel.season.lt(2021), "target_return"]
    assert trained.transformer_.mean_[0] == pytest.approx(targets.mean(), abs=1e-16)
    with threadpool_limits(limits=1):
        assert replay_full_cohort_fold(directory)["saved_models"] == 7


@pytest.mark.parametrize("fault", ["subset", "terminal", "naive", "target"])
def test_invalid_enrollment_or_timing_stops_before_fitting(full_bundle, tmp_path, fault):
    panel = model_panel(full_bundle)
    if fault == "subset":
        panel = panel.iloc[1:]
    elif fault == "terminal":
        panel.loc[panel.index[-1], "season"] = 2025
    elif fault == "naive":
        panel["feature_cutoff"] = pd.to_datetime(panel.feature_cutoff).dt.tz_localize(None)
    else:
        panel.loc[panel.index[0], "target_return"] = np.inf
    with pytest.raises(M3TrainingError):
        fit(panel, provider(full_bundle, tmp_path), tmp_path / "invalid_fit")
    assert not (tmp_path / ".invalid_fit.staging").exists()


@pytest.mark.parametrize("column", ["target_return", "lagged_return_1w", "crop_stage_bin"])
def test_same_ids_cannot_hide_changed_controls_or_targets(full_bundle, column):
    panel = model_panel(full_bundle)
    reference = panel.copy(deep=True)
    validate_model_values(panel.sample(frac=1, random_state=7), reference)
    panel.loc[panel.index[0], column] = "different_stage" if column == "crop_stage_bin" else 123.0
    with pytest.raises(M3TrainingError, match="controls or targets"):
        validate_model_values(panel, reference)
