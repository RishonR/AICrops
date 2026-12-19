"""Synthetic handoff checks; no crop targets or real forecasts are loaded."""

import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from aicrops.development_inference import IDENTITY, InferenceError
from aicrops.paired_forecasts import assemble_pairs
from aicrops.research_design import StudyDesign, design_provenance


@pytest.fixture
def tables():
    expected, base, candidates = [], [], []
    for year in range(2021, 2025):
        for horizon in (1, 2, 4):
            for estimator in ("elastic_net", "hist_gradient_boosting"):
                origin = pd.Timestamp(f"{year}-05-03", tz="UTC")
                metadata = dict(
                    row_id=f"SYNTHETIC_{year}_{horizon}",
                    season=year,
                    feature_cutoff=origin,
                    target_end=origin + pd.Timedelta(weeks=horizon),
                    horizon_weeks=horizon,
                    estimator=estimator,
                )
                base.append(
                    {
                        **metadata,
                        "contract_symbol": f"ZCZ{year % 100}",
                        "target_return": 0.2,
                        "prediction": 0.3,
                    }
                )
                for lag in ("1d", "1w", "2w", "4w"):
                    expected.append(
                        dict(
                            row_id=metadata["row_id"],
                            crop_year=year,
                            contract_id=f"ZCZ{year % 100}",
                            forecast_origin=origin,
                            target_start=origin,
                            target_end=metadata["target_end"],
                            horizon_weeks=horizon,
                            estimator=estimator,
                            satellite_lag=lag,
                            candidate_model="M3_GLOBAL",
                            baseline_model="M2",
                        )
                    )
                    candidates.append(
                        {
                            **metadata,
                            "satellite_lag": lag,
                            "model_family": "M3_GLOBAL",
                            "prediction": 0.5,
                            **design_provenance(None),
                        }
                    )
    return pd.DataFrame(expected), pd.DataFrame(base), pd.DataFrame(candidates)


def test_exact_handoff_is_order_independent_and_preserves_fixed_comparator(tables):
    expected, baseline, candidate = tables
    pairs = assemble_pairs(
        expected.sample(frac=1, random_state=3),
        baseline.sample(frac=1, random_state=4),
        candidate.sample(frac=1, random_state=5),
    )
    assert len(pairs) == 96
    assert pairs[IDENTITY].merge(expected[IDENTITY], on=IDENTITY).shape[0] == 96
    np.testing.assert_array_equal(pairs.actual_target, 0.2)
    np.testing.assert_array_equal(pairs.baseline_prediction, 0.3)
    np.testing.assert_array_equal(pairs.candidate_prediction, 0.5)


@pytest.mark.parametrize(
    "fault",
    ["missing", "duplicate", "time", "horizon", "terminal", "wrong_model", "nonfinite", "extra"],
)
def test_candidate_identity_or_value_faults_are_refused(tables, fault):
    expected, baseline, candidate = tables
    if fault == "missing":
        candidate = candidate.iloc[1:]
    elif fault == "duplicate":
        candidate = pd.concat([candidate, candidate.iloc[:1]])
    elif fault == "extra":
        extra = candidate.iloc[:1].copy()
        extra["row_id"] = "SYNTHETIC_UNDECLARED"
        candidate = pd.concat([candidate, extra])
    elif fault == "time":
        candidate.loc[0, "feature_cutoff"] += pd.Timedelta(seconds=1)
    elif fault == "horizon":
        candidate.loc[0, "horizon_weeks"] = 2
    elif fault == "terminal":
        candidate.loc[0, "season"] = 2025
    elif fault == "wrong_model":
        candidate.loc[0, "model_family"] = "M3_US"
    elif fault == "nonfinite":
        candidate.loc[0, "prediction"] = np.nan
    with pytest.raises((InferenceError, ValueError)):
        assemble_pairs(expected, baseline, candidate)


@pytest.mark.parametrize(
    "field,value",
    [
        ("contract_symbol", "ZCZ99"),
        ("season", 2025),
        ("prediction", np.inf),
        ("target_return", np.nan),
    ],
)
def test_bad_baseline_cannot_be_silently_used(tables, field, value):
    expected, baseline, candidate = tables
    baseline.loc[0, field] = value
    with pytest.raises((InferenceError, ValueError)):
        assemble_pairs(expected, baseline, candidate)


def test_retrospective_identity_must_match_across_both_inputs(tables):
    expected, baseline, candidate = tables
    design = StudyDesign(
        Path(__file__).resolve().parents[1]
        / "artifacts/research_design/retrospective_20261022/authority.json"
    )
    expected = expected.assign(**design_provenance(design))
    with pytest.raises(InferenceError, match="study identity"):
        assemble_pairs(expected, baseline, candidate, design=design)
    candidate = candidate.assign(**design_provenance(design))
    result = assemble_pairs(expected, baseline, candidate, design=design)
    assert result.study_id.eq(design_provenance(design)["study_id"]).all()


def test_all_saved_fold_replays_then_exact_assembly_and_tamper_rejection(
    tables, tmp_path, monkeypatch
):
    expected, baseline, candidate = tables
    path = Path(__file__).resolve().parents[1] / "scripts/assemble_development_pairs.py"
    spec = importlib.util.spec_from_file_location("pair_handoff", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folders = []
    for (year, horizon, lag), rows in candidate.groupby(
        ["season", "horizon_weeks", "satellite_lag"]
    ):
        folder = tmp_path / f"SYNTHETIC_{year}_{horizon}_{lag}"
        folder.mkdir()
        features = pd.DataFrame(
            {"toy": [0.0]}, index=pd.Index([rows.row_id.iloc[0]], name="row_id")
        )
        features.to_parquet(folder / "score_features.parquet")
        for estimator in ("elastic_net", "hist_gradient_boosting"):
            model = DummyRegressor(strategy="constant", constant=0.5).fit(features, [0.5])
            joblib.dump(model, folder / f"{estimator}.joblib")
        rows.to_csv(folder / "predictions.csv", index=False)
        lineage = dict(
            test_year=int(year),
            horizon_weeks=int(horizon),
            satellite_lag=lag,
            study_design=design_provenance(None),
            terminal_2025_allowed=False,
            classification="SYNTHETIC_ONLY",
            source_admission_status="SYNTHETIC_ONLY",
        )
        (folder / "lineage.json").write_text(json.dumps(lineage))
        manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        (folder / "manifest.json").write_text(json.dumps(manifest))
        folders.append(folder)
    loaded, evidence = module.load_candidates(folders, None)
    assert len(evidence) == 48
    assert len(assemble_pairs(expected, baseline, loaded)) == 96
    expected_path, baseline_path = (
        tmp_path / "SYNTHETIC_expected.csv",
        tmp_path / "SYNTHETIC_M2.csv",
    )
    expected.to_csv(expected_path, index=False)
    baseline.to_csv(baseline_path, index=False)
    baseline_sha = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    monkeypatch.setattr(module, "M2_BASELINE_SHA256", baseline_sha)
    output = tmp_path / "SYNTHETIC_pairs"
    arguments = [
        str(path),
        "--expected",
        str(expected_path),
        "--expected-sha256",
        hashlib.sha256(expected_path.read_bytes()).hexdigest(),
        "--baseline",
        str(baseline_path),
        "--output",
        str(output),
    ]
    for folder in folders:
        arguments.extend(["--fold", str(folder)])
    monkeypatch.setattr(module.sys, "argv", arguments)
    module.main()
    saved = pd.read_csv(output / "pairs.csv", float_precision="round_trip")
    assert len(saved) == 96
    np.testing.assert_array_equal(saved.actual_target, 0.2)
    np.testing.assert_array_equal(saved.baseline_prediction, 0.3)
    np.testing.assert_array_equal(saved.candidate_prediction, 0.5)
    manifest = json.loads((output / "manifest.json").read_text())
    assert (
        manifest["pairs_sha256"] == hashlib.sha256((output / "pairs.csv").read_bytes()).hexdigest()
    )
    assert manifest["statistical_engine_activated"] is False
    assert manifest["scientific_source_admission_established_by_this_command"] is False
    with pytest.raises(ValueError, match="overwrite"):
        module.main()
    with pytest.raises(ValueError, match="all 48"):
        module.load_candidates(folders[:-1], None)
    with pytest.raises(ValueError, match="duplicate"):
        module.load_candidates(folders + folders[:1], None)
    with (folders[0] / "predictions.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        module.load_candidates(folders, None)
