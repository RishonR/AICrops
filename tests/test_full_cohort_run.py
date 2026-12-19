"""Full schedule/hand-off guards and actual single-fold restart replay."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import aicrops.full_cohort_run as run
from aicrops.full_cohort_training import fold_scopes
from aicrops.m3_training import M3TrainingError
from test_full_cohort_provider import full_bundle as canonical_bundle  # noqa: F401
from test_full_cohort_provider import provider, write_evidence
from test_full_cohort_reporting import inputs as reporting_inputs  # noqa: F401
from test_full_cohort_training import model_panel
from test_paired_forecasts import tables as legacy_tables  # noqa: F401
from test_regional_feature_provider import bundle as legacy_bundle  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/phase5/statistical_readiness_20261022/m2_fitted_baseline_replay_v1"


@pytest.fixture
def full_bundle(request):
    return request.getfixturevalue("canonical_bundle")


@pytest.fixture
def inputs(request):
    return request.getfixturevalue("reporting_inputs")


@pytest.mark.parametrize("fault", [None, "drop", "duplicate", "future", "oracle", "naive"])
def test_full_plan_against_actual_frozen_membership(fault):
    panel = pd.read_csv(REFERENCE / "development_metadata.csv")
    oracle = json.loads((REFERENCE / "training_membership.json").read_text())
    if fault == "drop":
        panel = panel.iloc[1:]
    elif fault == "duplicate":
        panel = pd.concat([panel, panel.iloc[:1]])
    elif fault == "future":
        panel.loc[0, "season"] = 2025
    elif fault == "oracle":
        oracle[0]["inner_folds"][0]["train_row_ids"] = []
    elif fault == "naive":
        panel["feature_cutoff"] = pd.to_datetime(panel.feature_cutoff, utc=True).dt.tz_localize(
            None
        )
    if fault:
        with pytest.raises(M3TrainingError):
            run.complete_schedule(panel, oracle)
    else:
        result = run.complete_schedule(panel, oracle)
        assert len(result) == 48
        assert sum(len(r["score_row_ids"]) * 2 for r in result) == 2344
        assert sum(len(r["inner_folds"]) for r in result) == 120


def test_actual_saved_fold_resume_and_wrong_scope_rejection(full_bundle, tmp_path):
    panel = model_panel(full_bundle)
    adapter = provider(full_bundle, tmp_path)
    train, score, inner = fold_scopes(panel, 2021)
    task = dict(
        horizon_weeks=1,
        test_year=2021,
        satellite_lag="1d",
        train_row_ids=train.row_id.tolist(),
        score_row_ids=score.row_id.tolist(),
        inner_folds=[
            dict(
                validation_year=y, train_row_ids=t.row_id.tolist(), score_row_ids=v.row_id.tolist()
            )
            for y, t, v in inner
        ],
    )
    folder = tmp_path / "fold"
    with threadpool_limits(limits=1):
        first, replay = run.checked_fold(panel, adapter, task, folder)
        before = {str(p): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        second, again = run.checked_fold(panel, adapter, task, folder)
        pd.testing.assert_frame_equal(first, second)
        assert replay == again and replay["status"] == "PASS_FULL_COHORT_CANDIDATE_FIT_REPLAY"
        assert before == {str(p): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        for changed in (dict(task, score_row_ids=[]), dict(task, satellite_lag="2w")):
            with pytest.raises(M3TrainingError, match="requested source|forecast"):
                run.checked_fold(panel, adapter, changed, folder)
        with pytest.raises(M3TrainingError, match="requested source"):
            run.checked_fold(panel, adapter, task, folder, seed=10)


def test_full_orchestration_and_incomplete_schedule(inputs, monkeypatch, tmp_path):
    # The scientific fitter/replay is real in the test above. Here only dispatch
    # is replaced, to verify all 48 identities and actual reporting composition.
    baseline, candidates, design = inputs

    class Adapter:
        manifest = {"classification": "SYNTHETIC_TEST_ONLY"}

        def _verify(self):
            pass

    adapter = Adapter()
    adapter.design = design
    schedule = [
        dict(horizon_weeks=h, test_year=y, satellite_lag=lag)
        for h in (1, 2, 4)
        for y in (2021, 2022, 2023, 2024)
        for lag in ("1d", "1w", "2w", "4w")
    ]
    calls = []

    def dispatch(panel, provider, task, folder):
        calls.append(task)
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text("{}")
        selected = candidates.loc[
            candidates.horizon_weeks.eq(task["horizon_weeks"])
            & candidates.season.eq(task["test_year"])
            & candidates.satellite_lag.eq(task["satellite_lag"])
        ].copy()
        return selected, {"saved_models": 2, "status": "SYNTHETIC_DISPATCH_ONLY"}

    monkeypatch.setattr(run, "checked_fold", dispatch)
    with pytest.raises(M3TrainingError, match="forty-eight"):
        run.execute_schedule(candidates, adapter, baseline, schedule[:-1], tmp_path)
    assert not calls
    result = run.execute_schedule(candidates, adapter, baseline, schedule, tmp_path)
    assert len(calls) == 48
    assert result["outer_forecast_rows"] == 96
    assert result["physical_source_admitted"] is False
    assert result["all_three_research_questions_complete"] is False
    assert result["inferential_statistics_activated"] is False
    assert len(pd.read_parquet(tmp_path / "paired_forecasts.parquet")) == 96
    assert len(pd.read_parquet(tmp_path / "pooled.parquet")) == 24
    assert json.loads((tmp_path / "progress.json").read_text())["completed_folds"] == 48
    with pytest.raises(M3TrainingError, match="forty-eight"):
        run.execute_schedule(candidates, adapter, baseline, schedule + schedule[:1], tmp_path)


def test_dispatch_failure_never_produces_complete_result(inputs, monkeypatch, tmp_path):
    baseline, candidates, design = inputs
    schedule = [
        dict(horizon_weeks=h, test_year=y, satellite_lag=lag)
        for h in (1, 2, 4)
        for y in (2021, 2022, 2023, 2024)
        for lag in ("1d", "1w", "2w", "4w")
    ]

    def fail(*args, **kwargs):
        raise M3TrainingError("retained source unresolved")

    monkeypatch.setattr(run, "checked_fold", fail)
    with pytest.raises(M3TrainingError, match="source unresolved"):
        run.execute_schedule(candidates, object(), baseline, schedule, tmp_path)
    assert not (tmp_path / "paired_forecasts.parquet").exists()
    assert not (tmp_path / "result.json").exists()


def test_cli_execute_refuses_unresolved_sources_before_baseline_or_fitting(full_bundle, tmp_path):
    manifest, _, tables, ledger = full_bundle
    ledger.loc[0, "resolution"] = "UNRESOLVED_PROCESSING"
    write_evidence(manifest, ledger, tables["observations"])
    base = ROOT / "artifacts/phase5/statistical_readiness_20261022"
    output = tmp_path / "must_not_fit"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_full_cohort_candidate.py"),
            "--source-manifest",
            str(manifest),
            "--source-manifest-sha256",
            run.sha(manifest),
            "--panel",
            str(
                base
                / "full_cohort_original_model_inputs_v1"
                / "original_model_ready_development.parquet"
            ),
            "--membership-oracle",
            str(REFERENCE / "training_membership.json"),
            "--baseline",
            str(tmp_path / "baseline_must_not_be_opened.csv"),
            "--output",
            str(output),
            "--execute",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert completed.returncode != 0
    assert "unresolved processing or incomplete/duplicate source resolution" in completed.stderr
    assert not output.exists()


def test_as_run_archive_keeps_exact_bytes_and_rejects_rehashed_archive_lie(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    expected = {str(source): run.sha(source)}
    archive = tmp_path / "code.zip"
    run.seal_code_archive(tmp_path, archive, expected)
    original = archive.read_bytes()
    run.seal_code_archive(tmp_path, archive, expected, resume=True)
    assert archive.read_bytes() == original
    with zipfile.ZipFile(archive, "w") as forged:
        forged.writestr("source.py", "value = 2\n")
    with pytest.raises(M3TrainingError, match="archive bytes differ"):
        run.seal_code_archive(tmp_path, archive, expected, resume=True)
    with pytest.raises(M3TrainingError, match="within the checkout"):
        run.seal_code_archive(tmp_path / "other", archive, expected, resume=True)
