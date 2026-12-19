"""Synthetic canonical bundle -> true provider -> saved model integration checks."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aicrops.common_lag_enrollment import prepare_common_lag_fold
from aicrops.m1_m2 import M2_FEATURES
from aicrops.m3_training import META, M3TrainingError, fit_fold, replay_fold, validate_block
from aicrops.regional_feature_provider import (
    OBS_COLUMNS,
    REQUEST_COLUMNS,
    ProviderError,
    RegionalFeatureProvider,
    digest,
)
from aicrops.regional_global_features import SUPPORT_COLUMNS
from aicrops.research_design import StudyDesign, design_provenance
from aicrops.satellite_admission import INDICES, LAG_DAYS, frozen_weights

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    scope = directory / "country_scope.json"
    shutil.copyfile(ROOT / "tests/fixtures/global_scope_rule.json", scope)
    weights, _ = frozen_weights(scope)
    design = StudyDesign(ROOT / "artifacts/research_design/retrospective_20261022/authority.json")
    artifacts = {"country_scope": {"path": scope.name, "sha256": digest(scope)}}
    for role in (
        "source_quality_authority",
        "calendar_authority",
        "mask_authority",
        "support_authority",
        "source_lineage",
    ):
        path = directory / f"{role}.json"
        path.write_text(json.dumps({"role": role, "classification": "SYNTHETIC_TEST_ONLY"}))
        artifacts[role] = {"path": path.name, "sha256": digest(path)}
    origins, support, requests, observations = [], [], [], []
    for year in range(2017, 2022):
        for week in range(2):
            row_id = f"SYNTHETIC_{year}_{week}"
            cutoff = pd.Timestamp(f"{year}-05-01", tz="UTC") + pd.Timedelta(weeks=week)
            origins.append(
                dict(
                    row_id=row_id,
                    season=year,
                    feature_cutoff=cutoff,
                    target_end=cutoff + pd.Timedelta(weeks=1),
                    horizon_weeks=1,
                )
            )
            for k, country in enumerate(weights.geography):
                key = dict(
                    row_id=row_id,
                    geography=country,
                    region_id="shared_local_name",
                    crop_system="main",
                )
                support.append(
                    {
                        **key,
                        "represented_weight": 1.0,
                        "country_coverage_minimum": 1.0
                        if country == "United States of America"
                        else 0.7,
                    }
                )
                for index in INDICES:
                    identity = f"SYNTHETIC_{year}_country{k}"
                    for lag in LAG_DAYS:
                        requests.append(
                            {
                                **key,
                                "index": index,
                                "satellite_lag": lag,
                                "expected_observation_id": identity,
                                "crop_stage": "vegetative",
                                "local_crop_year": year,
                            }
                        )
                    if week == 0:
                        observations.append(
                            {
                                "observation_id": identity,
                                "geography": country,
                                "region_id": "shared_local_name",
                                "crop_system": "main",
                                "index": index,
                                "crop_stage": "vegetative",
                                "local_crop_year": year,
                                "observation_end": f"{year}-03-01T00:00:00Z",
                                "availability_timestamp": "2026-10-22T00:00:00Z",
                                "quality_pass": True,
                                "value": 0.1 + k * 0.001 + (year - 2017) * 0.01,
                                "source_sha256": artifacts["source_lineage"]["sha256"],
                                "calendar_sha256": artifacts["calendar_authority"]["sha256"],
                                "mask_sha256": artifacts["mask_authority"]["sha256"],
                            }
                        )
    tables = {
        "origins": pd.DataFrame(origins)[META],
        "support": pd.DataFrame(support)[SUPPORT_COLUMNS],
        "requests": pd.DataFrame(requests)[REQUEST_COLUMNS],
        "observations": pd.DataFrame(observations)[OBS_COLUMNS],
    }
    for name, table in tables.items():
        path = directory / f"{name}.parquet"
        table.to_parquet(path, index=False)
        artifacts[name] = {"path": path.name, "sha256": digest(path)}
    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "aicrops-regional-canonical-input-v1",
                "classification": "SYNTHETIC_TEST_ONLY",
                "study_design": design_provenance(design),
                "artifacts": artifacts,
            },
            indent=2,
        )
    )
    return manifest, design, tables


def provider(bundle, tmp_path):
    manifest, design, _ = bundle
    return RegionalFeatureProvider(
        manifest, digest(manifest), tmp_path / "transforms", design=design
    )


def split(bundle):
    origins = bundle[2]["origins"]
    return origins.loc[origins.season.lt(2021)], origins.loc[origins.season.eq(2021)]


def reseal_table(bundle, role, table):
    manifest = bundle[0]
    record = json.loads(manifest.read_text())
    path = manifest.parent / record["artifacts"][role]["path"]
    table.to_parquet(path, index=False)
    record["artifacts"][role]["sha256"] = digest(path)
    manifest.write_text(json.dumps(record, indent=2))


def make_calendar_nullable(bundle, *, country=None):
    requests, observations = bundle[2]["requests"].copy(), bundle[2]["observations"].copy()
    for table in (requests, observations):
        table["calendar_assignment_resolved"] = True
        selected = (
            pd.Series(True, index=table.index) if country is None else table.geography.eq(country)
        )
        table.loc[selected, "calendar_assignment_resolved"] = False
        table["local_crop_year"] = table.local_crop_year.astype("Int64")
        table.loc[selected, ["crop_stage", "local_crop_year"]] = None
    reseal_table(bundle, "requests", requests)
    reseal_table(bundle, "observations", observations)
    record = json.loads(bundle[0].read_text(encoding="utf-8"))
    record["schema"] = "aicrops-regional-canonical-input-v2"
    record["calendar_missingness_policy"] = "KEEP_ADMITTED_RAW_MASK_EXPECTATION_AND_ANOMALY"
    bundle[0].write_text(json.dumps(record, indent=2), encoding="utf-8")
    return requests, observations


def test_unresolved_calendars_keep_raw_and_mask_all_expectations_without_fake_year(
    bundle, tmp_path
):
    train, score = split(bundle)
    known = provider(bundle, tmp_path / "known").materialize(train, score, "1w")
    make_calendar_nullable(bundle)
    block = provider(bundle, tmp_path / "unknown").materialize(train, score, "1w")
    for index in INDICES:
        pd.testing.assert_series_equal(
            block.score[f"{index}_global_raw"], known.score[f"{index}_global_raw"]
        )
        assert block.score[f"{index}_global_expected"].isna().all()
        assert block.score[f"{index}_global_anomaly"].isna().all()
        assert block.score[f"{index}_global_expected_missing"].eq(1).all()
        assert block.score[f"{index}_global_coverage"].eq(1).all()
    assert block.transform_state["reference_history_members"] == []
    directory = Path(block.transform_state["transform_manifest"]).parent
    ledger = pd.read_parquet(directory / "source_admission.parquet")
    assert ledger.source_eligible.all() and ledger.local_crop_year.isna().all()
    assert ledger.expectation_exclusion_reason.eq("CALENDAR_UNRESOLVED").all()
    assert pd.read_parquet(directory / "references.parquet").empty
    validate_block(block, train, score, bundle[1])


def test_mixed_calendar_resolution_does_not_reduce_raw_country_denominators(bundle, tmp_path):
    weights, _ = frozen_weights(bundle[0].parent / "country_scope.json")
    # Withhold the largest country; its quality-valid raw measurement remains.
    country = weights.sort_values("frozen_weight", ascending=False).geography.iloc[0]
    _, observations = make_calendar_nullable(bundle, country=country)
    train, score = split(bundle)
    block = provider(bundle, tmp_path).materialize(train, score, "1w")
    assert block.score.ndvi_global_raw.notna().all()
    assert block.score.ndvi_global_coverage.eq(1).all()
    assert block.score.ndvi_global_expected.isna().all()
    assert block.score.ndvi_global_expected_missing.eq(1).all()
    audit = pd.read_parquet(
        Path(block.transform_state["transform_manifest"]).parent / "source_admission.parquet"
    )
    assert audit.loc[audit.geography.eq(country), "source_eligible"].all()
    withheld = set(observations.loc[observations.geography.eq(country), "observation_id"])
    referenced = {
        json.loads(member)[0] for member in block.transform_state["reference_history_members"]
    }
    assert referenced and not (referenced & withheld)


def test_nullable_calendar_contract_requires_explicit_policy(bundle, tmp_path):
    make_calendar_nullable(bundle)
    record = json.loads(bundle[0].read_text(encoding="utf-8"))
    del record["calendar_missingness_policy"]
    bundle[0].write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ProviderError, match="explicit unresolved-calendar"):
        provider(bundle, tmp_path)


@pytest.mark.filterwarnings("ignore:Skipping features without any observed values:UserWarning")
def test_nullable_calendar_raw_only_features_fit_and_saved_forecasts_replay(bundle, tmp_path):
    make_calendar_nullable(bundle)
    adapter = provider(bundle, tmp_path)
    panel = bundle[2]["origins"].copy()
    rng = np.random.default_rng(173)
    for column in M2_FEATURES:
        panel[column] = "vegetative" if column == "crop_stage_bin" else rng.normal(size=len(panel))
    panel["target_return"] = rng.normal(scale=0.01, size=len(panel))
    output = tmp_path / "SYNTHETIC_CALENDAR_UNRESOLVED_MODEL"
    fitted = fit_fold(panel, adapter, test_year=2021, lag="1w", output=output, design=bundle[1])
    assert len(fitted["predictions"]) == 4
    assert fitted["lineage"]["transform_state"]["reference_history_members"] == []
    assert fitted["lineage"]["transform_state"]["input_schema"].endswith("-v2")
    assert replay_fold(output)["prediction_rows"] == 4


@pytest.mark.parametrize(
    "fault", ["fake_year", "missing_resolved_stage", "string_flag", "mismatched_flag"]
)
def test_nullable_calendar_inputs_refuse_fabricated_or_conflicting_identity(
    bundle, tmp_path, fault
):
    requests, observations = make_calendar_nullable(bundle)
    if fault == "fake_year":
        requests.loc[0, "local_crop_year"] = 2020
    elif fault == "missing_resolved_stage":
        requests.loc[0, "calendar_assignment_resolved"] = True
    elif fault == "string_flag":
        requests["calendar_assignment_resolved"] = "False"
    else:
        observations.loc[0, "calendar_assignment_resolved"] = True
        observations.loc[0, "local_crop_year"] = 2017
        observations.loc[0, "crop_stage"] = "vegetative"
    reseal_table(bundle, "requests", requests)
    reseal_table(bundle, "observations", observations)
    with pytest.raises(ProviderError, match="calendar|identity"):
        adapter = provider(bundle, tmp_path)
        adapter.materialize(*split(bundle), "1w")


def test_nullable_calendar_still_rejects_terminal_observation_before_value_projection(
    bundle, tmp_path, monkeypatch
):
    _, observations = make_calendar_nullable(bundle)
    observations.loc[0, "observation_end"] = "2025-01-01T00:00:00Z"
    reseal_table(bundle, "observations", observations)
    original = pd.read_parquet
    observation_path = bundle[0].parent / "observations.parquet"
    calls = []

    def read(path, *args, **kwargs):
        if Path(path) == observation_path:
            calls.append(kwargs.get("columns"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read)
    with pytest.raises(ProviderError, match="invalid completed source"):
        provider(bundle, tmp_path)
    assert calls and all("value" not in columns for columns in calls)


def test_common_lag_selection_refits_references_without_excluded_origin(bundle, tmp_path):
    observations = bundle[2]["observations"].copy()
    alternative = observations.loc[observations.local_crop_year.eq(2017)].copy()
    alternative["observation_id"] += "_EXCLUDED_ORIGIN"
    alternative["value"] += 10
    reseal_table(bundle, "observations", pd.concat([observations, alternative], ignore_index=True))
    requests = bundle[2]["requests"].copy()
    alternate_origin = requests.row_id.eq("SYNTHETIC_2017_1")
    requests.loc[alternate_origin, "expected_observation_id"] += "_EXCLUDED_ORIGIN"
    missing = (
        alternate_origin | requests.row_id.eq("SYNTHETIC_2021_1")
    ) & requests.satellite_lag.eq("4w")
    requests.loc[missing, "expected_observation_id"] = "SYNTHETIC_MISSING_WINDOW"
    reseal_table(bundle, "requests", requests)
    adapter = provider(bundle, tmp_path)
    # Deliberately include an unusable target sentinel: preparation projects META only.
    panel = bundle[2]["origins"].assign(target_return="DO_NOT_READ")
    result = prepare_common_lag_fold(panel, adapter, test_year=2021, design=bundle[1])
    assert result.feasible and len(result.train) == 7 and len(result.score) == 1
    assert "SYNTHETIC_2017_1" not in set(result.train.row_id)
    assert "SYNTHETIC_2021_1" not in set(result.score.row_id)
    assert result.ledger.loc["SYNTHETIC_2017_1", "exclusion_reason"] == "RAW_GLOBAL_GATE_FAILED_4w"
    assert any(
        "EXCLUDED_ORIGIN" in i for i in result.preliminary_states["1w"]["reference_history_members"]
    )
    for block in result.blocks.values():
        assert set(block.fit_row_ids) == set(result.train.row_id)
        assert not any(
            "EXCLUDED_ORIGIN" in i for i in block.transform_state["reference_history_members"]
        )
    country_mean = sum(k * 0.001 * weight for k, weight in enumerate(adapter.weights.frozen_weight))
    np.testing.assert_allclose(result.blocks["1w"].score.ndvi_global_expected, 0.115 + country_mean)


def test_common_lag_loss_of_initial_year_stops_before_final_fit(bundle, tmp_path):
    observations = bundle[2]["observations"].copy()
    observations.loc[observations.local_crop_year.eq(2017), "quality_pass"] = False
    reseal_table(bundle, "observations", observations)
    result = prepare_common_lag_fold(
        bundle[2]["origins"], provider(bundle, tmp_path), test_year=2021, design=bundle[1]
    )
    assert not result.feasible and not result.blocks
    assert result.reason == "COMMON_LAG_INITIAL_HISTORY_INCOMPLETE"
    assert result.ledger.loc[result.ledger.season.eq(2017), "raw_eligible_all_lags"].eq(False).all()


@pytest.mark.parametrize("fault", ["terminal", "forecast_year"])
def test_common_lag_bad_metadata_rejected_before_provider(bundle, fault):
    panel = bundle[2]["origins"].copy()
    if fault == "terminal":
        panel.loc[0, "season"] = 2025
    else:
        panel.loc[0, "feature_cutoff"] = pd.Timestamp("2016-05-01T00:00:00Z")
    with pytest.raises(M3TrainingError, match="terminal|forecast-year"):
        prepare_common_lag_fold(panel, None, test_year=2021, design=bundle[1])


def test_provider_calendar_day_dst_admission_and_dependency_receipt(bundle, tmp_path):
    origins = bundle[2]["origins"].copy()
    score_ids = origins.loc[origins.season.eq(2021), "row_id"]
    origins.loc[origins.season.eq(2021), "feature_cutoff"] = pd.to_datetime(
        ["2021-11-13T05:59:59Z", "2021-11-20T05:59:59Z"], utc=True
    )
    origins["target_end"] = origins.feature_cutoff + pd.Timedelta(weeks=1)
    reseal_table(bundle, "origins", origins)
    observations = bundle[2]["observations"].copy()
    observations.loc[observations.local_crop_year.eq(2021), "observation_end"] = (
        "2021-11-06T05:30:00Z"
    )
    reseal_table(bundle, "observations", observations)
    adapter = provider(bundle, tmp_path)
    train = origins.loc[origins.season.lt(2021)]
    score = origins.loc[origins.season.eq(2021)]
    block = adapter.materialize(train, score, "1w")
    audit = pd.read_parquet(
        Path(block.transform_state["transform_manifest"]).parent / "source_admission.parquet"
    )
    first = audit.loc[audit.row_id.eq(score_ids.iloc[0])]
    assert first.allowed_cutoff.eq(pd.Timestamp("2021-11-06T04:59:59Z")).all()
    assert first.exclusion_reason.eq("WINDOW_AFTER_CUTOFF").all()
    assert "observation_windows.py" in block.transform_state["code_sha256"]


def test_numerical_country_namespace_and_deduplicated_reference_replay(bundle, tmp_path):
    adapter = provider(bundle, tmp_path)
    train, score = split(bundle)
    block = adapter.materialize(train, score, "1w")
    validate_block(block, train, score, bundle[1])
    assert block.score.ndvi_global_coverage.eq(1).all()
    country_mean = sum(k * 0.001 * weight for k, weight in enumerate(adapter.weights.frozen_weight))
    np.testing.assert_allclose(block.score.ndvi_global_expected, 0.115 + country_mean)
    np.testing.assert_allclose(block.score.ndvi_global_anomaly, 0.025)
    artifact = Path(block.transform_state["transform_manifest"]).parent
    references = pd.read_parquet(artifact / "references.parquet")
    assert references.groupby("score_id").history_id.nunique().max() == 4
    assert references.groupby("score_id").size().max() == 4
    # Same local region name in 28 countries must never pool their references.
    assert references.groupby("score_id").reference_value.nunique().max() == 4
    admitted = pd.read_parquet(artifact / "source_admission.parquet")
    assert admitted.availability_timestamp.dt.year.eq(2026).all()
    replay = adapter.materialize(train, score, "1w")
    pd.testing.assert_frame_equal(block.score, replay.score)
    assert replay.transform_state == block.transform_state


def test_test_year_measurements_do_not_change_training_or_expected_values(bundle, tmp_path):
    train, score = split(bundle)
    first = provider(bundle, tmp_path / "first").materialize(train, score, "1w")
    observations = bundle[2]["observations"].copy()
    observations.loc[observations.local_crop_year.eq(2021), "value"] += 0.2
    reseal_table(bundle, "observations", observations)
    second = provider(bundle, tmp_path / "second").materialize(train, score, "1w")
    pd.testing.assert_frame_equal(first.train, second.train)
    np.testing.assert_allclose(first.score.ndvi_global_expected, second.score.ndvi_global_expected)
    np.testing.assert_allclose(second.score.ndvi_global_raw - first.score.ndvi_global_raw, 0.2)


@pytest.mark.parametrize(
    "fault",
    ["checksum", "terminal_metadata", "missing_request", "wrong_calendar", "outcome_column"],
)
def test_invalid_sealed_bundle_refused_before_modeling(bundle, tmp_path, fault):
    manifest, design, tables = bundle
    sealed = digest(manifest)
    if fault == "checksum":
        (manifest.parent / "calendar_authority.json").write_text("changed")
    else:
        role = (
            "origins"
            if fault == "terminal_metadata"
            else "requests"
            if fault == "missing_request"
            else "observations"
        )
        frame = tables[role].copy()
        if fault == "terminal_metadata":
            frame.loc[0, "season"] = 2025
            frame.loc[0, "feature_cutoff"] = pd.Timestamp("2025-05-01", tz="UTC")
        elif fault == "missing_request":
            frame = frame.iloc[1:]
        elif fault == "wrong_calendar":
            frame.loc[0, "calendar_sha256"] = "a" * 64
        else:
            frame["target_return"] = 1.0
        reseal_table(bundle, role, frame)
        sealed = digest(manifest)
    with pytest.raises(ProviderError):
        RegionalFeatureProvider(manifest, sealed, tmp_path / "transforms", design=design)


def test_future_observation_and_missing_history_stay_ineligible(bundle, tmp_path):
    observations = bundle[2]["observations"].copy()
    # No training measurement is available to estimate expectations. Missing
    # references must remain missing rather than become a full-sample climatology.
    observations.loc[observations.local_crop_year.lt(2021), "quality_pass"] = False
    observations.loc[observations.local_crop_year.eq(2021), "observation_end"] = (
        "2021-06-01T00:00:00Z"
    )
    reseal_table(bundle, "observations", observations)
    adapter = provider(bundle, tmp_path)
    block = adapter.materialize(*split(bundle), "1d")
    assert block.score.ndvi_global_raw.isna().all()
    assert block.score.ndvi_global_expected.isna().all()
    assert block.score.ndvi_global_expected_missing.eq(1).all()
    audit = pd.read_parquet(
        Path(block.transform_state["transform_manifest"]).parent / "source_admission.parquet"
    )
    assert "WINDOW_AFTER_CUTOFF" in set(audit.exclusion_reason)


def test_source_and_transform_mutation_refused(bundle, tmp_path):
    adapter = provider(bundle, tmp_path)
    train, score = split(bundle)
    block = adapter.materialize(train, score, "1w")
    saved = Path(block.transform_state["transform_manifest"]).parent / "references.parquet"
    saved.write_bytes(saved.read_bytes() + b"changed")
    with pytest.raises(ProviderError, match="transform artifact checksum"):
        adapter.materialize(train, score, "1w")
    path = bundle[0].parent / "observations.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ProviderError, match="source artifact checksum"):
        adapter.materialize(train, score, "1w")


def test_canonical_adapter_to_saved_models_and_replay(bundle, tmp_path):
    adapter = provider(bundle, tmp_path)
    panel = bundle[2]["origins"].copy()
    rng = np.random.default_rng(13)
    for column in M2_FEATURES:
        panel[column] = "vegetative" if column == "crop_stage_bin" else rng.normal(size=len(panel))
    panel["target_return"] = rng.normal(scale=0.01, size=len(panel))
    output = tmp_path / "model_fold"
    fitted = fit_fold(panel, adapter, test_year=2021, lag="1w", output=output, design=bundle[1])
    assert replay_fold(output)["prediction_rows"] == 4
    assert fitted["lineage"]["transform_state"]["input_classification"] == "SYNTHETIC_TEST_ONLY"


def test_actual_cutoff_distinguishes_four_week_lag_without_changing_history(bundle, tmp_path):
    observations = bundle[2]["observations"].copy()
    observations.loc[observations.local_crop_year.eq(2021), "observation_end"] = (
        "2021-04-15T00:00:00Z"
    )
    reseal_table(bundle, "observations", observations)
    adapter = provider(bundle, tmp_path)
    train, score = split(bundle)
    recent = adapter.materialize(train, score, "1d")
    distant = adapter.materialize(train, score, "4w")
    assert np.isfinite(recent.score.ndvi_global_raw).all()
    assert distant.score.ndvi_global_raw.isna().all()
    assert (
        recent.transform_state["reference_history_members"]
        == distant.transform_state["reference_history_members"]
    )


def test_four_lag_outcome_free_feature_command(bundle, tmp_path):
    manifest, design, _ = bundle
    output = tmp_path / "prepared_fold"
    command = [
        sys.executable,
        str(ROOT / "scripts/materialize_regional_development_fold.py"),
        "--manifest",
        str(manifest),
        "--manifest-sha256",
        digest(manifest),
        "--design-authority",
        str(design.authority_path),
        "--test-year",
        "2021",
        "--horizon-weeks",
        "1",
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    assert completed.returncode == 0, completed.stderr
    record = json.loads((output / "status.json").read_text())
    assert record["common_raw_eligible_score_rows"] == 2
    assert record["common_raw_eligible_train_rows"] == 8
    assert not record["outcome_or_prediction_values_read"]
    assert set(record["transforms"]) == set(LAG_DAYS)
    for name, expected in record["output_sha256"].items():
        assert digest(output / name) == expected
    duplicate = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    assert duplicate.returncode != 0 and "immutable" in duplicate.stderr
    refit_output = tmp_path / "refit_fold"
    command[command.index("--output") + 1] = str(refit_output)
    refit = subprocess.run(
        command + ["--refit-common-lag-scope"], capture_output=True, text=True, cwd=ROOT
    )
    assert refit.returncode == 0, refit.stderr
    record = json.loads((refit_output / "status.json").read_text(encoding="utf-8"))
    assert record["status"] == "COMPLETE_COMMON_RAW_SCOPE_REFIT_NOT_MODEL_ACTIVATION"
    assert not record["references_must_be_refit_on_final_admitted_training_scope"]
    retained = pd.read_parquet(refit_output / "retained_metadata.parquet")
    assert len(retained) == 10
    assert set(record["transforms"]) == set(LAG_DAYS)
    assert record["prospective_full_study_population_reconciliation_pending"]
