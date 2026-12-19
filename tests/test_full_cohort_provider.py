"""Synthetic complete-cohort adapter tests; no empirical satellite results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aicrops.full_cohort_features import FULL_COHORT_FEATURES, FullCohortMedianImputer
from aicrops.full_cohort_provider import (
    ACCOUNT_COLUMNS,
    ACCOUNT_KEYS,
    CERTIFICATE_TYPES,
    UNKNOWN_AVAILABILITY_POLICY,
    FullCohortFeatureProvider,
)
from aicrops.regional_feature_provider import ProviderError, digest
from aicrops.research_design import FullCohortStudyDesign
from aicrops.satellite_admission import frozen_weights
from test_regional_feature_provider import bundle as legacy_bundle  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
AUTHORITY = ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
US = "United States of America"


def reseal(manifest, role, table):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    path = manifest.parent / record["artifacts"][role]["path"]
    table.to_parquet(path, index=False)
    record["artifacts"][role]["sha256"] = digest(path)
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")


def write_evidence(manifest, ledger, observations):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    records = []
    for row in (
        ledger[["expected_observation_id", "index", "resolution"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        records.append(
            {
                "observation_id": row.expected_observation_id,
                "index": row.index,
                "resolution": row.resolution,
                "certificate_type": CERTIFICATE_TYPES.get(row.resolution, "RETRIEVAL_FAILURE"),
                "source_sha256": record["artifacts"]["source_lineage"]["sha256"],
            }
        )
    path = manifest.parent / "resolution_evidence_synthetic.json"
    path.write_text(
        json.dumps(
            {
                "schema": "aicrops-source-resolution-certificate-v1",
                "classification": record["classification"],
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    record["artifacts"]["resolution_evidence_synthetic"] = {
        "path": path.name,
        "sha256": digest(path),
    }
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    reseal(manifest, "source_accounting", ledger)
    reseal(manifest, "observations", observations)


@pytest.fixture
def full_bundle(request):
    manifest, _, tables = request.getfixturevalue("legacy_bundle")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    design = FullCohortStudyDesign(AUTHORITY)
    record.update(
        schema="aicrops-regional-canonical-input-v2",
        study_design=design.provenance(),
        cohort_policy="FULL_ORIGINAL_MARKET_ELIGIBLE_COHORT",
        source_accounting_policy="NO_UNRESOLVED_PROCESSING",
        calendar_missingness_policy="KEEP_ADMITTED_RAW_MASK_EXPECTATION_AND_ANOMALY",
    )
    market = manifest.parent / "market_origin_authority.csv"
    tables["origins"].to_csv(market, index=False)
    record["artifacts"]["market_origin_authority"] = {"path": market.name, "sha256": digest(market)}
    for role in ("support", "requests", "observations"):
        table = tables[role]
        foreign = table.loc[table.geography.ne(US)].copy()
        us = table.loc[table.geography.eq(US)].copy()
        states = []
        for number in range(10):
            part = us.copy()
            part["region_id"] = f"SYNTHETIC_STATE_{number}"
            if role == "support":
                part["represented_weight"] = 0.1
                part["country_coverage_minimum"] = 0.7
            elif role == "requests":
                part["expected_observation_id"] += f"_STATE_{number}"
            else:
                part["observation_id"] += f"_STATE_{number}"
            states.append(part)
        tables[role] = pd.concat([foreign, *states], ignore_index=True)
        if role in ("requests", "observations"):
            tables[role]["calendar_assignment_resolved"] = True
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    for role in ("support", "requests", "observations"):
        reseal(manifest, role, tables[role])
    ledger = tables["requests"][ACCOUNT_KEYS].assign(
        resolution="MEASURED", evidence_role="resolution_evidence_synthetic"
    )
    path = manifest.parent / "source_accounting.parquet"
    ledger[ACCOUNT_COLUMNS].to_parquet(path, index=False)
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["artifacts"]["source_accounting"] = {"path": path.name, "sha256": digest(path)}
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_evidence(manifest, ledger, tables["observations"])
    return manifest, design, tables, ledger


def provider(bundle, tmp_path, gate=0.7):
    return FullCohortFeatureProvider(
        bundle[0],
        digest(bundle[0]),
        tmp_path / "transforms",
        design=bundle[1],
        us_coverage_minimum=gate,
    )


def split(bundle):
    origins = bundle[2]["origins"]
    return origins.loc[origins.season.lt(2021)], origins.loc[origins.season.eq(2021)]


def test_unknown_delivery_requires_explicit_retrospective_policy(full_bundle, tmp_path):
    manifest, _, tables, _ = full_bundle
    observations = tables["observations"].copy()
    observations["availability_timestamp"] = None
    reseal(manifest, "observations", observations)
    with pytest.raises(ProviderError):
        provider(full_bundle, tmp_path / "undeclared")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["availability_metadata_policy"] = UNKNOWN_AVAILABILITY_POLICY
    manifest.write_text(json.dumps(record), encoding="utf-8")
    train, score = split(full_bundle)
    adapter = provider(full_bundle, tmp_path / "declared")
    block = adapter.materialize(train, score, "1w")
    assert block.score.ndvi_global_raw.notna().all()
    admission = pd.read_parquet(
        Path(block.transform_state["transform_manifest"]).parent / "source_admission.parquet"
    )
    assert admission.availability_timestamp.isna().all()
    assert block.transform_state["availability_metadata_policy"] == UNKNOWN_AVAILABILITY_POLICY
    assert block.transform_state["study_design"]["historical_delivery_claim_supported"] is False
    references = pd.read_parquet(
        Path(block.transform_state["transform_manifest"]).parent / "references.parquet"
    )
    assert references.reference_product_available_at.isna().all()


@pytest.mark.parametrize("bad_field", ["observation_end", "source_sha256", "quality_pass"])
def test_unknown_delivery_policy_does_not_relax_other_metadata(full_bundle, tmp_path, bad_field):
    manifest, _, tables, _ = full_bundle
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["availability_metadata_policy"] = UNKNOWN_AVAILABILITY_POLICY
    manifest.write_text(json.dumps(record), encoding="utf-8")
    observations = tables["observations"].copy()
    observations["availability_timestamp"] = None
    observations[bad_field] = observations[bad_field].astype(object)
    observations.loc[0, bad_field] = None
    reseal(manifest, "observations", observations)
    with pytest.raises(ProviderError):
        provider(full_bundle, tmp_path)


def test_retrospective_policy_rejects_known_delivery_before_observation(full_bundle, tmp_path):
    manifest, _, tables, _ = full_bundle
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["availability_metadata_policy"] = UNKNOWN_AVAILABILITY_POLICY
    manifest.write_text(json.dumps(record), encoding="utf-8")
    observations = tables["observations"].copy()
    observations["availability_timestamp"] = None
    observations.loc[0, "availability_timestamp"] = "1900-01-01T00:00:00Z"
    reseal(manifest, "observations", observations)
    with pytest.raises(ProviderError):
        provider(full_bundle, tmp_path)


def test_canonical_adapter_preserves_24_columns_rows_and_training_only_history(
    full_bundle, tmp_path
):
    train, score = split(full_bundle)
    adapter = provider(full_bundle, tmp_path)
    block = adapter.materialize(train, score, "1w")
    assert tuple(block.train.columns) == FULL_COHORT_FEATURES
    assert tuple(block.score.index) == tuple(score.row_id)
    assert block.fit_row_ids == tuple(train.row_id)
    assert block.transform_state["cohort_policy"] == "FULL_ORIGINAL_MARKET_ELIGIBLE_COHORT"
    assert not any(
        "2021" in member for member in block.transform_state["reference_history_members"]
    )
    weights, _ = frozen_weights(full_bundle[0].parent / "country_scope.json")
    weighted_base = sum(
        (0.1 + k * 0.001) * weight for k, weight in enumerate(weights.frozen_weight)
    )
    np.testing.assert_allclose(
        block.score.ndvi_global_raw, weighted_base + 0.04, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        block.score.ndvi_global_expected, weighted_base + 0.015, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(block.score.ndvi_global_anomaly, 0.025, atol=1e-12, rtol=0)
    fitted = FullCohortMedianImputer().fit(block.train, fit_row_ids=tuple(train.row_id))
    assert np.isfinite(fitted.transform(block.score).to_numpy()).all()
    baseline = block.train.copy(deep=True)
    observations = full_bundle[2]["observations"].copy()
    observations.loc[observations.local_crop_year.eq(2021), "value"] = 1000
    write_evidence(full_bundle[0], full_bundle[3], observations)
    altered = provider(full_bundle, tmp_path / "altered").materialize(train, score, "1w")
    pd.testing.assert_frame_equal(altered.train, baseline)


def test_quality_failure_keeps_scoring_rows_and_models_missingness(full_bundle, tmp_path):
    manifest, _, tables, ledger = full_bundle
    failed = tables["observations"].geography.eq(US) & tables["observations"].local_crop_year.eq(
        2021
    )
    observations = tables["observations"].copy()
    observations.loc[failed, "quality_pass"] = False
    ids = set(observations.loc[failed, "observation_id"])
    ledger.loc[ledger.expected_observation_id.isin(ids), "resolution"] = "QA_EXCLUDED"
    write_evidence(manifest, ledger, observations)
    train, score = split(full_bundle)
    block = provider(full_bundle, tmp_path).materialize(train, score, "1d")
    assert tuple(block.score.index) == tuple(score.row_id)
    assert block.score.ndvi_global_raw.isna().all()
    assert block.score.ndvi_global_raw_missing.eq(1).all()
    assert np.isfinite(
        FullCohortMedianImputer()
        .fit(block.train, fit_row_ids=tuple(train.row_id))
        .transform(block.score)
        .to_numpy()
    ).all()


@pytest.mark.parametrize(
    "fault", ["processing_error", "lost_request", "lost_evidence", "late_window", "dropped_origin"]
)
def test_resolution_and_enrollment_fail_before_numeric_projection(
    full_bundle, tmp_path, monkeypatch, fault
):
    manifest, _, tables, ledger = full_bundle
    if fault == "processing_error":
        ledger.loc[0, "resolution"] = "PROCESSING_FAILURE"
        reseal(manifest, "source_accounting", ledger)
    elif fault == "lost_request":
        reseal(manifest, "source_accounting", ledger.iloc[1:])
    elif fault == "lost_evidence":
        ledger.loc[0, "evidence_role"] = "resolution_evidence_missing"
        reseal(manifest, "source_accounting", ledger)
    elif fault == "dropped_origin":
        reseal(manifest, "origins", tables["origins"].iloc[1:])
    else:
        observations = tables["observations"].copy()
        observations.loc[0, "observation_end"] = "2021-06-01T00:00:00Z"
        reseal(manifest, "observations", observations)
    original = pd.read_parquet
    observation_path = manifest.parent / "observations.parquet"

    def guarded(path, *args, **kwargs):
        if Path(path) == observation_path and kwargs.get("columns") is None:
            raise AssertionError("numeric values were read before the invalid-source guard")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    with pytest.raises(ProviderError):
        provider(full_bundle, tmp_path)


def test_synthetic_bundle_cannot_claim_real_complete_market_cohort(full_bundle, tmp_path):
    manifest = full_bundle[0]
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["classification"] = "REAL_SOURCE_CANDIDATE"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ProviderError, match="frozen complete market"):
        provider(full_bundle, tmp_path)


def test_missing_source_needs_typed_absence_certificate_and_no_observation(full_bundle, tmp_path):
    manifest, _, tables, ledger = full_bundle
    gone = tables["observations"].geography.eq(US) & tables["observations"].local_crop_year.eq(2021)
    ids = set(tables["observations"].loc[gone, "observation_id"])
    ledger.loc[ledger.expected_observation_id.isin(ids), "resolution"] = "SOURCE_ABSENT"
    write_evidence(manifest, ledger, tables["observations"].loc[~gone])
    train, score = split(full_bundle)
    block = provider(full_bundle, tmp_path).materialize(train, score, "1w")
    assert len(block.score) == len(score) and block.score.ndvi_global_raw_missing.eq(1).all()
    record = json.loads(manifest.read_text(encoding="utf-8"))
    path = manifest.parent / "resolution_evidence_synthetic.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    for row in evidence["records"]:
        if row["resolution"] == "SOURCE_ABSENT":
            row["certificate_type"] = "RETRIEVAL_FAILURE"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    record["artifacts"]["resolution_evidence_synthetic"]["sha256"] = digest(path)
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ProviderError, match="certificate type"):
        provider(full_bundle, tmp_path / "failure_is_not_absence")


def test_nonfinite_reported_measurement_cannot_be_imputed_as_known_missing(full_bundle, tmp_path):
    observations = full_bundle[2]["observations"].copy()
    observations.loc[0, "value"] = np.nan
    reseal(full_bundle[0], "observations", observations)
    with pytest.raises(ProviderError, match="reported measured source"):
        provider(full_bundle, tmp_path)


def test_sensitivity_preserves_input_support_and_enrolled_rows(full_bundle, tmp_path):
    manifest, _, tables, ledger = full_bundle
    observations = tables["observations"].copy()
    excluded = (
        observations.geography.eq(US)
        & observations.local_crop_year.eq(2021)
        & observations.region_id.isin(
            ["SYNTHETIC_STATE_7", "SYNTHETIC_STATE_8", "SYNTHETIC_STATE_9"]
        )
    )
    observations.loc[excluded, "quality_pass"] = False
    ids = set(observations.loc[excluded, "observation_id"])
    ledger.loc[ledger.expected_observation_id.isin(ids), "resolution"] = "QA_EXCLUDED"
    write_evidence(manifest, ledger, observations)
    train, score = split(full_bundle)
    primary = provider(full_bundle, tmp_path / "primary")
    sensitivity = provider(full_bundle, tmp_path / "sensitivity", gate=0.8)
    first = primary.materialize(train, score, "1w")
    second = sensitivity.materialize(train, score, "1w")
    assert first.score.index.equals(second.score.index)
    assert first.score.ndvi_global_raw_missing.eq(0).all()
    assert second.score.ndvi_global_raw_missing.eq(1).all()
    assert (
        sensitivity.support.loc[sensitivity.support.geography.eq(US), "country_coverage_minimum"]
        .eq(0.7)
        .all()
    )
    assert second.transform_state["us_selected_state_coverage_minimum"] == 0.8
