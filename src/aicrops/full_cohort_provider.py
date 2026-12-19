"""Full-cohort canonical candidate with exhaustive reported source resolution.

Typed resolution evidence and hashes do not replace independent physical source
admission. This adapter never promotes a dataset or model to a scientific result.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .full_cohort_features import aggregate_full_cohort
from .observation_windows import observation_cutoff
from .regional_expectations import _fold_expectations
from .regional_feature_provider import (
    KEYS,
    OBS_COLUMNS_V2,
    OBS_ID_COLUMNS_V2,
    REQUEST_COLUMNS_V2,
    ProviderError,
    RegionalFeatureProvider,
    digest,
)
from .research_design import FullCohortStudyDesign

META = ["row_id", "season", "feature_cutoff", "target_end", "horizon_weeks"]
ORIGINAL_ENROLLMENT_SHA256 = "c687c082c2d98724e386e8581f0b5006744fdc9c383755215a222a3b2f952da7"
ACCOUNT_KEYS = [*KEYS, "satellite_lag", "expected_observation_id"]
ACCOUNT_COLUMNS = [*ACCOUNT_KEYS, "resolution", "evidence_role"]
CERTIFICATE_TYPES = {
    "MEASURED": "INDEPENDENT_MEASUREMENT_REPLAY",
    "QA_EXCLUDED": "INDEPENDENT_QA_EXCLUSION_REPLAY",
    "SOURCE_ABSENT": "COMPLETE_SOURCE_ABSENCE_CERTIFICATE",
}
CERTIFICATE_COLUMNS = {"observation_id", "index", "resolution", "certificate_type", "source_sha256"}
UNKNOWN_AVAILABILITY_POLICY = "UNKNOWN_REPROCESSING_AVAILABILITY_NO_HISTORICAL_DELIVERY_CLAIM"


class FullCohortFeatureProvider(RegionalFeatureProvider):
    """Preserve enrolled rows, require resolution/evidence for every request.

    Source-absence/QA certificates are reported evidence, independently replayed
    upstream before a real run can be admitted. Numeric features stay scientific
    NaN here; model-only imputation belongs inside each subsequent exact fit.
    """

    def __init__(
        self,
        manifest,
        expected_sha256,
        transform_root,
        *,
        design: FullCohortStudyDesign,
        us_coverage_minimum=0.7,
    ):
        if not isinstance(design, FullCohortStudyDesign):
            raise ProviderError("approved full-cohort authority required")
        manifest = Path(manifest)
        if digest(manifest) != expected_sha256:
            raise ProviderError("independently sealed full-cohort manifest checksum mismatch")
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            record.get("schema") != "aicrops-regional-canonical-input-v2"
            or record.get("cohort_policy") != "FULL_ORIGINAL_MARKET_ELIGIBLE_COHORT"
            or record.get("source_accounting_policy") != "NO_UNRESOLVED_PROCESSING"
            or us_coverage_minimum not in (0.7, 0.8, 0.9)
            or record.get("availability_metadata_policy") not in (None, UNKNOWN_AVAILABILITY_POLICY)
        ):
            raise ProviderError(
                "explicit full-cohort, nullable-calendar and source-resolution policy required"
            )
        self.us_coverage_minimum = us_coverage_minimum
        self._source_resolution_fully_checked = False
        super().__init__(manifest, expected_sha256, transform_root, design=design)

    def _design_provenance(self):
        return self.design.provenance()

    def _optional_observation_metadata(self):
        if (
            self.manifest.get("availability_metadata_policy") == UNKNOWN_AVAILABILITY_POLICY
            and self.context["research_mode"] == "RETROSPECTIVE_HYBRID_FULL_COHORT"
            and self.context["lag_semantics"] == "OBSERVATION_CUTOFF_NOT_HISTORICAL_DELIVERY"
        ):
            return ("availability_timestamp",)
        return ()

    def _verify(self):
        super()._verify()
        self._verify_source_resolution()

    def _verify_source_resolution(self):
        # The parent rehashes every immutable bundle artifact before this call.
        # Reuse semantic validation only after both identity and numeric checks
        # completed; constructor's first call has not loaded values yet.
        if getattr(self, "_source_resolution_fully_checked", False):
            return
        if "market_origin_authority" not in self.files:
            raise ProviderError("independent complete market-origin authority required")
        market_path = self.files["market_origin_authority"]
        if (
            self.manifest["classification"] == "REAL_SOURCE_CANDIDATE"
            and digest(market_path) != ORIGINAL_ENROLLMENT_SHA256
        ):
            raise ProviderError("real origin authority differs from frozen complete market cohort")
        market = pd.read_csv(market_path)
        metadata = self._table("origins", META)
        for frame in (market, metadata):
            if set(frame) != set(META):
                raise ProviderError("exact outcome-free market-origin authority schema required")
            if any(
                pd.Timestamp(v).tzinfo is None
                for name in ("feature_cutoff", "target_end")
                for v in frame[name]
            ):
                raise ProviderError("aware original cohort timestamps required")
            self._metadata(frame)
            for name in ("feature_cutoff", "target_end"):
                frame[name] = frame[name].dt.as_unit("ns")
            for name in ("season", "horizon_weeks"):
                frame[name] = frame[name].astype("int64")
        if (
            self.manifest["classification"] == "SYNTHETIC_TEST_ONLY"
            and not market.row_id.str.startswith("SYNTHETIC_").all()
        ):
            raise ProviderError(
                "synthetic origin authority must contain only labelled synthetic rows"
            )
        if (
            not metadata.sort_values("row_id")[META]
            .reset_index(drop=True)
            .equals(market.sort_values("row_id")[META].reset_index(drop=True))
        ):
            raise ProviderError("canonical origins differ from complete market-origin authority")
        if "source_accounting" not in self.files:
            raise ProviderError("complete source-accounting artifact required")
        ledger = self._table("source_accounting", ACCOUNT_COLUMNS)
        requests = self._table("requests", REQUEST_COLUMNS_V2)
        if (
            ledger.empty
            or ledger.isna().any().any()
            or ledger.duplicated(ACCOUNT_KEYS).any()
            or not ledger.resolution.isin(CERTIFICATE_TYPES).all()
        ):
            raise ProviderError("unresolved processing or incomplete/duplicate source resolution")
        membership = requests[ACCOUNT_KEYS].merge(
            ledger, how="outer", on=ACCOUNT_KEYS, indicator=True, validate="one_to_one"
        )
        if not membership._merge.eq("both").all():
            raise ProviderError("source ledger differs from every exact enrolled request")
        if ledger.groupby(["expected_observation_id", "index"]).resolution.nunique().gt(1).any():
            raise ProviderError("one source identity has conflicting resolution")
        identities = self._table("observations", OBS_COLUMNS_V2, columns=OBS_ID_COLUMNS_V2)
        self._observation_identities(identities)
        obs = identities.set_index(["observation_id", "index"])
        observation_keys = set(obs.index)
        reported_keys = set(
            map(
                tuple,
                ledger.loc[
                    ledger.resolution.ne("SOURCE_ABSENT"), ["expected_observation_id", "index"]
                ]
                .drop_duplicates()
                .to_numpy(),
            )
        )
        if observation_keys != reported_keys:
            raise ProviderError("measured/QA source identities differ from canonical observations")
        evidence_rows = {}
        for role in sorted(ledger.evidence_role.unique()):
            if not role.startswith("resolution_evidence_") or role not in self.files:
                raise ProviderError("source resolution needs a sealed evidence artifact")
            certificate = json.loads(self.files[role].read_text(encoding="utf-8"))
            if (
                certificate.get("schema") != "aicrops-source-resolution-certificate-v1"
                or certificate.get("classification") != self.manifest["classification"]
                or not isinstance(certificate.get("records"), list)
            ):
                raise ProviderError("typed matching-classification source evidence required")
            for entry in certificate["records"]:
                if set(entry) != CERTIFICATE_COLUMNS:
                    raise ProviderError("exact outcome-free source certificate fields required")
                resolution = entry["resolution"]
                if (
                    resolution not in CERTIFICATE_TYPES
                    or entry["certificate_type"] != CERTIFICATE_TYPES[resolution]
                    or entry["source_sha256"]
                    != self.manifest["artifacts"]["source_lineage"]["sha256"]
                ):
                    raise ProviderError("source certificate type or lineage binding differs")
                key = (role, entry["observation_id"], entry["index"])
                if key in evidence_rows:
                    raise ProviderError("duplicate source certificate identity")
                evidence_rows[key] = resolution
        unique_evidence = ledger[
            ["expected_observation_id", "index", "resolution", "evidence_role"]
        ].drop_duplicates()
        for row in unique_evidence.itertuples(index=False):
            key = (row.expected_observation_id, row.index)
            if evidence_rows.get((row.evidence_role, *key)) != row.resolution:
                raise ProviderError("resolution lacks exact matching certificate")
            if row.resolution == "SOURCE_ABSENT":
                if key in observation_keys:
                    raise ProviderError("certified absent source cannot have an observation row")
            elif bool(obs.loc[key, "quality_pass"]) != (row.resolution == "MEASURED"):
                raise ProviderError("measured/QA resolution contradicts observation quality")
        cutoff_keys = (
            requests[["row_id", "satellite_lag"]]
            .drop_duplicates()
            .merge(metadata[["row_id", "feature_cutoff"]], on="row_id", validate="many_to_one")
        )
        # Calendar-week offsets must retain Chicago DST semantics. Calculate the
        # existing helper once per origin/lag, not once per region/index request.
        cutoff_keys["allowed_cutoff"] = [
            observation_cutoff(row.feature_cutoff, row.satellite_lag)
            for row in cutoff_keys.itertuples(index=False)
        ]
        timing = requests.merge(
            cutoff_keys[["row_id", "satellite_lag", "allowed_cutoff"]],
            on=["row_id", "satellite_lag"],
            validate="many_to_one",
        ).merge(
            identities[["observation_id", "index", "observation_end"]],
            left_on=["expected_observation_id", "index"],
            right_on=["observation_id", "index"],
            how="left",
            validate="many_to_one",
        )
        ends = pd.to_datetime(timing.observation_end, utc=True)
        if (ends.notna() & ends.ge(timing.allowed_cutoff)).any():
            raise ProviderError("wrong/future source window is unresolved, not imputable absence")
        if hasattr(self, "observations"):
            values = self.observations.set_index(["observation_id", "index"]).value
            measured = ledger.loc[
                ledger.resolution.eq("MEASURED"), ["expected_observation_id", "index"]
            ].drop_duplicates()
            if any(not np.isfinite(values.loc[tuple(key)]) for key in measured.to_numpy()):
                raise ProviderError("reported measured source has nonfinite numeric value")
            self._source_resolution_fully_checked = True
        self._resolution_count = len(ledger)

    def _expectations(self, history, scores, *, fit_cutoff):
        return _fold_expectations(
            history,
            scores,
            fit_cutoff=fit_cutoff,
            minimum_crop_years=3,
            provenance=self.context,
            retrospective=True,
            allow_unknown_availability=bool(self._optional_observation_metadata()),
        )

    def _aggregate(self, support, regional):
        # Sensitivities change the approved gate, not the sealed source weights
        # or origin membership. Keep the input support table unchanged.
        if (
            not support.loc[
                support.geography.eq("United States of America"), "country_coverage_minimum"
            ]
            .eq(0.7)
            .all()
        ):
            raise ProviderError("canonical US support must declare approved primary 70% gate")
        support = support.copy()
        support.loc[
            support.geography.eq("United States of America"), "country_coverage_minimum"
        ] = self.us_coverage_minimum
        return aggregate_full_cohort(
            support,
            regional,
            self.weights,
            selected_global_production_share=self.selected_share,
            design=self.design,
            us_coverage_minimum=self.us_coverage_minimum,
        )

    def _implementation_files(self):
        return (Path(__file__), Path(__file__).with_name("full_cohort_features.py"))

    def _extra_state(self):
        return {
            "cohort_policy": "FULL_ORIGINAL_MARKET_ELIGIBLE_COHORT",
            "source_resolution_request_count": self._resolution_count,
            "source_accounting_sha256": digest(self.files["source_accounting"]),
            "market_origin_authority_sha256": digest(self.files["market_origin_authority"]),
            "physical_source_admission": "REQUIRES_SEPARATE_INDEPENDENT_REPLAY",
            "us_selected_state_coverage_minimum": self.us_coverage_minimum,
            "availability_metadata_policy": self.manifest.get("availability_metadata_policy"),
        }
