"""Checksum-bound canonical regional inputs to fold-local M3 feature artifacts.

This adapter computes features from supplied measurements; it does not acquire
imagery or certify physical source/calendar validity. Those upstream records must
be independently admitted before a real run can be promoted from candidate status.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .m3_training import META, FeatureBlock, frame_sha
from .observation_windows import observation_cutoff
from .regional_expectations import HISTORY_COLUMNS, SCORE_COLUMNS, fold_expectations
from .regional_global_features import REGIONAL_COLUMNS, SUPPORT_COLUMNS, aggregate_regional_global
from .research_design import StudyDesign, design_provenance
from .satellite_admission import INDICES, LAG_DAYS, frozen_weights

SCOPE_SHA = "ba651534699e643acdb5b71c3c56684b4aa83fe0575b00f744c5e614a7f2189f"
KEYS = ["row_id", "geography", "region_id", "crop_system", "index"]
REQUEST_COLUMNS = [
    *KEYS,
    "satellite_lag",
    "expected_observation_id",
    "crop_stage",
    "local_crop_year",
]
OBS_ID_COLUMNS = [
    "observation_id",
    "index",
    "geography",
    "region_id",
    "crop_system",
    "crop_stage",
    "local_crop_year",
    "observation_end",
    "availability_timestamp",
    "quality_pass",
    "source_sha256",
    "calendar_sha256",
    "mask_sha256",
]
OBS_COLUMNS = [*OBS_ID_COLUMNS, "value"]
CALENDAR_FLAG = "calendar_assignment_resolved"
REQUEST_COLUMNS_V2 = [*REQUEST_COLUMNS, CALENDAR_FLAG]
OBS_ID_COLUMNS_V2 = [*OBS_ID_COLUMNS, CALENDAR_FLAG]
OBS_COLUMNS_V2 = [*OBS_ID_COLUMNS_V2, "value"]


class ProviderError(ValueError):
    """Input identity, authority or chronological reference scope is inconsistent."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RegionalFeatureProvider:
    """Replay a separately sealed canonical bundle at every inner/outer fit.

    Caller supplies the independently recorded manifest checksum. Input schemas
    are outcome-free. Saved transform sidecars remain engineering artifacts until
    the real source, population and methods admission gates are independently met.
    """

    def __init__(
        self,
        manifest: Path,
        expected_sha256: str,
        transform_root: Path,
        *,
        design: StudyDesign | None = None,
    ):
        self.path, self.sha, self.transform_root = (
            manifest.resolve(),
            expected_sha256,
            transform_root,
        )
        self.design = design
        self.context = self._design_provenance()
        if digest(self.path) != self.sha:
            raise ProviderError("independently sealed source manifest checksum mismatch")
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("schema")
            not in ("aicrops-regional-canonical-input-v1", "aicrops-regional-canonical-input-v2")
            or self.manifest.get("study_design") != self.context
            or self.manifest.get("classification")
            not in ("SYNTHETIC_TEST_ONLY", "REAL_SOURCE_CANDIDATE")
        ):
            raise ProviderError("canonical candidate schema and exact study identity required")
        self.calendar_nullable = self.manifest["schema"].endswith("-v2")
        if self.calendar_nullable and self.manifest.get("calendar_missingness_policy") != (
            "KEEP_ADMITTED_RAW_MASK_EXPECTATION_AND_ANOMALY"
        ):
            raise ProviderError("explicit unresolved-calendar missingness policy required")
        self.files = {}
        for role, entry in self.manifest["artifacts"].items():
            path = (self.path.parent / entry["path"]).resolve()
            if not path.is_relative_to(self.path.parent) or not path.is_file():
                raise ProviderError("bundle artifact escapes source directory or is missing")
            self.files[role] = path
        required = {
            "origins",
            "support",
            "requests",
            "observations",
            "country_scope",
            "source_quality_authority",
            "calendar_authority",
            "mask_authority",
            "support_authority",
            "source_lineage",
        }
        if not required.issubset(self.files):
            raise ProviderError(
                "source, mask, calendar, support and source-quality artifacts required"
            )
        self._verify()
        if digest(self.files["country_scope"]) != SCOPE_SHA:
            raise ProviderError("country scope differs from original fixed 28-country authority")
        self.weights, self.selected_share = frozen_weights(self.files["country_scope"])
        self.origins = self._table("origins", META)
        self._metadata(self.origins)
        self.support = self._table("support", SUPPORT_COLUMNS)
        request_columns = REQUEST_COLUMNS_V2 if self.calendar_nullable else REQUEST_COLUMNS
        observation_columns = OBS_COLUMNS_V2 if self.calendar_nullable else OBS_COLUMNS
        identity_columns = OBS_ID_COLUMNS_V2 if self.calendar_nullable else OBS_ID_COLUMNS
        self.requests = self._table("requests", request_columns)
        if not self.calendar_nullable:
            self.requests[CALENDAR_FLAG] = True
        # Reject future observation identities before reading numerical measurements.
        identities = self._table("observations", observation_columns, columns=identity_columns)
        if not self.calendar_nullable:
            identities[CALENDAR_FLAG] = True
        self._observation_identities(identities)
        self.observations = self._table("observations", observation_columns)
        if not self.calendar_nullable:
            self.observations[CALENDAR_FLAG] = True
        self._calendar_identities(self.requests)
        if self.requests.duplicated([*KEYS, "satellite_lag"]).any():
            raise ProviderError("complete unique exact regional requests required")
        if (
            not self.requests.satellite_lag.isin(LAG_DAYS).all()
            or not self.requests["index"].isin(INDICES).all()
        ):
            raise ProviderError("unapproved index or observation-cutoff lag")
        self.observations["value"] = pd.to_numeric(self.observations.value, errors="raise")
        if np.isinf(self.observations.value).any():
            raise ProviderError("infinite regional source measurement")
        for column in ("observation_end", "availability_timestamp"):
            self.observations[column] = pd.to_datetime(self.observations[column], utc=True)
        # The exact full support x four indices x four lags must be predeclared.
        expected = (
            self.support[["row_id", "geography", "region_id", "crop_system"]]
            .merge(pd.DataFrame({"index": INDICES}), how="cross")
            .merge(pd.DataFrame({"satellite_lag": list(LAG_DAYS)}), how="cross")
        )
        membership = expected.merge(
            self.requests,
            on=[*KEYS, "satellite_lag"],
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not membership._merge.eq("both").all() or set(self.support.row_id) != set(
            self.origins.row_id
        ):
            raise ProviderError("requests differ from independently declared complete support")
        self._verify()

    def _table(
        self, role: str, schema: list[str], columns: list[str] | None = None
    ) -> pd.DataFrame:
        path = self.files[role]
        if set(pq.read_schema(path).names) != set(schema):
            raise ProviderError(f"exact outcome-free {role} schema required")
        return pd.read_parquet(path, columns=columns)

    def _verify(self) -> None:
        if digest(self.path) != self.sha or self._design_provenance() != self.context:
            raise ProviderError("manifest or design authority changed after sealing")
        for role, path in self.files.items():
            if digest(path) != self.manifest["artifacts"][role]["sha256"]:
                raise ProviderError(f"sealed source artifact checksum drift: {role}")

    def _design_provenance(self):
        return design_provenance(self.design)

    def _expectations(self, history, scores, *, fit_cutoff):
        return fold_expectations(history, scores, fit_cutoff=fit_cutoff, design=self.design)

    def _aggregate(self, support, regional):
        return aggregate_regional_global(
            support,
            regional,
            self.weights,
            selected_global_production_share=self.selected_share,
            design=self.design,
        )

    def _implementation_files(self):
        return ()

    def _extra_state(self):
        return {}

    @staticmethod
    def _metadata(frame: pd.DataFrame) -> None:
        if (
            set(frame) != set(META)
            or frame.empty
            or frame.isna().any().any()
            or frame.row_id.duplicated().any()
        ):
            raise ProviderError("exact unique outcome-free fit metadata required")
        frame["feature_cutoff"] = pd.to_datetime(frame.feature_cutoff, utc=True, errors="raise")
        frame["target_end"] = pd.to_datetime(frame.target_end, utc=True, errors="raise")
        if (
            not frame.season.isin(range(2017, 2025)).all()
            or not frame.feature_cutoff.dt.year.eq(frame.season).all()
            or not frame.horizon_weeks.isin([1, 2, 4]).all()
            or not frame.target_end.gt(frame.feature_cutoff).all()
        ):
            raise ProviderError(
                "development-only forward forecast identities required; terminal refused"
            )

    def _optional_observation_metadata(self):
        return ()

    def _calendar_identities(self, frame: pd.DataFrame) -> None:
        nullable = ["crop_stage", "local_crop_year"]
        optional = [name for name in self._optional_observation_metadata() if name in frame]
        if (
            frame.drop(columns=[*nullable, *optional]).isna().any().any()
            or not frame[CALENDAR_FLAG].map(lambda v: isinstance(v, (bool, np.bool_))).all()
        ):
            raise ProviderError("complete identities and actual boolean calendar status required")
        resolved = frame[CALENDAR_FLAG]
        if (
            frame.loc[resolved, nullable].isna().any().any()
            or frame.loc[~resolved, nullable].notna().any().any()
        ):
            raise ProviderError(
                "resolved calendars need identities; unresolved calendars must not invent them"
            )
        years = pd.to_numeric(frame.loc[resolved, "local_crop_year"], errors="raise")
        if not years.between(2016, 2024).all() or not years.eq(years.round()).all():
            raise ProviderError("invalid resolved development local crop year")

    def _observation_identities(self, frame: pd.DataFrame) -> None:
        self._calendar_identities(frame)
        if frame.duplicated(["observation_id", "index"]).any():
            raise ProviderError("complete unique canonical source observation identities required")
        end = pd.to_datetime(frame.observation_end, utc=True, errors="raise")
        available = pd.to_datetime(frame.availability_timestamp, utc=True, errors="raise")
        if (
            not end.dt.year.between(2016, 2024).all()
            or (available.notna() & available.lt(end)).any()
            or (
                available.isna().any()
                and "availability_timestamp" not in self._optional_observation_metadata()
            )
            or not frame["index"].isin(INDICES).all()
            or not frame.quality_pass.map(lambda x: isinstance(x, (bool, np.bool_))).all()
        ):
            raise ProviderError(
                "invalid completed source window, crop-year identity or quality flag"
            )
        for column, role in (
            ("calendar_sha256", "calendar_authority"),
            ("mask_sha256", "mask_authority"),
            ("source_sha256", "source_lineage"),
        ):
            if not frame[column].eq(self.manifest["artifacts"][role]["sha256"]).all():
                raise ProviderError(f"observation {column} differs from sealed authority")

    def materialize(self, train: pd.DataFrame, score: pd.DataFrame, lag: str) -> FeatureBlock:
        self._verify()
        train, score = train.copy(), score.copy()
        for frame in (train, score):
            self._metadata(frame)
        if (
            lag not in LAG_DAYS
            or set(train.row_id) & set(score.row_id)
            or train.season.max() >= score.season.min()
            or not train.target_end.lt(score.feature_cutoff.min()).all()
            or train.horizon_weeks.nunique() != 1
            or score.horizon_weeks.nunique() != 1
            or train.horizon_weeks.iloc[0] != score.horizon_weeks.iloc[0]
        ):
            raise ProviderError("disjoint chronological same-horizon purged fit required")
        metadata = pd.concat([train, score], ignore_index=True)
        originals = self.origins.set_index("row_id")
        if not set(metadata.row_id).issubset(originals.index):
            raise ProviderError("fit contains origins absent from independently sealed metadata")
        aligned = originals.loc[metadata.row_id].reset_index()[META]
        if frame_sha(aligned.reset_index(drop=True)) != frame_sha(
            metadata[META].reset_index(drop=True)
        ):
            raise ProviderError("caller changed sealed origin dates or identities")
        requests = self.requests.loc[
            self.requests.row_id.isin(metadata.row_id) & self.requests.satellite_lag.eq(lag)
        ].copy()
        requests = requests.merge(
            metadata[["row_id", "feature_cutoff"]], on="row_id", validate="many_to_one"
        )
        requests["allowed_cutoff"] = [
            observation_cutoff(origin, lag) for origin in requests.feature_cutoff
        ]
        obs = self.observations.rename(columns={"observation_id": "expected_observation_id"})
        joined = requests.merge(
            obs,
            on=["expected_observation_id", "index"],
            how="left",
            suffixes=("", "_observed"),
            validate="many_to_one",
            indicator=True,
        )
        for field in (
            "geography",
            "region_id",
            "crop_system",
            "crop_stage",
            "local_crop_year",
            CALENDAR_FLAG,
        ):
            left, right = joined[field], joined[f"{field}_observed"]
            same = (left.eq(right) | (left.isna() & right.isna())).fillna(False)
            mismatch = joined._merge.eq("both") & ~same
            if mismatch.any():
                raise ProviderError(
                    "exact requested window has conflicting crop/calendar/support identity"
                )
        joined["exclusion_reason"] = ""
        checks = [
            (joined._merge.ne("both"), "NO_EXACT_EXPECTED_WINDOW"),
            (joined.quality_pass.ne(True), "SOURCE_QUALITY_FAILED"),
            (~np.isfinite(joined.value), "NONFINITE_SOURCE_VALUE"),
            (joined.observation_end.ge(joined.allowed_cutoff), "WINDOW_AFTER_CUTOFF"),
        ]
        if self.design is None:
            checks.append(
                (joined.availability_timestamp.gt(joined.allowed_cutoff), "PRODUCT_AFTER_CUTOFF")
            )
        for mask, reason in checks:
            joined.loc[mask & joined.exclusion_reason.eq(""), "exclusion_reason"] = reason
        joined["source_eligible"] = joined.exclusion_reason.eq("")
        joined["expectation_exclusion_reason"] = np.where(
            joined[CALENDAR_FLAG], "", "CALENDAR_UNRESOLVED"
        )
        joined.loc[~joined.source_eligible, "value"] = np.nan
        # Region IDs must be globally unique for expectations, even when source
        # providers reuse local names such as 'north' in several countries.
        joined["expectation_region"] = [
            json.dumps([g, r]) for g, r in zip(joined.geography, joined.region_id, strict=True)
        ]
        joined["history_id"] = [
            json.dumps([o, i])
            for o, i in zip(joined.expected_observation_id, joined["index"], strict=True)
        ]
        joined["score_id"] = [
            json.dumps([r, g, s, c, i])
            for r, g, s, c, i in joined[KEYS].itertuples(index=False, name=None)
        ]
        history = joined.loc[
            joined.row_id.isin(train.row_id) & joined.source_eligible & joined[CALENDAR_FLAG]
        ].drop_duplicates("history_id")
        history = history.drop(columns="region_id").rename(
            columns={"expectation_region": "region_id"}
        )[HISTORY_COLUMNS]
        all_scoring = joined.drop(columns="region_id").rename(
            columns={"expectation_region": "region_id"}
        )[SCORE_COLUMNS]
        scoring = all_scoring.loc[joined[CALENDAR_FLAG]]
        if scoring.empty:
            transformed = scoring.assign(
                expected_condition=np.nan,
                condition_anomaly=np.nan,
                expected_condition_missing=1,
                reference_crop_year_count=0,
                reference_crop_years="[]",
                reference_observation_count=0,
                expectation_status="CALENDAR_UNRESOLVED",
                **self.context,
            )
            references = pd.DataFrame(
                columns=[
                    "score_id",
                    "history_id",
                    "reference_local_crop_year",
                    "reference_value",
                    "reference_observation_end",
                    "reference_product_available_at",
                    *self.context,
                    "fit_cutoff",
                    "used_in_mean",
                ]
            )
        else:
            transformed, references = self._expectations(
                history, scoring, fit_cutoff=score.feature_cutoff.min()
            )
        unresolved = all_scoring.loc[~joined[CALENDAR_FLAG]].assign(
            expected_condition=np.nan,
            condition_anomaly=np.nan,
            expected_condition_missing=1,
            reference_crop_year_count=0,
            reference_crop_years="[]",
            reference_observation_count=0,
            expectation_status="CALENDAR_UNRESOLVED",
            **self.context,
        )
        if not unresolved.empty:
            transformed = (
                unresolved.copy()
                if transformed.empty
                else pd.concat([transformed, unresolved], ignore_index=True)
            )
        values = joined[KEYS + ["score_id", "source_eligible"]].merge(
            transformed.drop(
                columns=["region_id", "crop_system", "crop_stage", "index", "local_crop_year"]
            ),
            on="score_id",
            validate="one_to_one",
        )
        support = self.support.loc[self.support.row_id.isin(metadata.row_id)]
        features, countries, global_audit = self._aggregate(support, values[REGIONAL_COLUMNS])
        state = {
            "classification": "CANONICAL_ADAPTER_CANDIDATE_NOT_SOURCE_CERTIFICATION",
            "input_classification": self.manifest["classification"],
            "input_schema": self.manifest["schema"],
            "raw_eligibility_requires_calendar_resolution": False,
            "expected_features_require_resolved_calendar": True,
            "unresolved_calendar_region_index_requests": int((~joined[CALENDAR_FLAG]).sum()),
            "study_design": self.context,
            "source_manifest_sha256": self.sha,
            "lag": lag,
            "fit_train_metadata_sha256": frame_sha(train),
            "fit_score_metadata_sha256": frame_sha(score),
            "reference_history_members": sorted(history.history_id.tolist()),
            "feature_matrix_sha256": frame_sha(features),
            "code_sha256": {
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).with_name("regional_expectations.py"),
                    Path(__file__).with_name("regional_global_features.py"),
                    Path(__file__).with_name("research_design.py"),
                    Path(__file__).with_name("satellite_admission.py"),
                    Path(__file__).with_name("observation_windows.py"),
                    Path(__file__).with_name("m3_training.py"),
                    *self._implementation_files(),
                )
            },
            **self._extra_state(),
        }
        key = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        destination = self.transform_root / key
        self._verify()
        if not destination.exists():
            staging = destination.with_name(f".{key}.staging")
            staging.mkdir(parents=True, exist_ok=False)
            for name, frame in {
                "features": features,
                "source_admission": joined.drop(columns="_merge"),
                "references": references,
                "country_audit": countries,
                "global_audit": global_audit,
            }.items():
                frame.to_parquet(staging / f"{name}.parquet", index=name == "features")
            inventory = {p.name: digest(p) for p in staging.iterdir()}
            (staging / "manifest.json").write_text(
                json.dumps({"state": state, "output_sha256": inventory}, indent=2) + "\n"
            )
            staging.rename(destination)
        saved = json.loads((destination / "manifest.json").read_text())
        if saved["state"] != state:
            raise ProviderError("immutable transform state mismatch")
        if {
            p.name for p in destination.iterdir() if p.is_file() and p.name != "manifest.json"
        } != set(saved["output_sha256"]):
            raise ProviderError("immutable transform inventory differs from manifest")
        for name, expected in saved["output_sha256"].items():
            if digest(destination / name) != expected:
                raise ProviderError("saved transform artifact checksum drift")
        state["transform_manifest"] = str((destination / "manifest.json").resolve())
        state["transform_manifest_sha256"] = digest(destination / "manifest.json")
        return FeatureBlock(
            features.loc[train.row_id],
            features.loc[score.row_id],
            tuple(train.row_id),
            self.sha,
            state,
        )
