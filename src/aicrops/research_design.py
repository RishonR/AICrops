"""Explicit, separately identified research-design authority for source admission.

The original strict mode remains the default. Retrospective mode requires replay
of the exact directly approved amendment; a caller cannot activate it with a bool.
This authorizes a design only, never source quality or statistical significance.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

RETROSPECTIVE_SHA256 = "07c7d22c9dab57c6c2add826dd6d5ac29c13c7c4d088f001afe4c237037f35d0"
RETROSPECTIVE_STUDY_ID = "AICROPS_RETROSPECTIVE_HLS_V2_20261022"
FULL_COHORT_SHA256 = "a1d34a3c54c3b3590df608cb4cc768d129ca12a25c432577784bdc21c7892f28"
FULL_COHORT_STUDY_ID = "AICROPS_RETROSPECTIVE_HYBRID_FULL_COHORT_20261025"


class DesignError(ValueError):
    """A proposed research design is not the recorded human-approved amendment."""


@dataclass(frozen=True)
class StudyDesign:
    authority_path: Path

    def provenance(self) -> dict:
        """Rehash on every use so a previously loaded object cannot hide mutation."""
        data = self.authority_path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != RETROSPECTIVE_SHA256:
            raise DesignError("retrospective authority differs from approved amendment")
        record = json.loads(data)
        if (
            record["study_id"] != RETROSPECTIVE_STUDY_ID
            or record["mode"] != "RETROSPECTIVE_REPROCESSED"
        ):
            raise DesignError("incorrect retrospective study identity")
        return {
            "study_id": record["study_id"],
            "research_mode": record["mode"],
            "design_authority_sha256": actual,
            "lag_semantics": record["lag_semantics"],
            "historical_delivery_claim_supported": False,
        }


@dataclass(frozen=True)
class FullCohortStudyDesign:
    """Approved hybrid successor; deliberately not an HLS StudyDesign subtype.

    Legacy complete-case admission/fitting cannot accept this object implicitly.
    A compatible full-cohort adapter must explicitly consume this authority.
    """

    authority_path: Path

    def provenance(self) -> dict:
        data = self.authority_path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != FULL_COHORT_SHA256:
            raise DesignError("full-cohort authority differs from approved amendment")
        record = json.loads(data)
        if (
            record["study_id"] != FULL_COHORT_STUDY_ID
            or record["mode"] != "RETROSPECTIVE_HYBRID_FULL_COHORT"
            or record["research_questions_required"] != ["RQ1", "RQ2", "RQ3"]
        ):
            raise DesignError("incorrect full-cohort study or research-question identity")
        dependencies = {
            self.authority_path.with_name("approved_proposal.md"): record[
                "approved_proposal_sha256"
            ],
            self.authority_path.with_name("pre_approval_record.json"): record[
                "pre_approval_record_sha256"
            ],
            self.authority_path.with_name("research_questions.json"): record[
                "research_questions_sha256"
            ],
            **{Path(path): digest for path, digest in record["parent_sha256"].items()},
        }
        for path, expected in dependencies.items():
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise DesignError("full-cohort authority dependency unavailable") from error
            if digest != expected:
                raise DesignError("full-cohort authority dependency changed")
        return {
            "study_id": record["study_id"],
            "research_mode": record["mode"],
            "design_authority_sha256": actual,
            "lag_semantics": record["lag_semantics"],
            "historical_delivery_claim_supported": False,
            "question_registry_sha256": record["research_questions_sha256"],
            "enrollment_policy": "FULL_ORIGINAL_MARKET_ELIGIBLE_COHORT",
            "satellite_column_count": 24,
        }


def design_provenance(design: StudyDesign | None) -> dict:
    if design is None:
        return {
            "study_id": "ORIGINAL_FROZEN_HISTORICAL_AVAILABILITY",
            "research_mode": "STRICT_HISTORICAL_AVAILABILITY",
            "design_authority_sha256": None,
            "lag_semantics": "ACTUAL_INFORMATION_AVAILABILITY_CUTOFF",
            # A strict gate is necessary, but alone does not verify historical delivery.
            "historical_delivery_claim_supported": False,
        }
    if not isinstance(design, StudyDesign):
        raise DesignError("retrospective mode requires the recorded StudyDesign authority")
    return design.provenance()
