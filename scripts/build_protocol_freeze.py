"""Build the deterministic AICrops pre-analysis protocol-freeze package.

The builder only reads a supplied FAOSTAT bulk archive and writes the protocol
package. It does not read market returns, prediction outputs, model metrics, or
any live Phase 4B/Prithvi cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "protocol_freeze"
DOCS = ROOT / "docs"
YEARS = ("2012", "2013", "2014", "2015", "2016")
# FAOSTAT aggregate/reporting rows that would otherwise double count countries.
# 351 is the aggregate "China" row; mainland China (41) is the country record.
AGGREGATE_AREA_CODES = {"15", "51", "62", "186", "206", "228", "248", "351"}


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def digest_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(name: str, value: Any) -> Path:
    path = OUT / name
    path.write_bytes(canonical_bytes(value))
    return path


def git_identity() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(args, cwd=ROOT, text=True).strip()

    return {"head": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current"), "dirty_paths": run("git", "status", "--porcelain").splitlines()}


def extract_faostat(zip_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"FAOSTAT bulk archive is required: {zip_path}")
    source_sha = digest_path(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        normalized = next(name for name in archive.namelist() if name.endswith("Normalized).csv"))
        values: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(dict)
        with archive.open(normalized) as raw:
            rows = (line.decode("utf-8-sig") for line in raw)
            for row in csv.DictReader(rows):
                if (
                    row["Item"] != "Maize (corn)"
                    or row["Year"] not in YEARS
                    or row["Element"] not in {"Production", "Area harvested"}
                    or not row["Value"]
                    or row["Area Code"] in AGGREGATE_AREA_CODES
                    or int(row["Area Code"]) >= 5000
                ):
                    continue
                values[(row["Area Code"], row["Area"])][(row["Element"], row["Year"])] = float(row["Value"])

    result: list[dict[str, Any]] = []
    for (code, area), value in values.items():
        if not all((element, year) in value for element in ("Production", "Area harvested") for year in YEARS):
            continue
        production = sum(value[("Production", year)] for year in YEARS) / len(YEARS)
        harvested = sum(value[("Area harvested", year)] for year in YEARS) / len(YEARS)
        if production <= 0 or harvested <= 0:
            continue
        result.append(
            {
                "faostat_area_code": code,
                "country": area,
                "mean_production_tonnes": production,
                "mean_harvested_area_hectares": harvested,
            }
        )
    result.sort(key=lambda row: (row["country"], int(row["faostat_area_code"])))
    source = {
        "provider": "FAOSTAT",
        "dataset": "Production: Crops and livestock products (QCL)",
        "bulk_url": "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data_(Normalized).zip",
        "retrieved_utc": "2026-09-03T00:00:00Z",
        "archive_bytes": zip_path.stat().st_size,
        "archive_sha256": source_sha,
        "archive_member": normalized,
        "item": "Maize (corn)",
        "elements": ["Production", "Area harvested"],
        "baseline_years": list(YEARS),
        "unit_production": "t",
        "unit_harvested_area": "ha",
        "aggregate_exclusion_policy": {
            "description": "Use country records only and exclude FAOSTAT aggregate/reporting rows to prevent denominator double counting.",
            "excluded_faostat_area_codes": sorted(AGGREGATE_AREA_CODES, key=int),
            "china_rule": "Exclude aggregate China (351); retain China, mainland (41).",
        },
    }
    return result, source


def build_scope(rows: list[dict[str, Any]], source: dict[str, Any]) -> dict[str, Any]:
    total = sum(row["mean_production_tonnes"] for row in rows)
    for row in rows:
        production_share = row["mean_production_tonnes"] / total
        # Harvested maize area is a target-blind proxy for crop-support HLS burden.
        # The 1 Mha floor represents fixed country-level boundary/mask/catalogue
        # setup burden and prevents tiny high-yield countries dominating the queue.
        cost_area = max(row["mean_harvested_area_hectares"], 1_000_000.0)
        row["global_production_share"] = production_share
        row["estimated_cost_hectare_equivalent"] = cost_area
        row["efficiency_score"] = production_share / (cost_area / 1_000_000.0)
    ranked = sorted(rows, key=lambda row: (-row["efficiency_score"], row["country"], int(row["faostat_area_code"])))
    coverage = 0.0
    selected_codes: set[str] = set()
    curve: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked, start=1):
        coverage += row["global_production_share"]
        included = coverage <= 0.90 or not selected_codes
        # Once below 90%, the row that crosses 90% must be included.
        if coverage - row["global_production_share"] < 0.90:
            included = True
        if included:
            selected_codes.add(row["faostat_area_code"])
        curve.append(
            {
                "rank": rank,
                "faostat_area_code": row["faostat_area_code"],
                "country": row["country"],
                "mean_production_tonnes": row["mean_production_tonnes"],
                "mean_harvested_area_hectares": row["mean_harvested_area_hectares"],
                "global_production_share": row["global_production_share"],
                "estimated_cost_hectare_equivalent": row["estimated_cost_hectare_equivalent"],
                "efficiency_score": row["efficiency_score"],
                "cumulative_production_share": coverage,
                "primary_selected": included,
            }
        )
    selected = [row for row in curve if row["primary_selected"]]
    return {
        "schema": "aicrops-global-country-inclusion-v1",
        "status": "FROZEN_THEORETICAL_UNIVERSE",
        "target_blind": True,
        "forbidden_inputs": ["futures_returns", "targets", "target_correlations", "model_error", "feature_importance", "significance", "predictive_performance"],
        "source": source,
        "production_denominator_tonnes": total,
        "coverage_threshold": 0.90,
        "selection_rule": {
            "rank": "descending efficiency_score; lexical country and numeric FAOSTAT code break ties",
            "include": "include in rank order through the first country for which cumulative production share is >= 0.90",
            "efficiency_score": "global_production_share / (max(mean_harvested_area_hectares, 1000000) / 1000000)",
            "cost_interpretation": "target-blind harvested-maize-support proxy for HLS scene burden, with a one-million-hectare equivalent fixed country setup floor; it never uses total national land area.",
        },
        "country_count": len(selected),
        "cumulative_production_coverage": selected[-1]["cumulative_production_share"],
        "countries_selected": selected,
        "coverage_cost_curve": curve,
        "subnational_rule": {
            "status": "FROZEN_IMPLEMENTATION_REQUIREMENT",
            "rule": "Within every selected country, use the lowest authoritative subnational production unit available at or before the applicable scope gate; rank units by the same pre-sample maize-production/crop-support-cost rule and retain units through >=90% of country production. If no adequate ledger exists, country-wide processing is not silently substituted; record BLOCKED or a formal amendment.",
            "forbidden": "No target, model, or post-outcome geography selection.",
        },
        "deadline_fallback": "The theoretical universe is retained. At the 2026-09-13 gate, only engineering/data availability may narrow the achieved confirmatory claim; blocked countries remain blocked and cannot be replaced using predictive results.",
    }


def contract_data(scope: dict[str, Any], git: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_contract.json": {
            "schema": "aicrops-feature-contract-v2",
            "status": "FROZEN",
            "market": {
                "source_contract": "Phase 2 individual December CBOT Corn settlement-adjusted close ledger",
                "target_identity": "individual December ZCZ17 through ZCZ25; continuous/merged/back-adjusted contracts prohibited for confirmatory primary target",
                "features": ["lagged_return_1w", "lagged_return_2w", "lagged_return_4w", "rolling_volatility_4w", "week_of_year", "week_sin", "week_cos", "days_to_first_notice", "days_to_last_trade"],
                "blocked_features": ["nearby_to_december_spread", "intermediate_to_december_spread", "volume", "open_interest"],
                "nearby_exposure_policy": "A distinct nearby exact-contract panel is currently not validated. It is not replaced by a continuous series and is excluded from the confirmatory primary target pending a separately frozen and validated contract panel.",
            },
            "usda_controls": {
                "source_contract": "Phase 3B leakage-safe remediated control contract; first-release/as-of vintage only",
                "features": ["us_top10_mean_tmax_c", "us_top10_precip_sum_mm", "us_top10_gdd_c_days", "us_top10_extreme_heat_days", "crop_stage_bin", "growing_season_fraction", "days_since_typical_planting", "psd_six_geography_production_1000mt", "psd_six_geography_ending_stocks_1000mt", "psd_six_geography_stocks_to_use", "psd_us_production_1000mt", "psd_us_ty_exports_1000mt", "psd_brazil_ty_exports_1000mt"],
                "vintage_rule": "Each control uses only a documented first-release/as-of vintage with availability_time <= forecast-origin cutoff. Revised/latest values cannot be backfilled.",
            },
            "handcrafted_satellite": {
                "indices": ["NDVI", "EVI", "NDMI", "NBR2"],
                "aggregation": "Existing validated Phase 4B weekly corn-mask-only summary schema; raw observed values and quality/missingness remain distinct.",
                "lags_weeks": [0, 1, 2, 4],
                "anomaly": "Phase 5 fold-indexed expected condition/anomaly: use only eligible outer-training prior crop years, at least three distinct prior years; no full-sample climatology or test/final observations; insufficient history stays missing with an indicator.",
                "missingness": "No future imagery, bidirectional smoothing, or target-informed fill. Primary analysis is matched complete case; invalid causal observations are missing/ineligible. Any permitted median imputation and indicators are fitted within the training fold only.",
                "availability": "Complete-week causal windows must have observation_timestamp < allowed_cutoff <= forecast_origin and be source-availability valid.",
            },
        },
        "model_contract.json": {
            "schema": "aicrops-model-contract-v2",
            "status": "FROZEN",
            "models": {
                "M0": {"name": "NAIVE", "features": [], "forecast": "zero expected return/change; train-only seasonal naive is a documented secondary naive."},
                "M1": {"name": "MARKET", "features": "market contract only"},
                "M2": {"name": "MARKET_PLUS_USDA_CONTROLS", "features": "M1 plus frozen Phase 3B USDA/control contract"},
                "M3": {"name": "MARKET_PLUS_USDA_CONTROLS_PLUS_HANDCRAFTED_SATELLITE", "features": "M2 plus exactly NDVI/EVI/NDMI/NBR2 raw/anomaly/quality family under the feature budget"},
                "M4": {"name": "MARKET_PLUS_USDA_CONTROLS_PLUS_PRITHVI", "features": "M2 plus frozen Prithvi features; secondary and non-blocking"},
                "M5": {"name": "MARKET_PLUS_USDA_CONTROLS_PLUS_HANDCRAFTED_SATELLITE_PLUS_PRITHVI", "features": "M3 plus frozen Prithvi features; secondary"},
            },
            "nested_feature_family_rule": "M0/M1/M2 must reject any satellite variable; M3 must include the exact matched M2 controls before satellite variables are added.",
            "learner_policy": {"primary": "Elastic Net / regularized linear family", "robustness": "one approved nonlinear HistGradientBoostingRegressor family", "selection": "bounded train-only chronological inner validation; no model zoo and no final-holdout selection."},
            "exploratory": "An all-information model is permitted only as clearly labeled point-in-time exploratory/practical upper bound and cannot replace M2 versus M3 attribution.",
        },
        "evaluation_contract.json": {
            "schema": "aicrops-evaluation-contract-v2",
            "status": "FROZEN",
            "research_years": list(range(2017, 2026)),
            "forecast_frequency": "weekly",
            "target": {"primary": "next-week individual-contract CBOT Corn return/change under the Phase 2 settlement construction", "secondary_horizons_weeks": [2, 4], "identity_fields": ["forecast_origin", "information_cutoff", "contract_identity", "target_start", "target_end", "evaluation_partition"]},
            "split": {"initial_train": [2017, 2018, 2019, 2020], "development_oos": [2021, 2022, 2023, 2024], "final_terminal_holdout": [2025], "design": "expanding window; purge any training target whose target_end reaches the first test cutoff"},
            "partitions": ["development", "final"],
            "prohibited": ["random_train_test_split", "final_outcomes_in_development_input", "test_set_feature_selection", "full_sample_scaler", "future_fold_imputation", "final_holdout_model_selection"],
            "preprocessing": "Scaling, centering, imputation, anomaly references, dimensionality reduction, feature selection, and tuning are fitted only inside the relevant training fold.",
        },
        "statistics_contract.json": {
            "schema": "aicrops-statistics-contract-v2",
            "status": "FROZEN",
            "primary_metric": "MAE",
            "secondary_metrics": ["RMSE", "OOS_R2_relative_to_matched_M2", "directional_accuracy"],
            "primary_effect": "matched Delta MAE = MAE_M2 - MAE_M3 and relative improvement = (MAE_M2 - MAE_M3) / MAE_M2",
            "primary_test": {"name": "Diebold-Mariano", "comparison": "M2_vs_M3", "loss": "absolute_error", "serial_dependence": "HAC/Newey-West with maximum lag at least horizon_weeks - 1; preserve validated small-sample correction when implemented"},
            "alpha": 0.05,
            "marginal_reporting": {"range": "0.05 <= p < 0.10", "allowed_words": ["suggestive", "marginal", "weak evidence"], "forbidden": ["significant"]},
            "confidence_interval": {"level": 0.95, "method": "paired non-circular moving-block bootstrap within crop season; block starts must not cross season boundaries"},
            "lag_family_weeks": [0, 1, 2, 4],
            "multiple_comparison": {"method": "Holm", "family": "the four pre-specified satellite lags", "report": ["raw_p_value", "holm_adjusted_p_value", "effect_size", "95_percent_interval"]},
            "secondary_families": ["M2_vs_M4", "M3_vs_M5"],
        },
        "reporting_contract.json": {
            "schema": "aicrops-reporting-contract-v2",
            "status": "FROZEN",
            "classes": ["PRIMARY", "SECONDARY", "ROBUSTNESS", "EXPLORATORY"],
            "null_results": "All primary comparisons and all lag results are reported regardless of sign or statistical significance. Negative years/results are never deleted.",
            "interpretation": {"permutation_importance": "OOS/fold-level descriptive importance using the exact evaluated realization", "shap": "permitted where technically appropriate", "causal_language": "forbidden; importance is predictive/descriptive, not causal."},
            "practical_meaning": "Always report absolute and relative MAE/RMSE change, OOS R2, and year stability. No trading-profit claim follows from forecast error alone.",
            "final_holdout": "One-way door: after final evaluation begins, only correctness defects can cause reruns; each needs a defect record, affected outputs, commit identity, non-optimization evidence, and complete affected-comparison rerun.",
            "amendments": "Append-only new protocol version with reason, timestamp, affected sections, prior-result exposure, and an explicit declaration whether affected final results were consulted. Exploratory work never rewrites confirmatory choices.",
        },
        "prithvi_contract.json": {
            "schema": "aicrops-prithvi-contract-v2",
            "status": "FROZEN_SECONDARY",
            "role": "Secondary; inability to finish Prithvi does not block M2 versus M3 handcrafted-satellite publication.",
            "model": {"id": "ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL", "revision": "335eadc2c45ad5abe7bd307223e1c48c5b60c41b", "checkpoint_sha256": "d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70", "embedding_width": 192},
            "observation": "geography × crop year × forecast origin; repeated patches/sites are inputs to one regional representation and never independent futures observations.",
            "sites": {"selection": "target-blind, fixed after selection, boundary/mask tied, reused through time", "candidates_per_macrostratum": [24, 32, 48], "prohibited_inputs": ["futures_targets", "returns", "correlations", "model_performance", "DM_tests", "forecast_error"], "stability_rule": "For each N versus next larger candidate, select the smallest N only if median cosine similarity of 192-d regional mean embeddings >= 0.99 and median relative L2 difference <= 0.05. Report lower tail and valid-stack coverage. If 24 fails compare 32 vs 48; if unavailable, BLOCKED."},
            "four_frame": "Use the already validated causal Phase 4A/current implementation four-frame ordering, search window, availability cutoff, cloud policy, substitution/gap policy, and missing-frame policy. Every frame must be available at the forecast origin.",
            "aggregation": "primary element-wise mean of valid fixed repeated-site 192-d embeddings; persist expected/valid site count, coverage fraction, exclusions, reasons, and vector for every geography × crop-year × origin.",
            "independence": "Mandatory runtime rejection of the mutable Phase4B cache root; only immutable provenance-verified source acquisition/handoffs are admissible.",
            "global_authority": "The target-blind country universe, subnational boundaries/support, mask availability ledger, fixed site manifests, and causal source rule must all be frozen and eligible before global Prithvi production. Otherwise state BLOCKED without substituting sites.",
        },
        "timeline.json": {
            "schema": "aicrops-project-timeline-v1",
            "hard_publication_deadline": "2026-09-30",
            "internal_release_candidate": "2026-09-25",
            "current_eta": "2026-12-27T08:36:00Z",
            "schedule_status": "BEHIND",
            "current_critical_path": "Phase 4B primary handcrafted satellite feature completion and immutable/final-input validation; Phase 4B telemetry projected 2742.9 hours at its then-measured rate.",
            "current_estimated_buffer_days": -88,
            "eta_evidence": {"status_artifact": "C:/Users/Agents/AICrops-phase4b-fast/artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json", "observed_updated_utc": "2026-09-04T02:31:36.444969+00:00", "eta_hours": 2742.9046149099095, "calculation_anchor_utc": "2026-09-04T02:36:00Z"},
            "recovery_policy": "Cut optional scope before scientific validity: optional visualizations/SHAP variants/model families/sweeps/extra robustness/95-percent global sensitivity/trading strategy/synthetic imagery, then incomplete Prithvi. Never cut PIT controls, provenance, time OOS, M2-v-M3, DM, 95% paired interval, lags, honest reporting, reproducibility, or final isolation.",
        },
        "reconciliation.json": {
            "schema": "aicrops-protocol-reconciliation-v1",
            "status": "COMPLETE_NO_UNRESOLVED_SCIENTIFIC_CONFLICT",
            "rules": [
                {"topic": "2017-2025 period and 2025 terminal season", "repository_state": "MATCHES", "resolution": "Retained."},
                {"topic": "individual December settlement/contract semantics", "repository_state": "MATCHES", "resolution": "Retained as confirmatory primary; nearby continuous proxy remains prohibited/unvalidated."},
                {"topic": "global scope country rule", "repository_state": "SUPERSEDED", "resolution": "Earlier six-economy conditional-global rule is superseded by this target-blind FAOSTAT 2012-2016 >=90% production/cost rule."},
                {"topic": "M2 controls", "repository_state": "MATCHES", "resolution": "Phase 3B point-in-time USDA/control contract retained."},
                {"topic": "handcrafted indices and weekly semantics", "repository_state": "MATCHES", "resolution": "Retain NDVI/EVI/NDMI/NBR2 and Phase 4B weekly schema."},
                {"topic": "anomaly construction", "repository_state": "MATCHES", "resolution": "Retain fold-indexed prior-year causal expected-condition/anomaly rule."},
                {"topic": "Prithvi identity/mean 192-d aggregation", "repository_state": "MATCHES", "resolution": "Retained; site stability thresholds are superseded below."},
                {"topic": "Prithvi site-count stability threshold", "repository_state": "SUPERSEDED", "resolution": "Existing target-blind 24/32/48 candidate protocol remains, but this freeze supersedes its lower stability thresholds with median cosine >=0.99 and relative L2 <=5%."},
                {"topic": "primary target/horizons", "repository_state": "SUPERSEDED", "resolution": "The original 1/2/4 co-primary horizon framing is superseded: next-week is primary; 2/4 week targets are secondary robustness."},
                {"topic": "primary loss/inference/multiplicity", "repository_state": "SUPERSEDED", "resolution": "Original RMSE/Clark-West/horizon-Holm authority is superseded by MAE/absolute-loss Diebold-Mariano/lag-family Holm. Existing implementation must be amended before confirmatory execution."},
                {"topic": "final holdout protection", "repository_state": "MATCHES", "resolution": "2025 remains terminal final; development must reject it before outcome loading."},
                {"topic": "legacy proxy exposure to 2024-2025 outcomes", "repository_state": "CONFLICT_LIMITATION_DISCLOSED", "resolution": "Existing frozen protocol records that prior Yahoo-proxy/post-hoc work opened 2024-2025 outcomes. This freeze did not consult those results and the individual-contract confirmatory panel remains computationally sealed, but no claim of investigator-naivete to all legacy-period information is permitted."},
                {"topic": "random split", "repository_state": "MATCHES", "resolution": "Prohibited."},
                {"topic": "model learner choices", "repository_state": "SUPERSEDED", "resolution": "This freeze permits bounded Elastic Net primary plus one approved nonlinear robustness learner; any runner using other candidates must be aligned before use."},
            ],
            "section_classification": {
                "A_study_scope": "MATCHES",
                "B_global_country_inclusion": "SUPERSEDED",
                "C_deadline_contingency": "MATCHES",
                "D_crop_mask_spatial_eligibility": "MATCHES",
                "E_handcrafted_feature_freeze": "MATCHES",
                "F_market_usda_contract": "MATCHES",
                "G_prithvi_scientific_freeze": "SUPERSEDED",
                "H_model_hierarchy": "SUPERSEDED",
                "I_target_horizon": "SUPERSEDED",
                "J_out_of_sample_design": "SUPERSEDED",
                "K_preprocessing_model_selection": "CONFLICT_IMPLEMENTATION_ALIGNMENT_REQUIRED",
                "L_lag_information_incorporation": "SUPERSEDED",
                "M_primary_metrics": "SUPERSEDED",
                "N_statistical_inference": "CONFLICT_IMPLEMENTATION_ALIGNMENT_REQUIRED",
                "O_practical_economic_meaning": "MATCHES",
                "P_interpretability": "ABSENT_EXECUTABLE_FINAL_REALIZATION",
                "Q_ablations": "MATCHES",
                "R_robustness": "ABSENT_EXECUTABLE_FINAL_SUITE",
                "S_null_reporting": "MATCHES",
                "T_artifact_provenance": "CONFLICT_IMPLEMENTATION_ALIGNMENT_REQUIRED",
                "U_final_holdout_governance": "MATCHES",
                "V_publication_timeline": "ABSENT_BEFORE_THIS_FREEZE",
                "W_hard_milestones": "ABSENT_BEFORE_THIS_FREEZE",
                "X_schedule_recovery": "ABSENT_BEFORE_THIS_FREEZE",
                "Y_deferred_scope_creep": "MATCHES",
                "Z_required_freeze_artifacts": "ABSENT_BEFORE_THIS_FREEZE",
            },
            "implementation_alignment_required_before_confirmatory_execution": [
                "Current final-modeling implementation reports RMSE paired summaries and must be aligned to the frozen MAE/absolute-loss DM/Holm/paired-block specification before a confirmatory run.",
                "Current final-modeling learner and fold configuration must be instantiated from this frozen contract rather than selected from pre-freeze defaults.",
                "Executable OOS permutation-importance identity and bounded robustness outputs must be added/verified against the evaluated fitted models before final interpretation.",
                "Final experiment provenance must bind the complete frozen component set, upstream source artifacts, masks, panel rows, and output inventory under an immutable run identity.",
            ],
        },
    }


def write_markdown(scope: dict[str, Any], contracts: dict[str, Any], git: dict[str, Any]) -> None:
    selected = scope["countries_selected"]
    countries = ", ".join(row["country"] for row in selected)
    protocol = f"""# AICrops Authoritative Pre-Analysis Protocol Freeze v2.0.0

**Status:** FROZEN — confirmatory scientific design, before final predictive results.

- Freeze timestamp: 2026-09-04T02:36:00Z
- Protocol worktree branch: `{git['branch']}`
- Source HEAD: `{git['head']}`
- Top-level bundle SHA-256: recorded in `artifacts/protocol_freeze/protocol.sha256`
- Canonical machine-readable authority: `artifacts/protocol_freeze/protocol.json`

## Purpose and scope

This is the authoritative preregistration-style design for the AICrops question: whether satellite-derived crop signals add out-of-sample forecasting information for CBOT Corn beyond point-in-time market and USDA/control information. It covers 2017–2025 crop years; no unavailable observation is fabricated. 2025 is the terminal final holdout. Final predictive outcomes were not consulted to choose this freeze.

### Legacy-exposure limitation

The predecessor protocol records that superseded Yahoo-proxy/post-hoc work opened 2024–2025 outcomes. This freeze did not read or use those proxy results, and the individual-contract confirmatory panel remains computationally sealed; however, the project must not claim investigators are naïve to all legacy information from those calendar years. Any final paper must disclose this limitation and reserve an untouched future season for independent confirmation when feasible.

## Target, information timing, and rows

The confirmatory target is the existing validated Phase 2 individual December CBOT Corn settlement construction (`ZCZ17`–`ZCZ25`), with next-week return/change primary and 2-/4-week targets secondary. A row identifies forecast origin, information cutoff, contract identity, target start/end, and evaluation partition. Continuous, merged, or hindsight-rolled contracts are prohibited. An unvalidated nearby panel is kept separate and cannot be replaced by a continuous proxy.

All market/control/satellite values must have a documented availability timestamp no later than the cutoff. Satellite observations are complete-week causal observations, never future composites. Same-year retrospective CDL cannot become a predictor; U.S. support follows the validated prior-year CDL policy. Foreign maps are fail-closed until the frozen availability ledger supplies product, authority, semantics, release-time, geography, and checksum evidence.

## Global country universe

The target-blind theoretical global universe uses the five-year 2012–2016 FAOSTAT QCL Maize (corn) production average. Countries are ranked by production share divided by a harvested-maize-area HLS-burden proxy (with a transparent 1 Mha equivalent setup floor), not national land area. Countries through the first crossing of 90% are included.

**Frozen selected country count:** {scope['country_count']}  
**Cumulative production coverage:** {scope['cumulative_production_coverage']:.4%}  
**Countries:** {countries}

Within a selected country, future execution must use authoritative subnational production/crop-support units, ranked target-blind through 90% of country production; a country-wide fallback is not silently allowed. The full coverage-cost curve and the machine-readable global crop-mask ledger are in the package. On 2026-09-13, only engineering/data eligibility can narrow the achieved claim; theoretical membership cannot be changed from predictive outcomes.

## Feature and model hierarchy

M0 is naive; M1 is market-only; M2 is market plus the frozen Phase 3B USDA/control contract; M3 is M2 plus exactly NDVI, EVI, NDMI, and NBR2 weekly features and causal lags 0/1/2/4; M4 is M2 plus Prithvi; and M5 is M3 plus Prithvi. The primary estimand is matched M2 versus M3. Prithvi is secondary and cannot block the core handcrafted analysis. Raw conditions and fold-safe anomalies are permitted; no full-sample climatology, future imagery, or outcome-informed imputation is permitted.

M0/M1/M2 reject satellite variables. M3 includes the complete matched M2 controls. All preprocessing, imputation, anomaly reference fitting, selection, and tuning is training-fold only. Elastic Net/regularized linear is the primary learner and one approved nonlinear learner is robustness; no final-holdout model tournament is allowed.

## OOS, inference, and reporting

The OOS design is strict expanding-window: train 2017–2020 then test 2021, expand through development 2024, and reserve 2025 as final. Target-overlap purge is mandatory. Primary loss is MAE; RMSE, M2-relative OOS R², and directional accuracy are secondary. The primary paired test is absolute-loss Diebold–Mariano with HAC/appropriate small-sample correction. A paired non-circular within-season moving-block 95% interval is required. Holm correction applies to the four pre-specified lags 0/1/2/4. Alpha is 0.05; 0.05–0.10 is only suggestive/marginal/weak evidence.

All primary comparisons and every lag are reported regardless of sign or significance. Permutation importance is descriptive OOS/fold-level; SHAP is only technically appropriate support and never causal. New analyses after this freeze are exploratory unless a documented, append-only protocol amendment declares why it was made and whether affected final results were consulted.

## Final-holdout governance and artifacts

Before unsealing 2025, protocol, feature/model/lag/statistical specifications, and development review must be closed. A final rerun is only for a documented correctness defect and requires affected-comparison rerun. Each final experiment records Git identity, dirty status, protocol/config/input hashes, environment, panel, predictions, metrics, DM/interval/lag/robustness/interpretation outputs, timestamps, and explicit status. No completed run is mutated in place.

## Schedule reality

The hard submission deadline is 2026-09-30; the internal release candidate is 2026-09-25. Current Phase 4B telemetry projected a 2026-12-27 completion at the then-observed rate, so the schedule is **BEHIND**. The protocol requires optional scope to be cut before any scientific validity safeguard. See `docs/PROJECT_TIMELINE.md`.

## Authority reconciliation

The package records every relevant existing authority as MATCHES, SUPERSEDED, CONFLICT, or ABSENT in `reconciliation.json`. Superseded rules are explicitly recorded: prior conditional six-economy global scope; primary horizon framing; RMSE/Clark–West/horizon-Holm inference; and less strict existing site-stability thresholds. No unresolved conflict requiring a human decision was found.
"""
    timeline = """# AICrops Project Timeline

| Milestone | Hard deadline | Current status / actual completion | Current ETA | Variance | Buffer days remaining | Critical path / recovery |
|---|---:|---|---:|---:|---:|---|
| Protocol freeze complete | 2026-09-04 | Complete 2026-09-04 | Complete | 0 days | -88 | Freeze is complete; retain append-only amendments. |
| Phase 4B/data pipeline gate | 2026-09-06 | Active production; no protected-process intervention | 2026-12-27 (current telemetry) | +112 days | -88 | Phase 4B throughput/validated handcrafted inputs; investigate engineering recovery only. |
| Prithvi authority gate | 2026-09-07 | Global site/mask authority remains fail-closed | Blocked pending authority | N/A | -88 | Secondary only; freeze unit universe without touching Phase 4B. |
| Throughput/global viability | 2026-09-10 | Pending engineering-only review | TBD after material evidence | TBD | TBD | Recompute from telemetry, never predictive outcomes. |
| Hard data + scope freeze | 2026-09-13 | Pending | Fixed date | N/A | TBD | Declare achieved coverage; no new countries/features/models/products. |
| Final input QA | 2026-09-14 | Pending | Fixed date | N/A | TBD | Validate artifacts, matched panel, leakage/final gates. |
| Final model execution | 2026-09-15–18 | Pending | Fixed window | N/A | TBD | M0–M3 required; M4/M5 only if complete. |
| Inference/lag/robustness | 2026-09-19–21 | Pending | Fixed window | N/A | TBD | DM, paired intervals, Holm lags, bounded robustness. |
| Results freeze | 2026-09-22 | Pending | Fixed date | N/A | TBD | Seal numerical results and regenerate tables/figures. |
| Manuscript completion | 2026-09-23–24 | Pending | Fixed window | N/A | TBD | Results/discussion/limits/abstract/references. |
| Internal release candidate | 2026-09-25 | Pending | Fixed date | N/A | 5 target days | Full manuscript + frozen artifacts. |
| Reproduction/adversarial review | 2026-09-26–28 | Pending | Fixed window | N/A | TBD | Legitimate corrections only. |
| Final freeze | 2026-09-29 | Pending | Fixed date | N/A | 1 target day | Seal code/results/manuscript/supplements. |
| Preprint/submission | 2026-09-30 | Pending | Fixed date | N/A | 0 | Submission issues only. |

## Current schedule classification

**BEHIND.** The current estimate is based only on engineering telemetry in `AICrops-phase4b-fast/artifacts/phase4b_fast/PHASE4B_CALENDAR_DECISION.json`, not outcomes. At 2742.9046 hours from 2026-09-04T02:36:00Z, the implied Phase 4B ETA is 2026-12-27T08:36:00Z, 88 calendar days beyond the hard deadline. This is a major-blocker update, not a floating session estimate.

## Frozen recovery policy

When buffer drops below five days, cut optional scope before validity: visualizations, advanced SHAP, additional model families, unnecessary sweeps, extra robustness, 95% global sensitivity, optional trading strategy, and synthetic imagery first; incomplete Prithvi second. Never cut point-in-time controls, provenance, time-based OOS, M2-v-M3, DM, paired 95% interval, lag analysis, honest reporting, reproducibility, or final-holdout isolation.
"""
    policy = """# AICrops Protocol Change Policy

## Immutable confirmatory policy

`docs/RESEARCH_PROTOCOL_FREEZE.md` and `artifacts/protocol_freeze/protocol.json` define version 2.0.0 of the confirmatory design. They are append-only scientific authority. A weak or strong result, a favorable lag/geography/model, an attractive figure, or schedule pressure is never a valid reason to change the confirmatory choices.

## Allowed implementation repairs

A correctness repair may change code but not the frozen estimand. It must create a defect record containing: description, discovery time, affected paths/outputs, relevant commit hash, evidence of correctness rather than optimization, and complete rerun/reseal of affected comparisons. Sealed outputs are not edited in place.

## Methodological amendments

A true method change needs a new versioned protocol-amendment artifact created **before** affected final results are consulted where possible. It must state the reason, timestamp, affected section, prior result exposure, expected impact, approver, predecessor version/hash, and an explicit declaration of whether affected final outcomes were seen. It cannot overwrite this freeze. Analyses outside the frozen contract are explicitly EXPLORATORY.

## Final holdout

2025 is terminal and one-way. Development code filters it before outcome values are loaded and independently rejects it. Once final evaluation begins, no redesign is allowed. Only documented correctness repairs may cause complete reruns of affected comparisons.

## Scope contingency

At the 2026-09-13 data-scope gate, coverage/availability and feasibility—not predictive outcomes—determine whether the actual claim must be narrower than the theoretical >=90% global universe. The study must report achieved coverage and blocked regions accurately.
"""
    (DOCS / "RESEARCH_PROTOCOL_FREEZE.md").write_text(protocol, encoding="utf-8", newline="\n")
    (DOCS / "PROJECT_TIMELINE.md").write_text(timeline, encoding="utf-8", newline="\n")
    (DOCS / "PROTOCOL_CHANGE_POLICY.md").write_text(policy, encoding="utf-8", newline="\n")


def write_mask_ledger(scope: dict[str, Any]) -> dict[str, Any]:
    records = []
    for row in scope["countries_selected"]:
        usa = row["country"] == "United States of America"
        records.append(
            {
                "country": row["country"],
                "faostat_area_code": row["faostat_area_code"],
                "production_share": row["global_production_share"],
                "mask_status": "ELIGIBLE_US_CDL_CONTRACT" if usa else "BLOCKED_PENDING_FOREIGN_MASK_CONTRACT",
                "product": "USDA NASS Cropland Data Layer; Corn class 1; prior-year mapping" if usa else None,
                "authority": "USDA NASS CDL historical availability ledger" if usa else None,
                "crop_semantics": "annual corn class 1; same-year backfill prohibited" if usa else None,
                "resolution": "30m through 2023; 10m from 2024" if usa else None,
                "release_policy": "validated official prior-year publication evidence required" if usa else None,
                "historical_eligibility": "per-country/state-year prior-year ledger" if usa else "FAIL_CLOSED until documented product/release/checksum/geography evidence exists",
                "source_url": "https://www.nass.usda.gov/Research_and_Science/Cropland/" if usa else None,
                "content_sha256": None,
                "geography": "subnational U.S. units selected under ledger" if usa else None,
                "blocked_crop_years": [] if usa else list(range(2017, 2026)),
                "note": "This top-level ledger never turns a modern map into historical availability. Country-specific subnational records must be appended before data use." if usa else "No foreign observational mask is authorized by a null record; this is an explicit block, not a placeholder eligibility claim.",
            }
        )
    return {"schema": "aicrops-global-crop-mask-availability-ledger-v2", "status": "FROZEN_FAIL_CLOSED", "same_year_backfill_prohibited": True, "target_blind": True, "records": records}


def bundle_sha() -> str:
    entries = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"protocol.sha256", "freeze_inventory.json"}:
            entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest_path(path), "bytes": path.stat().st_size})
    for path in sorted((DOCS / name for name in ("RESEARCH_PROTOCOL_FREEZE.md", "PROJECT_TIMELINE.md", "PROTOCOL_CHANGE_POLICY.md"))):
        entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest_path(path), "bytes": path.stat().st_size})
    for path in (ROOT / "scripts" / "build_protocol_freeze.py", ROOT / "scripts" / "validate_protocol_freeze.py", ROOT / "tests" / "test_protocol_freeze.py"):
        if path.is_file():
            entries.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest_path(path), "bytes": path.stat().st_size})
    return hashlib.sha256(canonical_bytes(entries)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faostat-zip", required=True, type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source_data").mkdir(exist_ok=True)
    rows, source = extract_faostat(args.faostat_zip)
    scope = build_scope(rows, source)
    git = git_identity()

    csv_path = OUT / "source_data" / "faostat_maize_2012_2016_country_baseline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source["extracted_country_baseline_path"] = csv_path.relative_to(ROOT).as_posix()
    source["extracted_country_baseline_sha256"] = digest_path(csv_path)

    write_json("global_scope_rule.json", scope)
    write_json("global_crop_mask_availability_ledger.json", write_mask_ledger(scope))
    contracts = contract_data(scope, git)
    for name, value in contracts.items():
        write_json(name, value)

    component_hashes = {name: digest_path(OUT / name) for name in ["global_scope_rule.json", "global_crop_mask_availability_ledger.json", *contracts]}
    protocol = {
        "schema": "aicrops-authoritative-protocol-freeze-v2",
        "version": "2.0.0",
        "status": "FROZEN_PRE_ANALYSIS",
        "freeze_timestamp_utc": "2026-09-04T02:36:00Z",
        "statement": "Final predictive results were not used to choose the frozen scientific protocol.",
        "repository": git,
        "components": component_hashes,
        "validation": {"required": ["parse", "component_hash_replay", "no_final_results", "final_holdout_protection", "feature_nesting", "point_in_time_usda", "causal_satellite", "fold_safe_anomaly", "causal_lag", "global_target_blindness", "prithvi_target_blindness", "adversarial_review"]},
        "authority_precedence": "This v2.0.0 freeze is the newest approved direction for listed superseded choices; earlier frozen artifacts remain immutable audit history.",
    }
    write_json("protocol.json", protocol)
    # The document refers to protocol.sha256 rather than embedding the digest, avoiding
    # a self-referential hash cycle while allowing the top-level digest to cover docs.
    write_markdown(scope, contracts, git)
    final = bundle_sha()
    (OUT / "protocol.sha256").write_text(f"{final}  COMPLETE_PROTOCOL_FREEZE_BUNDLE\n", encoding="ascii", newline="\n")
    inventory = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"protocol.sha256", "freeze_inventory.json"}:
            inventory.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest_path(path), "bytes": path.stat().st_size})
    for path in (ROOT / "scripts" / "build_protocol_freeze.py", ROOT / "scripts" / "validate_protocol_freeze.py", ROOT / "tests" / "test_protocol_freeze.py"):
        if path.is_file():
            inventory.append({"path": path.relative_to(ROOT).as_posix(), "sha256": digest_path(path), "bytes": path.stat().st_size})
    write_json("freeze_inventory.json", {"schema": "aicrops-protocol-freeze-inventory-v1", "top_level_sha256": final, "entries": inventory})
    print(json.dumps({"status": "PASS", "top_level_sha256": final, "country_count": scope["country_count"], "coverage": scope["cumulative_production_coverage"]}, sort_keys=True))


if __name__ == "__main__":
    main()
