"""Build the target-blind pre-Phase-3 global-scope finalization tables.

The command reads an archived December 2016 USDA FAS PSD ZIP and the sealed
international macrostrata from the prior global-scope review. It never reads
financial outcomes, weather, satellite pixels/features, or model artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "global_scope_finalization"
BASELINE_YEARS = (2013, 2014, 2015)
PRODUCTION_THRESHOLD = 0.70
EXPORT_THRESHOLD = 0.80
REQUIRED_ATTRIBUTES = ("Production", "TY Exports", "TY Imports")


class FinalizationBuildError(RuntimeError):
    """Raised when the archived PSD source cannot support the frozen rule."""


def sha256_path(path: Path) -> str:
    """Return the lowercase SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_corn_baseline(archive: Path) -> pd.DataFrame:
    """Read only baseline-year Corn rows from an archived PSD ZIP."""
    if not archive.is_file():
        raise FinalizationBuildError(f"PSD archive does not exist: {archive}")
    with zipfile.ZipFile(archive) as bundle:
        supported_members = {"psd_alldata.csv", "psd_grains_pulses.csv"}
        members = [name for name in bundle.namelist() if name.lower() in supported_members]
        if len(members) != 1:
            raise FinalizationBuildError(f"unexpected PSD archive members: {bundle.namelist()}")
        parts: list[pd.DataFrame] = []
        with bundle.open(members[0]) as handle:
            for chunk in pd.read_csv(handle, chunksize=250_000, low_memory=False):
                rows = chunk.loc[chunk["Commodity_Description"].eq("Corn")]
                rows = rows.loc[rows["Market_Year"].isin(BASELINE_YEARS)]
                rows = rows.loc[rows["Attribute_Description"].isin(REQUIRED_ATTRIBUTES)]
                if not rows.empty:
                    parts.append(rows)
    if not parts:
        raise FinalizationBuildError("no Corn baseline rows found in PSD archive")
    frame = pd.concat(parts, ignore_index=True)
    expected_units = {"(1000 MT)"}
    units = set(frame["Unit_Description"].dropna().unique())
    if units != expected_units:
        raise FinalizationBuildError(f"unexpected units for required PSD attributes: {units}")
    keys = ["Country_Code", "Country_Name", "Market_Year", "Attribute_Description"]
    duplicates = frame.duplicated(keys, keep=False)
    if duplicates.any():
        raise FinalizationBuildError(f"duplicate PSD semantic rows: {int(duplicates.sum())}")
    if (frame["Value"] < 0).any():
        raise FinalizationBuildError("negative PSD value found")
    return frame


def metric_table(frame: pd.DataFrame, attribute: str, prefix: str) -> pd.DataFrame:
    """Compute a three-year mean/rank/share table for one PSD attribute."""
    values = frame.loc[frame["Attribute_Description"].eq(attribute)].pivot(
        index=["Country_Code", "Country_Name"],
        columns="Market_Year",
        values="Value",
    )
    for year in BASELINE_YEARS:
        if year not in values.columns:
            values[year] = pd.NA
    values = values[list(BASELINE_YEARS)]
    valid = values.notna().sum(axis=1)
    means = values.mean(axis=1, skipna=True)
    table = pd.DataFrame(
        {
            f"{prefix}_valid_years": valid,
            f"{prefix}_mean_1000mt": means,
        }
    )
    table = table.loc[table[f"{prefix}_valid_years"].ge(2)].copy()
    denominator = table[f"{prefix}_mean_1000mt"].sum()
    if denominator <= 0:
        raise FinalizationBuildError(f"non-positive {attribute} denominator")
    table = table.sort_values([f"{prefix}_mean_1000mt", "Country_Name"], ascending=[False, True])
    table[f"{prefix}_rank"] = range(1, len(table) + 1)
    table[f"{prefix}_world_share"] = table[f"{prefix}_mean_1000mt"] / denominator
    table[f"{prefix}_cumulative_share"] = table[f"{prefix}_world_share"].cumsum()
    return table


def threshold_members(table: pd.DataFrame, prefix: str, threshold: float) -> set[tuple[str, str]]:
    """Return the smallest descending prefix reaching *threshold*."""
    cumulative = table[f"{prefix}_cumulative_share"]
    reached = cumulative.ge(threshold)
    if not reached.any():
        raise FinalizationBuildError(f"{prefix} threshold was not reached")
    stop = int(reached.to_numpy().argmax())
    return set(table.index[: stop + 1])


def build_selection(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply the frozen 70%-production/80%-TY-export union rule."""
    production = metric_table(frame, "Production", "production")
    exports = metric_table(frame, "TY Exports", "export")
    imports = metric_table(frame, "TY Imports", "import")
    all_index = production.index.union(exports.index).union(imports.index)
    selection = pd.DataFrame(index=all_index)
    for table in (production, exports, imports):
        selection = selection.join(table, how="left")
    production_members = threshold_members(production, "production", PRODUCTION_THRESHOLD)
    export_members = threshold_members(exports, "export", EXPORT_THRESHOLD)
    selection["selected_by_production_rule"] = selection.index.isin(production_members)
    selection["selected_by_export_rule"] = selection.index.isin(export_members)
    selection["selected_union"] = (
        selection["selected_by_production_rule"] | selection["selected_by_export_rule"]
    )
    selection["selection_information_cutoff"] = "2016-12-31"
    selection["source_vintage"] = "USDA_FAS_PSD_2016_12"
    selection = selection.reset_index().sort_values(
        ["selected_union", "production_rank", "export_rank", "Country_Name"],
        ascending=[False, True, True, True],
    )

    selected = selection.loc[selection["selected_union"]].copy()
    production_total = selected["production_mean_1000mt"].sum()
    export_total = selected["export_mean_1000mt"].sum()
    if production_total <= 0 or export_total <= 0:
        raise FinalizationBuildError("selected-union weight denominator is non-positive")
    production_weights = selected[
        ["Country_Code", "Country_Name", "production_valid_years", "production_mean_1000mt"]
    ].copy()
    production_weights["fixed_production_weight"] = (
        production_weights["production_mean_1000mt"] / production_total
    )
    production_weights["world_production_share"] = selected["production_world_share"].to_numpy()
    production_weights["source_vintage"] = "USDA_FAS_PSD_2016_12"
    production_weights = production_weights.sort_values("fixed_production_weight", ascending=False)

    export_weights = selected[
        ["Country_Code", "Country_Name", "export_valid_years", "export_mean_1000mt"]
    ].copy()
    export_weights["fixed_export_weight"] = export_weights["export_mean_1000mt"] / export_total
    export_weights["world_export_share"] = selected["export_world_share"].to_numpy()
    export_weights["source_vintage"] = "USDA_FAS_PSD_2016_12"
    export_weights = export_weights.sort_values("fixed_export_weight", ascending=False)
    return selection, production_weights, export_weights


def build_foreign_mask_gate() -> pd.DataFrame:
    """Freeze pre-processing mask semantics and target-blind gate requirements."""
    source = pd.read_csv(ROOT / "artifacts/global_scope_review/international_subregions.csv")
    rows: list[dict[str, object]] = []
    for item in source.itertuples(index=False):
        rows.append(
            {
                "economic_geography": item.country,
                "satellite_region": item.macrostratum,
                "subregions": item.subregions,
                "crop_season_identity": item.season_identity,
                "mask_classification": "PRESTUDY_STATIC_MAIZE_SUPPORT",
                "mask_source": "IFPRI MapSPAM 2010 v2 maize harvested-area allocation",
                "mask_vintage": 2010,
                "annual_field_claim_permitted": False,
                "required_feature_language": (
                    "satellite condition of historically maize-intensive producing landscapes"
                ),
                "future_crop_map_backfill_permitted": False,
                "economic_selection_status": "SELECTED_BY_FROZEN_DEC2016_PSD_UNION",
                "crop_map_gate": "PENDING_EXACT_MAPSPAM_CHECKSUM_AND_REGION_OVERLAP_AUDIT",
                "satellite_availability_gate": "PENDING_TARGET_BLIND_METADATA_PILOT",
                "cloud_snow_gate": "PENDING_TARGET_BLIND_METADATA_PILOT",
                "spatial_representation_gate": "PENDING_TARGET_BLIND_METADATA_PILOT",
                "temporal_coverage_gate": "PENDING_TARGET_BLIND_METADATA_PILOT",
                "reproducibility_gate": "PENDING_SOURCE_AND_REQUEST_MANIFEST",
                "legal_access_gate": "PENDING_LICENSE_AND_DERIVED_USE_RECORD",
                "compute_gate": "PENDING_BOUNDED_METADATA_COMPUTE_PILOT",
                "extension_status": "PENDING_NOT_ADMITTED",
                "failure_fallback": "retain economically relevant release-timed M2 controls",
            }
        )
    rows.append(
        {
            "economic_geography": "European Union",
            "satellite_region": "EU aggregate",
            "subregions": "not a spatially homogeneous region",
            "crop_season_identity": "member-state-specific",
            "mask_classification": "UNUSABLE",
            "mask_source": "none at aggregate level",
            "mask_vintage": pd.NA,
            "annual_field_claim_permitted": False,
            "required_feature_language": "not applicable",
            "future_crop_map_backfill_permitted": False,
            "economic_selection_status": "ECONOMIC_AGGREGATE_ONLY",
            "crop_map_gate": "FAIL",
            "satellite_availability_gate": "NOT_EVALUATED",
            "cloud_snow_gate": "NOT_EVALUATED",
            "spatial_representation_gate": "FAIL",
            "temporal_coverage_gate": "NOT_EVALUATED",
            "reproducibility_gate": "FAIL",
            "legal_access_gate": "MIXED_MEMBER_STATE_RIGHTS",
            "compute_gate": "NOT_EVALUATED",
            "extension_status": "EXCLUDED_AS_AGGREGATE",
            "failure_fallback": "retain EU economic information in release-timed M2 controls",
        }
    )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psd-archive", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Build and write the finalization CSV artifacts."""
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = read_corn_baseline(args.psd_archive)
    selection, production_weights, export_weights = build_selection(frame)
    selection["source_archive_sha256"] = sha256_path(args.psd_archive)
    production_weights["source_archive_sha256"] = sha256_path(args.psd_archive)
    export_weights["source_archive_sha256"] = sha256_path(args.psd_archive)
    selection.to_csv(OUTPUT / "frozen_global_selection.csv", index=False)
    production_weights.to_csv(OUTPUT / "frozen_production_weights.csv", index=False)
    export_weights.to_csv(OUTPUT / "frozen_export_weights.csv", index=False)
    build_foreign_mask_gate().to_csv(OUTPUT / "foreign_mask_gate.csv", index=False)
    print("GLOBAL_SCOPE_FINALIZATION_TABLE_BUILD=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
