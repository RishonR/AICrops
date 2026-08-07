"""Build target-blind data tables for the pre-Phase-3 global-scope review.

This command reads locally archived USDA FAS PSD and USDA NASS files. It does
not read financial outcomes, weather, satellite imagery, or model artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

REVIEW = Path("artifacts/global_scope_review")
PSD_URL = "https://apps.fas.usda.gov/psdonline/downloads/psd_alldata_csv.zip"
NASS_URL = (
    "https://esmis.nal.usda.gov/sites/default/release-files/k3569432s/"
    "kh04dr985/70795996r/CropProdSu-01-12-2016.txt"
)
PSD_FIELDS = {
    "Area Harvested": "harvested_area_1000ha",
    "Yield": "yield_mt_per_ha",
    "Production": "production_1000mt",
    "Exports": "my_exports_1000mt",
    "Imports": "my_imports_1000mt",
    "TY Exports": "ty_exports_1000mt",
    "TY Imports": "ty_imports_1000mt",
    "Domestic Consumption": "domestic_consumption_1000mt",
    "Ending Stocks": "ending_stocks_1000mt",
}
INVENTORY_COUNTRIES = (
    "United States",
    "China",
    "Brazil",
    "European Union",
    "Argentina",
    "Ukraine",
    "Mexico",
    "India",
    "Canada",
    "Russia",
    "South Africa",
    "Nigeria",
    "Indonesia",
    "Philippines",
    "Ethiopia",
    "Japan",
    "Korea, South",
    "Egypt",
    "Vietnam",
)
PRIMARY_ECONOMIC_GEOGRAPHIES = {
    "United States",
    "China",
    "Brazil",
    "European Union",
    "Argentina",
    "Ukraine",
}


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_psd_corn(path: Path) -> pd.DataFrame:
    """Load corn rows from the official PSD all-data ZIP."""
    if not path.is_file():
        raise FileNotFoundError(f"PSD archive does not exist: {path}")
    chunks: list[pd.DataFrame] = []
    with zipfile.ZipFile(path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected one CSV in PSD archive, found {csv_names}")
        with archive.open(csv_names[0]) as source:
            for chunk in pd.read_csv(source, chunksize=500_000):
                selected = chunk.loc[
                    chunk["Commodity_Description"].eq("Corn")
                    & chunk["Market_Year"].between(2013, 2025)
                    & chunk["Attribute_Description"].isin(PSD_FIELDS)
                ]
                if not selected.empty:
                    chunks.append(selected)
    if not chunks:
        raise ValueError("official PSD archive contained no selected corn rows")
    return pd.concat(chunks, ignore_index=True)


def build_market_inventory(corn: pd.DataFrame, archive_path: Path) -> pd.DataFrame:
    """Build the 2017-2025 production-and-trade inventory."""
    values = corn.pivot_table(
        index=["Country_Code", "Country_Name", "Market_Year"],
        columns="Attribute_Description",
        values="Value",
        aggfunc="first",
    ).rename(columns=PSD_FIELDS)
    values.columns.name = None
    values = values.reset_index()

    releases = corn.groupby(["Country_Code", "Country_Name", "Market_Year"], as_index=False).agg(
        source_vintage_calendar_year_min=("Calendar_Year", "min"),
        source_vintage_calendar_year_max=("Calendar_Year", "max"),
        source_vintage_month_min=("Month", "min"),
        source_vintage_month_max=("Month", "max"),
    )
    values = values.merge(releases, on=["Country_Code", "Country_Name", "Market_Year"])

    denominators = values.groupby("Market_Year").agg(
        world_production_1000mt=("production_1000mt", "sum"),
        world_ty_exports_1000mt=("ty_exports_1000mt", "sum"),
        world_ty_imports_1000mt=("ty_imports_1000mt", "sum"),
        world_domestic_use_1000mt=("domestic_consumption_1000mt", "sum"),
    )
    values = values.join(denominators, on="Market_Year")
    values["production_share"] = values["production_1000mt"] / values["world_production_1000mt"]
    values["export_share"] = values["ty_exports_1000mt"] / values["world_ty_exports_1000mt"]
    values["import_share"] = values["ty_imports_1000mt"] / values["world_ty_imports_1000mt"]
    values["domestic_use_share"] = (
        values["domestic_consumption_1000mt"] / values["world_domestic_use_1000mt"]
    )
    values["recommended_economic_geography"] = values["Country_Name"].isin(
        PRIMARY_ECONOMIC_GEOGRAPHIES
    )
    values["release_vintage_note"] = (
        "current/revised PSD all-data snapshot; not a historical as-of weight source"
    )
    values["marketing_year_note"] = (
        "Market_Year is country-specific local MY; TY trade is synchronized Oct-Sep"
    )
    values["source_url"] = PSD_URL
    values["source_archive_sha256"] = sha256_file(archive_path)
    values = values.loc[
        values["Country_Name"].isin(INVENTORY_COUNTRIES) & values["Market_Year"].between(2017, 2025)
    ].copy()
    return values.sort_values(["Market_Year", "production_1000mt"], ascending=[True, False])


def build_us_coverage(path: Path) -> pd.DataFrame:
    """Rank states using corn-for-grain production published January 2016."""
    if not path.is_file():
        raise FileNotFoundError(f"NASS state table does not exist: {path}")
    states = pd.read_csv(path)
    expected = {"state", "production_2015_1000bu"}
    if not expected.issubset(states.columns):
        raise ValueError(f"NASS table missing columns: {sorted(expected - set(states.columns))}")
    us_total = 13_601_198.0
    ranked = states.sort_values("production_2015_1000bu", ascending=False).reset_index(drop=True)
    ranked["rank_2015"] = ranked.index + 1
    ranked["production_2015_million_bu"] = ranked["production_2015_1000bu"] / 1000.0
    ranked["us_production_share"] = ranked["production_2015_1000bu"] / us_total
    ranked["cumulative_us_production_share"] = ranked["us_production_share"].cumsum()
    for size in (4, 8, 10, 12, 15):
        ranked[f"in_top_{size}"] = ranked["rank_2015"] <= size
        ranked[f"top_{size}_coverage"] = ranked.loc[
            ranked[f"in_top_{size}"], "us_production_share"
        ].sum()
    ranked["selection_vintage"] = "USDA NASS 2015 final estimates, released 2016-01-12"
    ranked["unit"] = "1000 bushels"
    ranked["source_url"] = NASS_URL
    ranked["source_file_sha256"] = sha256_file(path)
    return ranked[
        [
            "rank_2015",
            "state",
            "production_2015_1000bu",
            "production_2015_million_bu",
            "us_production_share",
            "cumulative_us_production_share",
            "in_top_4",
            "in_top_8",
            "in_top_10",
            "in_top_12",
            "in_top_15",
            "top_4_coverage",
            "top_8_coverage",
            "top_10_coverage",
            "top_12_coverage",
            "top_15_coverage",
            "selection_vintage",
            "unit",
            "source_url",
            "source_file_sha256",
        ]
    ]


def international_subregions() -> pd.DataFrame:
    """Return target-blind candidate producing subregions and macrostrata."""
    rows = [
        (
            "China",
            "Northeast spring maize",
            "Heilongjiang; Jilin; Liaoning; eastern Inner Mongolia",
            "province",
            "spring maize",
            "primary",
        ),
        (
            "China",
            "North China Plain",
            "Henan; Hebei; Shandong",
            "province",
            "summer maize after winter wheat",
            "primary",
        ),
        (
            "China",
            "Southwest",
            "Sichuan; Yunnan",
            "province",
            "mixed spring/summer maize",
            "secondary",
        ),
        (
            "Brazil",
            "Center-West safrinha",
            "Mato Grosso; Goias; Mato Grosso do Sul",
            "state",
            "second crop/safrinha",
            "primary",
        ),
        (
            "Brazil",
            "South first-and-second crop",
            "Parana; Rio Grande do Sul; Santa Catarina",
            "state",
            "first and second crop",
            "primary",
        ),
        (
            "Brazil",
            "Southeast",
            "Minas Gerais; Sao Paulo",
            "state",
            "mixed first/second crop",
            "secondary",
        ),
        (
            "Argentina",
            "Central core",
            "Cordoba; Buenos Aires; Santa Fe",
            "province",
            "early and late maize",
            "primary",
        ),
        ("Argentina", "Littoral", "Entre Rios", "province", "early and late maize", "secondary"),
        (
            "Argentina",
            "Northern expansion",
            "Santiago del Estero; Chaco",
            "province",
            "late maize",
            "secondary",
        ),
        (
            "Ukraine",
            "North-central belt",
            "Poltava; Chernihiv; Sumy; Cherkasy",
            "oblast",
            "single spring crop",
            "primary",
        ),
        (
            "Ukraine",
            "Central-west belt",
            "Vinnytsia; Kirovohrad; Khmelnytskyi",
            "oblast",
            "single spring crop",
            "primary",
        ),
        (
            "European Union",
            "France southwest/west",
            "Nouvelle-Aquitaine; Occitanie; Pays de la Loire",
            "region",
            "grain and silage maize",
            "primary",
        ),
        ("European Union", "France northeast", "Grand Est", "region", "grain maize", "primary"),
        (
            "European Union",
            "Romanian plains",
            "South-Muntenia; South-East; West",
            "NUTS2 region",
            "grain maize",
            "primary",
        ),
        (
            "European Union",
            "Romania northeast",
            "North-East",
            "NUTS2 region",
            "grain maize",
            "secondary",
        ),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "country",
            "macrostratum",
            "subregions",
            "admin_type",
            "season_identity",
            "recommendation_tier",
        ],
    )
    frame["selection_basis"] = "pre-outcome official production geography plus fixed density strata"
    frame["historical_production_geography"] = [
        "NBS provincial statistics; access/version pilot required"
        if country == "China"
        else "IBGE PAM municipal and CONAB state/season series"
        if country == "Brazil"
        else "MAGyP campaign-level agricultural estimates"
        if country == "Argentina"
        else "Ukrstat oblast series; post-2022 discontinuity"
        if country == "Ukraine"
        else "Agreste/Eurostat/INS regional series; EU membership must be versioned"
        for country in frame["country"]
    ]
    frame["source_urls"] = [
        "https://data.stats.gov.cn/english/easyquery.htm?cn=E0105"
        if country == "China"
        else "https://sidra.ibge.gov.br/tabela/5457; https://www.conab.gov.br/info-agro/safras/serie-historica-das-safras"
        if country == "Brazil"
        else "https://datos.magyp.gob.ar/dataset/estimaciones-agricolas"
        if country == "Argentina"
        else "https://www.ukrstat.gov.ua"
        if country == "Ukraine"
        else "https://agreste.agriculture.gouv.fr/agreste-web; https://ec.europa.eu/eurostat/databrowser/view/apro_cpsh1/default/table?lang=en"
        for country in frame["country"]
    ]
    return frame


def mask_feasibility() -> pd.DataFrame:
    """Return the reviewed historical maize-mask feasibility classification."""
    rows = [
        (
            "United States",
            "annual_maize_mask_available",
            "USDA NASS CDL",
            "2017-2025",
            "30 m through 2023; 10 m from 2024",
            "public official downloads",
            "annual class/schema audit",
            "https://www.nass.usda.gov/Research_and_Science/Cropland/SARS1a.php",
        ),
        (
            "China",
            "static_maize_mask_only",
            "MapSPAM 2010 primary; Northeast 10 m 2017-2019 sensitivity",
            "static all years; annual partial",
            "5 arc-minute primary; 10 m partial",
            "CC BY 4.0 for MapSPAM; research-product license audit",
            "national annual years/access/license unresolved",
            "https://doi.org/10.7910/DVN/PRFF8V; https://doi.org/10.1038/s41597-021-00827-9",
        ),
        (
            "Brazil",
            "static_maize_mask_only",
            "MapSPAM 2010 primary; CONAB bounded annual sensitivity",
            "static all years; annual documented 2017-2021",
            "5 arc-minute primary; field-to-250 m partial",
            "CC BY 4.0 primary; CONAB rights audit",
            "2022-2025 maize/season layers unresolved",
            "https://doi.org/10.7910/DVN/PRFF8V; https://www.conab.gov.br/info-agro/safras/mapeamentos-agricolas",
        ),
        (
            "Argentina",
            "static_maize_mask_only",
            "MapSPAM 2010 primary; GeoINTA 2018/19 sensitivity",
            "static all years; one national campaign",
            "5 arc-minute primary; 30 m sensitivity",
            "CC BY 4.0 primary; GeoINTA redistribution audit",
            "no annual national sequence verified",
            "https://doi.org/10.7910/DVN/PRFF8V; http://www.geointa.inta.gob.ar/2019/09/10/mapa-nacional-de-cultivos-campana-20182019",
        ),
        (
            "Ukraine",
            "static_maize_mask_only",
            "MapSPAM 2010 primary; WorldCereal 2021 retrospective",
            "static all years; one 2021 map",
            "5 arc-minute primary; 10 m retrospective",
            "CC BY 4.0 primary; WorldCereal terms",
            "post-2022 occupation/abandonment and validation break",
            "https://doi.org/10.7910/DVN/PRFF8V; https://esa-worldcereal.org/en/products/global-maps",
        ),
        (
            "European Union - France",
            "annual_maize_mask_available",
            "official RPG parcel declarations",
            "2017-2024 likely; 2025 unresolved",
            "parcel geometry",
            "open official geodata; annual license audit",
            "freeze exact 2017-2025 inventory and grain/silage codes",
            "https://www.data.gouv.fr/en/datasets/registre-parcellaire-graphique-rpg-contours-des-parcelles-et-ilots-culturaux-et-leur-groupe-de-cultures-majoritaire",
        ),
        (
            "European Union - Romania",
            "static_maize_mask_only",
            "MapSPAM 2010 primary; EUCROPMAP 2018 sensitivity",
            "static all years; one 2018 map",
            "5 arc-minute primary; 10 m sensitivity",
            "CC BY 4.0 primary; product-license audit",
            "no verified open annual national LPIS",
            "https://doi.org/10.7910/DVN/PRFF8V; https://doi.org/10.1016/j.rse.2021.112708",
        ),
        (
            "European Union aggregate",
            "no_defensible_mask",
            "member-state-specific sources only",
            "not homogeneous",
            "mixed",
            "mixed national rights",
            "EU cannot be treated as one annual mask",
            "https://www.nature.com/articles/s41597-023-02517-0",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "region",
            "classification",
            "candidate_primary_mask",
            "historical_availability",
            "spatial_resolution",
            "license_access",
            "unresolved_feasibility",
            "source_urls",
        ],
    )


def crop_calendars() -> pd.DataFrame:
    """Return typical, non-annual crop-stage windows for design only."""
    rows = [
        (
            "United States",
            "Corn Belt top 10",
            "main",
            "Apr",
            "May",
            "May-Jun",
            "Jul-Aug",
            "Sep",
            "Oct-Nov",
            False,
        ),
        (
            "China",
            "Northeast",
            "spring maize",
            "Apr",
            "May",
            "May-Jun",
            "Jul-Aug",
            "Sep",
            "Sep-Oct",
            False,
        ),
        (
            "China",
            "North China Plain",
            "summer maize",
            "Jun",
            "Jun",
            "Jun-Jul",
            "Jul-Aug",
            "Sep",
            "Sep-Oct",
            True,
        ),
        (
            "China",
            "Southwest",
            "mixed",
            "Mar",
            "Apr-May",
            "Apr-Jun",
            "Jun-Aug",
            "Jul",
            "Jul-Oct",
            True,
        ),
        (
            "Brazil",
            "South/first crop",
            "primeira safra",
            "Sep",
            "Oct-Nov",
            "Oct-Dec",
            "Dec-Feb",
            "Jan",
            "Jan-Jun",
            True,
        ),
        (
            "Brazil",
            "Center-West/second crop",
            "safrinha",
            "Jan",
            "Feb-Mar",
            "Feb-Apr",
            "Apr-May",
            "Jun",
            "Jun-Aug",
            True,
        ),
        (
            "Argentina",
            "Central/early",
            "early maize",
            "Sep",
            "Sep-Oct",
            "Oct-Dec",
            "Dec-Feb",
            "Mar",
            "Mar-May",
            True,
        ),
        (
            "Argentina",
            "Central/late",
            "late maize",
            "Nov",
            "Dec-Jan",
            "Dec-Feb",
            "Feb-Apr",
            "Jun",
            "Jun-Aug",
            True,
        ),
        (
            "Ukraine",
            "north-central and central-west",
            "main",
            "Apr",
            "May",
            "May-Jun",
            "Jul-Aug",
            "Sep",
            "Sep-Nov",
            False,
        ),
        (
            "European Union",
            "France",
            "main",
            "Apr",
            "Apr-May",
            "May-Jun",
            "Jul-Aug",
            "Sep",
            "Sep-Nov",
            False,
        ),
        (
            "European Union",
            "Romania",
            "main",
            "Apr",
            "Apr-May",
            "May-Jun",
            "Jul-Aug",
            "Sep",
            "Sep-Nov",
            False,
        ),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "country",
            "subregion",
            "crop_cycle",
            "planting_start",
            "planting_peak",
            "vegetative_period",
            "reproductive_period",
            "harvest_start",
            "harvest_peak",
            "multiple_crop_cycles",
        ],
    )
    frame["status"] = "typical calendar for tasking; not annual observed phenology"
    frame["source_urls"] = (
        "https://esa-worldcereal.org/en/products/crop-calendars; "
        "national-source validation required"
    )
    return frame


def region_feasibility(subregions: pd.DataFrame) -> pd.DataFrame:
    """Create one explicit feasibility row per candidate macrostratum."""
    country_info = {
        "China": (
            "high",
            "low",
            "material",
            "verified",
            "verified",
            "verified typical; national validation pending",
            "static",
            "moderate-high",
            "high",
            "5 arc-minute primary",
            "current revised feasibility only",
            "CC BY 4.0 primary",
            "high",
            8,
            True,
            False,
            "annual national maize mask unresolved",
        ),
        "Brazil": (
            "high",
            "high",
            "low",
            "verified",
            "verified",
            "two-cycle calendar required",
            "static",
            "moderate",
            "high",
            "5 arc-minute primary",
            "current revised feasibility only",
            "CC BY 4.0 primary",
            "high",
            8,
            True,
            False,
            "2022-2025 annual mask unresolved",
        ),
        "Argentina": (
            "moderate",
            "high",
            "low",
            "verified",
            "verified",
            "early/late cohorts required",
            "static",
            "high",
            "high",
            "5 arc-minute primary",
            "current revised feasibility only",
            "CC BY 4.0 primary",
            "moderate",
            8,
            True,
            False,
            "annual mask unavailable",
        ),
        "Ukraine": (
            "moderate",
            "high",
            "low",
            "verified",
            "verified",
            "single season; war regime break",
            "static",
            "high",
            "high",
            "5 arc-minute primary",
            "current revised feasibility only",
            "CC BY 4.0 primary",
            "moderate-high",
            8,
            True,
            False,
            "post-2022 structural break",
        ),
        "European Union": (
            "high aggregate",
            "low-moderate",
            "high",
            "verified aggregate",
            "verified aggregate",
            "member-state calendars required",
            "mixed",
            "high",
            "high",
            "parcel in France; static Romania",
            "EU membership/version issue",
            "mixed national rights",
            "high",
            8,
            True,
            False,
            "aggregate mask prohibited; sampled member regions only",
        ),
    }
    columns = [
        "production_importance",
        "export_importance",
        "import_importance",
        "historical_production_data",
        "historical_trade_data",
        "crop_calendar",
        "annual_maize_mask",
        "satellite_coverage",
        "weather_coverage",
        "mask_quality",
        "availability_timing",
        "rights_status",
        "estimated_compute",
        "estimated_feature_cost",
        "recommended_primary",
        "recommended_secondary",
        "exclude_reason",
    ]
    rows = []
    for row in subregions.itertuples(index=False):
        values = country_info[row.country]
        record = {"country": row.country, "subregion": row.macrostratum}
        record.update(dict(zip(columns, values, strict=True)))
        record["spatial_resolution"] = record["mask_quality"]
        record["recommended_primary"] = row.recommendation_tier == "primary"
        record["recommended_secondary"] = row.recommendation_tier == "secondary"
        record["inclusion_rationale"] = (
            f"{row.country} is in the provisional target-blind economic union; "
            f"{row.macrostratum} preserves producing-region heterogeneity."
        )
        rows.append(record)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psd-zip", type=Path, default=Path("tmp/psd_alldata_csv.zip"))
    parser.add_argument("--nass-csv", type=Path, default=Path("tmp/nass_corn_state_2013_2015.csv"))
    return parser.parse_args()


def main() -> None:
    """Build all target-blind tabular review artifacts."""
    args = parse_args()
    REVIEW.mkdir(parents=True, exist_ok=True)
    corn = read_psd_corn(args.psd_zip)
    build_market_inventory(corn, args.psd_zip).to_csv(
        REVIEW / "global_corn_market_inventory.csv", index=False
    )
    build_us_coverage(args.nass_csv).to_csv(REVIEW / "us_corn_state_coverage.csv", index=False)
    subregions = international_subregions()
    subregions.to_csv(REVIEW / "international_subregions.csv", index=False)
    mask_feasibility().to_csv(REVIEW / "global_maize_mask_feasibility.csv", index=False)
    crop_calendars().to_csv(REVIEW / "global_corn_crop_calendars.csv", index=False)
    region_feasibility(subregions).to_csv(REVIEW / "region_feasibility_matrix.csv", index=False)
    print("GLOBAL_SCOPE_REVIEW_TABLE_BUILD=PASS")


if __name__ == "__main__":
    main()
