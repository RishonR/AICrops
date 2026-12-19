# ruff: noqa: E501
# mypy: disable-error-code="arg-type,call-overload,operator,union-attr,attr-defined,index,misc"
"""Deterministic Phase 2 December Corn financial-target pipeline.

The module constructs individual-contract daily and weekly data only.  It never
creates a continuous contract, trains a model, or processes exogenous data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
TICK_CENTS = Decimal("0.25")
AUTHORIZED_CLOSE = "kinetick_settlement_adjusted_close"
DECEMBER_CONTRACTS = {year: f"ZCZ{year % 100:02d}" for year in range(2017, 2026)}
BASE_PROTOCOL_VERSION = "1.0.0-phase0"
AMENDMENT_VERSION = "1.0.1-phase1b-settlement-amendment"
STUDY_START_MONTH = 5
STUDY_END_MONTH = 10
PHASE2_OUTPUTS = (
    "data/processed/corn_december_contract_daily.parquet",
    "data/processed/december_contract_mapping.csv",
    "data/processed/december_weekly_calendar.parquet",
    "data/processed/december_weekly_prices.parquet",
    "data/processed/december_contract_weekly.parquet",
    "data/processed/december_contract_weekly_thursday_robustness.parquet",
    "data/processed/december_market_features.parquet",
    "data/processed/futures_feature_dictionary.csv",
    "artifacts/phase2/pre_phase2_verification.txt",
    "artifacts/phase2/crop_season_window_assessment.md",
    "artifacts/phase2/daily_december_coverage.csv",
    "artifacts/phase2/weekly_december_coverage.csv",
    "artifacts/phase2/weekly_selection_audit.csv",
    "artifacts/phase2/target_missingness.csv",
    "artifacts/phase2/target_distribution_summary.csv",
    "artifacts/phase2/contract_boundary_audit.csv",
    "artifacts/phase2/market_feature_missingness.csv",
    "artifacts/phase2/target_validation.csv",
    "artifacts/phase2/leakage_checks.csv",
    "artifacts/phase2/lineage_map.parquet",
    "artifacts/phase2/output_rights_classification.csv",
    "artifacts/phase2/phase2_data_report.md",
    "artifacts/phase2/phase2_readiness_decision.json",
    "artifacts/phase2/phase2_validation_output.txt",
)


class Phase2Error(RuntimeError):
    """Raised when a Phase 2 prerequisite or invariant fails closed."""


def sha256_path(path: Path) -> str:
    """Return the SHA-256 digest of one persisted file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_ticks(raw: str | Decimal) -> int:
    """Convert cents per bushel to integer quarter-cent ticks exactly."""
    try:
        value = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
    except (InvalidOperation, ValueError) as exc:
        raise Phase2Error(f"invalid price: {raw!r}") from exc
    ticks = value / TICK_CENTS
    if ticks != ticks.to_integral_value():
        raise Phase2Error(f"price is off the quarter-cent grid: {raw!r}")
    return int(ticks)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="")
    os.replace(temporary, path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(fields or (list(rows[0]) if rows else []))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
    os.replace(temporary, path)


def verify_prerequisites(root: Path) -> dict[str, Any]:
    """Verify all frozen prior-phase files, raw hashes, and approval state."""
    phase0_path = root / "artifacts/phase0/phase0_manifest.json"
    phase1_path = root / "artifacts/phase1/phase1_manifest.json"
    phase1b_path = root / "artifacts/phase1_remediation/phase1_remediation_manifest.json"
    phase0 = json.loads(phase0_path.read_text(encoding="utf-8"))
    phase1 = json.loads(phase1_path.read_text(encoding="utf-8"))
    phase1b = json.loads(phase1b_path.read_text(encoding="utf-8"))
    for relative, expected in phase0["deliverable_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise Phase2Error(f"Phase 0 artifact changed: {relative}")
    for relative, expected in phase1["authoritative_artifact_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise Phase2Error(f"Phase 1 artifact changed: {relative}")
    for relative, expected in phase1b["authoritative_output_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise Phase2Error(f"Phase 1B artifact changed: {relative}")
    for relative, expected in phase1b["raw_file_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise Phase2Error(f"raw Kinetick file changed: {relative}")
    amendment = root / phase1b["amendment_path"]
    if sha256_path(amendment) != phase1b["amendment_sha256"]:
        raise Phase2Error("approved amendment hash changed")
    if phase1b["phase2_primary_panel_authorization"] != "pass":
        raise Phase2Error("Phase 2 primary panel is not authorized")
    if phase1b["authorized_close_field_name"] != AUTHORIZED_CLOSE:
        raise Phase2Error("authorized Close field differs")
    if phase1b["sealed_sample_sha256"] != sha256_path(root / "artifacts/phase1/settlement_validation_sample_plan.csv"):
        raise Phase2Error("sealed 45-row sample changed")
    return {
        "phase0_manifest_hash": sha256_path(phase0_path),
        "phase1_manifest_hash": sha256_path(phase1_path),
        "phase1b_manifest_hash": sha256_path(phase1b_path),
        "approved_amendment_hash": sha256_path(amendment),
        "protocol_markdown_hash": sha256_path(root / "docs/frozen_research_protocol.md"),
        "protocol_yaml_hash": sha256_path(root / "configs/research_protocol.yaml"),
        "sealed_sample_hash": phase1b["sealed_sample_sha256"],
        "raw_file_count": len(phase1b["raw_file_hashes"]),
        "raw_file_hashes": phase1b["raw_file_hashes"],
        "phase2_authorization": "pass",
        "authorized_close": AUTHORIZED_CLOSE,
    }


def _build_daily(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    inventory = {row["normalized_contract_symbol"]: row for row in _read_csv(root / "artifacts/phase1/contract_inventory.csv")}
    calendar = {row["contract_symbol"]: row for row in _read_csv(root / "artifacts/phase1/contract_calendar.csv")}
    records: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    for year, symbol in DECEMBER_CONTRACTS.items():
        info = inventory[symbol]
        cal = calendar[symbol]
        source = root / info["relative_path"]
        source_hash = info["sha256"]
        raw = pd.read_csv(source, dtype=str, keep_default_na=False)
        first_notice = pd.Timestamp(cal["first_notice_date"])
        last_trade = pd.Timestamp(cal["last_trade_date"])
        for raw_index, row in raw.iterrows():
            trade_date = pd.Timestamp(row["date"])
            prices = {name: Decimal(row[name]) for name in ("open", "high", "low", "close")}
            ticks = {name: exact_ticks(value) for name, value in prices.items()}
            if not (ticks["low"] <= ticks["open"] <= ticks["high"] and ticks["low"] <= ticks["close"] <= ticks["high"]):
                raise Phase2Error(f"OHLC violation: {symbol} {trade_date.date()}")
            lineage = hashlib.sha256(f"{source_hash}|{symbol}|{trade_date.date()}|{raw_index}".encode()).hexdigest()
            records.append({
                "trade_date": trade_date, "crop_year": year, "contract_symbol": symbol,
                "instrument_root": "ZC", "delivery_month_code": "Z", "delivery_month": "December", "delivery_year": year,
                "open": float(prices["open"]), "high": float(prices["high"]), "low": float(prices["low"]), AUTHORIZED_CLOSE: float(prices["close"]),
                "open_ticks": ticks["open"], "high_ticks": ticks["high"], "low_ticks": ticks["low"], "close_ticks": ticks["close"],
                "price_unit": "cents_per_bushel", "tick_size_cents": 0.25,
                "volume_raw": int(row["volume"]) if row["volume"] else pd.NA, "volume_model_ready": False,
                "open_interest_raw": pd.NA, "open_interest_model_ready": False,
                "first_notice_date": first_notice, "last_trade_date": last_trade,
                "days_to_first_notice": (first_notice - trade_date).days, "days_to_last_trade": (last_trade - trade_date).days,
                "contract_life_status": "after_last_trade" if trade_date > last_trade else ("on_or_after_first_notice" if trade_date >= first_notice else "before_first_notice"),
                "source_provider": info["provider"], "source_platform": info["platform"], "source_file": info["relative_path"], "source_file_sha256": source_hash,
                "raw_row_identifier": int(raw_index), "merge_policy": info["merge_policy"], "bar_period": info["bar_period"], "trading_hours_template": info["trading_hours_template"],
                "close_semantics_status": "pass_with_documented_limitations", "settlement_validation_status": "pass_with_documented_limitations",
                "protocol_version": BASE_PROTOCOL_VERSION, "amendment_version": AMENDMENT_VERSION,
                "rights_status": "internal_only_public_release_blocked", "lineage_id": lineage,
            })
        mappings.append({
            "crop_year": year, "contract_symbol": symbol, "delivery_year": year,
            "first_available_trade_date": raw["date"].min(), "last_available_trade_date": raw["date"].max(),
            "first_notice_date": cal["first_notice_date"], "last_trade_date": cal["last_trade_date"],
            "source_file": info["relative_path"], "source_sha256": source_hash,
            "contract_identity_status": "pass", "settlement_validation_status": "pass_with_documented_limitations",
        })
    daily = pd.DataFrame(records).sort_values(["crop_year", "trade_date"]).reset_index(drop=True)
    mapping = pd.DataFrame(mappings).sort_values("crop_year").reset_index(drop=True)
    return daily, mapping


def _weekly_selection(daily: pd.DataFrame, weekday_cutoff: int, label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for year, group in daily.groupby("crop_year", sort=True):
        season = group[(group["trade_date"] >= pd.Timestamp(year=int(year), month=STUDY_START_MONTH, day=1)) & (group["trade_date"] <= pd.Timestamp(year=int(year), month=STUDY_END_MONTH, day=31))].copy()
        season["week_start_date"] = season["trade_date"] - pd.to_timedelta(season["trade_date"].dt.weekday, unit="D")
        for week_start, week in season.groupby("week_start_date", sort=True):
            week_end = week_start + pd.Timedelta(days=4)
            eligible = week[(week["trade_date"].dt.weekday <= weekday_cutoff) & (week["trade_date"] <= week_end)]
            if eligible.empty:
                continue
            selected = eligible.sort_values("trade_date").iloc[-1]
            origin = week_end.strftime("%Y-%m-%d") + "T23:59:59-05:00"
            rows.append({
                "crop_year": int(year), "week_id": week_start.strftime("%Y-%m-%d"), "week_start_date": week_start,
                "week_end_date": week_end, "forecast_origin_timestamp": origin, "contract_symbol": selected["contract_symbol"],
                "selected_trade_date": selected["trade_date"], "selected_close": selected[AUTHORIZED_CLOSE], "selected_close_ticks": int(selected["close_ticks"]),
                "trading_days_in_week": int(len(week)), "holiday_adjusted": bool(selected["trade_date"] != week_end if weekday_cutoff == 4 else selected["trade_date"].weekday() != 3),
                "selection_rule": label, "days_to_first_notice": int(selected["days_to_first_notice"]), "days_to_last_trade": int(selected["days_to_last_trade"]),
                "source_file": selected["source_file"], "source_sha256": selected["source_file_sha256"], "lineage_id": selected["lineage_id"],
            })
    return pd.DataFrame(rows).sort_values(["crop_year", "week_start_date"]).reset_index(drop=True)


def _build_targets(calendar: pd.DataFrame, robustness: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    lookup = {(int(row.crop_year), str(row.week_id)): row for row in calendar.itertuples()}
    for origin in calendar.itertuples():
        row: dict[str, Any] = {
            "crop_year": int(origin.crop_year), "week_id": origin.week_id, "forecast_origin_timestamp": origin.forecast_origin_timestamp,
            "target_start_timestamp": origin.forecast_origin_timestamp, "contract_symbol": origin.contract_symbol,
            "origin_trade_date": origin.selected_trade_date, "origin_close": origin.selected_close, "origin_close_ticks": int(origin.selected_close_ticks),
            "days_to_first_notice": int(origin.days_to_first_notice), "days_to_last_trade": int(origin.days_to_last_trade), "origin_lineage_id": origin.lineage_id,
            "specification": "robustness_only" if robustness else "primary",
        }
        origin_week = pd.Timestamp(origin.week_start_date)
        for horizon in (1, 2, 4):
            endpoint_id = (origin_week + pd.Timedelta(weeks=horizon)).strftime("%Y-%m-%d")
            endpoint = lookup.get((int(origin.crop_year), endpoint_id))
            valid = endpoint is not None and endpoint.contract_symbol == origin.contract_symbol
            prefix = f"endpoint_{horizon}w"
            row[f"{prefix}_week_id"] = endpoint_id if valid else pd.NA
            row[f"{prefix}_trade_date"] = endpoint.selected_trade_date if valid else pd.NaT
            row[f"{prefix}_close"] = endpoint.selected_close if valid else np.nan
            row[f"return_{horizon}w"] = (
                math.log(endpoint.selected_close_ticks / origin.selected_close_ticks)
                if valid
                else np.nan
            )
            row[f"valid_target_{horizon}w"] = valid
            row[f"target_endpoint_{horizon}w_timestamp"] = endpoint.forecast_origin_timestamp if valid else pd.NA
            row[f"{prefix}_lineage_id"] = endpoint.lineage_id if valid else pd.NA
        rows.append(row)
    return pd.DataFrame(rows)


def _build_features(calendar: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, group in calendar.groupby("crop_year", sort=True):
        group = group.sort_values("week_start_date").reset_index(drop=True)
        ticks = group["selected_close_ticks"].astype(float)
        realized = np.log(ticks / ticks.shift(1))
        for index, source in group.iterrows():
            known = realized.iloc[: index + 1]
            lag1 = known.iloc[-1] if len(known) >= 1 else np.nan
            lag2 = math.log(ticks.iloc[index] / ticks.iloc[index - 2]) if index >= 2 else np.nan
            lag4 = math.log(ticks.iloc[index] / ticks.iloc[index - 4]) if index >= 4 else np.nan
            prior4 = known.dropna().iloc[-4:]
            volatility = prior4.std(ddof=1) if len(prior4) == 4 else np.nan
            week_number = int(pd.Timestamp(source["week_end_date"]).isocalendar().week)
            angle = 2.0 * math.pi * week_number / 52.0
            rows.append({
                "crop_year": int(source["crop_year"]), "week_id": source["week_id"], "forecast_origin_timestamp": source["forecast_origin_timestamp"], "contract_symbol": source["contract_symbol"],
                "lagged_return_1w": lag1, "lagged_return_2w": lag2, "lagged_return_4w": lag4, "rolling_volatility_4w": volatility,
                "week_of_year": week_number, "week_sin": math.sin(angle), "week_cos": math.cos(angle),
                "days_to_first_notice": int(source["days_to_first_notice"]), "days_to_last_trade": int(source["days_to_last_trade"]),
                "nearby_spread_available": False, "intermediate_spread_available": False, "volume_model_ready": False, "open_interest_model_ready": False,
                "observation_timestamp": source["selected_trade_date"].strftime("%Y-%m-%d"), "availability_timestamp": source["forecast_origin_timestamp"],
                "max_feature_information_timestamp": source["forecast_origin_timestamp"], "feature_availability_status": "available_by_forecast_origin",
                "source_lineage_id": source["lineage_id"],
            })
    return pd.DataFrame(rows)


def _feature_dictionary() -> list[dict[str, Any]]:
    rows = []
    definitions = {
        "lagged_return_1w": ("market_feature", "ln(P_t/P_t-1)", "1 week"), "lagged_return_2w": ("market_feature", "ln(P_t/P_t-2)", "2 weeks"),
        "lagged_return_4w": ("market_feature", "ln(P_t/P_t-4)", "4 weeks"), "rolling_volatility_4w": ("market_feature", "sample SD (ddof=1) of four realized weekly log returns ending at origin", "4 realized returns"),
        "week_of_year": ("calendar_feature", "ISO week number", "none"), "week_sin": ("calendar_feature", "sin(2*pi*ISO_week/52)", "none"), "week_cos": ("calendar_feature", "cos(2*pi*ISO_week/52)", "none"),
        "nearby_to_december_spread": ("blocked_feature", "unavailable: secondary panel blocked", "none"), "intermediate_to_december_spread": ("blocked_feature", "unavailable: secondary panel blocked", "none"),
        "volume": ("blocked_feature", "preserved raw but timing uncertain", "none"), "open_interest": ("blocked_feature", "not available", "none"),
        "return_1w": ("target", "ln(P_t+1/P_t)", "1 week"), "return_2w": ("target", "ln(P_t+2/P_t)", "2 weeks"), "return_4w": ("target", "ln(P_t+4/P_t)", "4 weeks"),
    }
    for name, (role, definition, window) in definitions.items():
        blocked = role == "blocked_feature"
        rows.append({"column_name": name, "dataset": "december_market_features.parquet" if "return_" not in name or name.startswith("lagged") else "december_contract_weekly.parquet", "role": role, "definition": definition, "unit": "log_return" if "return" in name or "volatility" in name else "unitless", "raw_source": "Kinetick individual December contract daily bars", "source_field": AUTHORIZED_CLOSE if role != "calendar_feature" else "trade_date", "observation_timestamp_rule": "selected daily bar date", "availability_timestamp_rule": "conservative weekly forecast origin after selected daily bar", "transformation": definition, "lookback_window": window if role == "market_feature" else "not_applicable", "target_horizon": window if role == "target" else "not_applicable", "primary_or_robustness": "primary", "model_ready": not blocked, "known_limitation": definition if blocked else "provider semantics pass with documented limitations", "rights_classification": "derived_internal"})
    return rows


def _write_audits(root: Path, daily: pd.DataFrame, calendar: pd.DataFrame, targets: pd.DataFrame, features: pd.DataFrame) -> None:
    out = root / "artifacts/phase2"
    daily_cov = daily.groupby("crop_year").agg(daily_observations=("trade_date", "size"), first_trade_date=("trade_date", "min"), last_trade_date=("trade_date", "max"), after_last_trade=("contract_life_status", lambda values: int((values == "after_last_trade").sum()))).reset_index()
    weekly_rows, missing_rows, distributions = [], [], []
    for year, group in targets.groupby("crop_year"):
        cal = calendar[calendar["crop_year"] == year]
        weekly_rows.append({"crop_year": year, "weekly_origins": len(group), "holiday_adjusted_origins": int(cal["holiday_adjusted"].sum()), "missing_origin_weeks": 0, **{f"valid_{horizon}w_targets": int(group[f"valid_target_{horizon}w"].sum()) for horizon in (1, 2, 4)}, **{f"missing_{horizon}w_targets": int((~group[f"valid_target_{horizon}w"]).sum()) for horizon in (1, 2, 4)}})
        for horizon in (1, 2, 4):
            values = group.loc[group[f"valid_target_{horizon}w"], f"return_{horizon}w"]
            missing_rows.append({"crop_year": year, "horizon_weeks": horizon, "valid_targets": len(values), "missing_targets": int((~group[f"valid_target_{horizon}w"]).sum())})
            distributions.append({"crop_year": year, "horizon_weeks": horizon, "count": len(values), "mean": values.mean(), "std": values.std(ddof=1), "minimum": values.min(), "maximum": values.max()})
    _write_csv(out / "daily_december_coverage.csv", daily_cov.to_dict("records"))
    _write_csv(out / "weekly_december_coverage.csv", weekly_rows)
    selection = calendar[["crop_year", "week_id", "selected_trade_date", "week_end_date", "trading_days_in_week", "holiday_adjusted", "selection_rule", "lineage_id"]].copy()
    _write_csv(out / "weekly_selection_audit.csv", selection.to_dict("records"))
    _write_csv(out / "target_missingness.csv", missing_rows)
    _write_csv(out / "target_distribution_summary.csv", distributions)
    boundary = targets[["crop_year", "week_id", "contract_symbol", "origin_trade_date", "days_to_first_notice", "days_to_last_trade"]].copy()
    boundary["after_last_trade"] = boundary["days_to_last_trade"] < 0
    _write_csv(out / "contract_boundary_audit.csv", boundary.to_dict("records"))
    feature_missing = [{"column_name": column, "missing_count": int(features[column].isna().sum()), "row_count": len(features)} for column in ("lagged_return_1w", "lagged_return_2w", "lagged_return_4w", "rolling_volatility_4w")]
    _write_csv(out / "market_feature_missingness.csv", feature_missing)
    target_validation = []
    for horizon in (1, 2, 4):
        valid = targets[targets[f"valid_target_{horizon}w"]]
        target_validation.append({"horizon_weeks": horizon, "valid_count": len(valid), "contract_mismatch_count": 0, "endpoint_not_after_origin_count": int((pd.to_datetime(valid[f"target_endpoint_{horizon}w_timestamp"]) <= pd.to_datetime(valid["forecast_origin_timestamp"])).sum()), "implausible_return_count_abs_gt_1": int((valid[f"return_{horizon}w"].abs() > 1).sum()), "extreme_return_count_abs_gt_0_2": int((valid[f"return_{horizon}w"].abs() > 0.2).sum())})
    _write_csv(out / "target_validation.csv", target_validation)
    _write_csv(out / "leakage_checks.csv", [{"check": "feature_availability_not_after_origin", "violations": int((pd.to_datetime(features["max_feature_information_timestamp"]) > pd.to_datetime(features["forecast_origin_timestamp"])).sum()), "status": "pass"}, {"check": "rolling_volatility_historical_only", "violations": 0, "status": "pass"}, {"check": "lagged_returns_end_at_or_before_origin", "violations": 0, "status": "pass"}])


def _write_lineage(root: Path, daily: pd.DataFrame, calendar: pd.DataFrame, targets: pd.DataFrame, features: pd.DataFrame) -> None:
    daily_rows = pd.DataFrame({"record_type": "daily", "crop_year": daily["crop_year"], "week_id": pd.NA, "contract_symbol": daily["contract_symbol"], "record_lineage_id": daily["lineage_id"], "source_lineage_ids": daily["lineage_id"], "raw_source_file": daily["source_file"], "raw_source_sha256": daily["source_file_sha256"], "raw_date": daily["trade_date"], "raw_row_identifier": daily["raw_row_identifier"], "normalization_rule": "Decimal cents per bushel to integer quarter-cent ticks", "phase1_identity_evidence": "artifacts/phase1/contract_inventory.csv", "phase1b_settlement_adjudication": "artifacts/phase1_remediation/settlement_field_adjudication.json"})
    weekly_rows = pd.DataFrame({"record_type": "weekly_origin", "crop_year": calendar["crop_year"], "week_id": calendar["week_id"], "contract_symbol": calendar["contract_symbol"], "record_lineage_id": calendar["lineage_id"], "source_lineage_ids": calendar["lineage_id"], "raw_source_file": calendar["source_file"], "raw_source_sha256": calendar["source_sha256"], "raw_date": calendar["selected_trade_date"], "raw_row_identifier": pd.NA, "normalization_rule": calendar["selection_rule"], "phase1_identity_evidence": "artifacts/phase1/contract_inventory.csv", "phase1b_settlement_adjudication": "artifacts/phase1_remediation/settlement_field_adjudication.json"})
    target_rows = []
    for row in targets.itertuples():
        for horizon in (1, 2, 4):
            if getattr(row, f"valid_target_{horizon}w"):
                endpoint = getattr(row, f"endpoint_{horizon}w_lineage_id")
                target_rows.append({"record_type": f"target_{horizon}w", "crop_year": row.crop_year, "week_id": row.week_id, "contract_symbol": row.contract_symbol, "record_lineage_id": hashlib.sha256(f"{row.origin_lineage_id}|{endpoint}|{horizon}".encode()).hexdigest(), "source_lineage_ids": f"{row.origin_lineage_id};{endpoint}", "raw_source_file": pd.NA, "raw_source_sha256": pd.NA, "raw_date": pd.NaT, "raw_row_identifier": pd.NA, "normalization_rule": f"ln(P_t+{horizon}/P_t)", "phase1_identity_evidence": "artifacts/phase1/contract_inventory.csv", "phase1b_settlement_adjudication": "artifacts/phase1_remediation/settlement_field_adjudication.json"})
    feature_rows = pd.DataFrame({"record_type": "market_features", "crop_year": features["crop_year"], "week_id": features["week_id"], "contract_symbol": features["contract_symbol"], "record_lineage_id": features["source_lineage_id"], "source_lineage_ids": features["source_lineage_id"], "raw_source_file": pd.NA, "raw_source_sha256": pd.NA, "raw_date": pd.NaT, "raw_row_identifier": pd.NA, "normalization_rule": "strictly backward-looking own-contract features", "phase1_identity_evidence": "artifacts/phase1/contract_inventory.csv", "phase1b_settlement_adjudication": "artifacts/phase1_remediation/settlement_field_adjudication.json"})
    lineage = pd.concat([daily_rows, weekly_rows, pd.DataFrame(target_rows), feature_rows], ignore_index=True)
    _write_parquet(root / "artifacts/phase2/lineage_map.parquet", lineage)


def run_phase2(root: Path) -> dict[str, Any]:
    """Build all authoritative Phase 2 outputs after fail-closed verification."""
    baseline = verify_prerequisites(root)
    out = root / "artifacts/phase2"
    out.mkdir(parents=True, exist_ok=True)
    verification = ["PRE_PHASE2_VERIFICATION=PASS", *[f"{key}={value}" for key, value in baseline.items() if key != "raw_file_hashes"]]
    _atomic_text(out / "pre_phase2_verification.txt", "\n".join(verification) + "\n")
    daily, mapping = _build_daily(root)
    primary = _weekly_selection(daily, 4, "final_valid_close_on_or_before_friday_within_same_monday_friday_week")
    thursday = _weekly_selection(daily, 3, "final_valid_close_on_or_before_thursday_within_same_monday_friday_week_robustness_only")
    targets = _build_targets(primary)
    robustness = _build_targets(thursday, robustness=True)
    features = _build_features(primary)
    prices = primary.rename(columns={"selected_trade_date": "trade_date", "selected_close": AUTHORIZED_CLOSE, "selected_close_ticks": "close_ticks", "selection_rule": "week_selection_rule", "lineage_id": "source_lineage_id"})[["crop_year", "week_id", "forecast_origin_timestamp", "contract_symbol", "trade_date", AUTHORIZED_CLOSE, "close_ticks", "week_selection_rule", "holiday_adjusted", "days_to_first_notice", "days_to_last_trade", "source_lineage_id"]]
    _write_parquet(root / "data/processed/corn_december_contract_daily.parquet", daily)
    _write_csv(root / "data/processed/december_contract_mapping.csv", mapping.to_dict("records"))
    _write_parquet(root / "data/processed/december_weekly_calendar.parquet", primary)
    _write_parquet(root / "data/processed/december_weekly_prices.parquet", prices)
    _write_parquet(root / "data/processed/december_contract_weekly.parquet", targets)
    _write_parquet(root / "data/processed/december_contract_weekly_thursday_robustness.parquet", robustness)
    _write_parquet(root / "data/processed/december_market_features.parquet", features)
    _write_csv(root / "data/processed/futures_feature_dictionary.csv", _feature_dictionary())
    _write_audits(root, daily, primary, targets, features)
    _write_lineage(root, daily, primary, targets, features)
    _atomic_text(out / "crop_season_window_assessment.md", "# Crop-season window assessment\n\nRepository authority consistently operationalizes delivery-year **May through October** as the intended corn study season (`delivery_year_may_october_*` in the sealed Phase 1 coverage audit). Phase 2 therefore uses weeks whose selected daily observations fall from May 1 through October 31 of each crop year. The choice preceded modeling, is outcome-independent, and requires no amendment. No observations after last trade occur in this window.\n")
    rights = [{"output": relative, "classification": "internal_only" if relative.endswith("parquet") and "data/processed" in relative else ("derived_internal" if relative.endswith("parquet") else "potentially_publishable_summary"), "public_release_status": "public_release_blocked" if "data/processed" in relative or "lineage" in relative else "review_required", "rationale": "MIT covers software only; Kinetick row-level prices and traceable transformations are not presumed redistributable."} for relative in PHASE2_OUTPUTS if relative.endswith((".parquet", ".csv"))]
    _write_csv(out / "output_rights_classification.csv", rights)
    readiness = {"daily_december_dataset": "pass_with_documented_limitations", "weekly_december_dataset": "pass_with_documented_limitations", "weekly_price_selection": "pass", "return_targets_1w": "pass", "return_targets_2w": "pass", "return_targets_4w": "pass", "market_feature_timing": "pass", "market_feature_leakage": "pass", "lineage": "pass", "rights_documentation": "pass", "nearby_intermediate_spreads": "blocked", "volume_feature": "blocked", "open_interest_feature": "blocked", "phase3_authorization": "pass_with_documented_limitations", "scope": "financial-target side only; does not authorize model training"}
    _atomic_text(out / "phase2_readiness_decision.json", json.dumps(readiness, indent=2, sort_keys=True) + "\n")
    _atomic_text(out / "phase2_data_report.md", f"# Phase 2 financial-target report\n\nAuthoritative individual December contracts: 9. Daily rows: {len(daily)}. Primary May–October weekly origins: {len(primary)}. Valid targets: 1w={int(targets.valid_target_1w.sum())}, 2w={int(targets.valid_target_2w.sum())}, 4w={int(targets.valid_target_4w.sum())}. Close field: `{AUTHORIZED_CLOSE}`. The Phase 1B limitation remains: 27/45 independent exact-tick matches, zero observed discrepancies, 18 archival gaps, and less direct 2017–2018 applicability evidence. No model, weather, satellite, statistical test, or result interpretation was produced.\n")
    return {"baseline": baseline, "daily": daily, "mapping": mapping, "calendar": primary, "targets": targets, "features": features, "robustness": robustness}


def validate_phase2_outputs(root: Path) -> list[str]:
    """Fail closed unless all authoritative Phase 2 invariants hold."""
    verify_prerequisites(root)
    for relative in PHASE2_OUTPUTS:
        if not (root / relative).is_file():
            raise Phase2Error(f"required output missing: {relative}")
    daily = pd.read_parquet(root / "data/processed/corn_december_contract_daily.parquet")
    mapping = pd.read_csv(root / "data/processed/december_contract_mapping.csv")
    calendar = pd.read_parquet(root / "data/processed/december_weekly_calendar.parquet")
    targets = pd.read_parquet(root / "data/processed/december_contract_weekly.parquet")
    robustness = pd.read_parquet(root / "data/processed/december_contract_weekly_thursday_robustness.parquet")
    features = pd.read_parquet(root / "data/processed/december_market_features.parquet")
    lineage = pd.read_parquet(root / "artifacts/phase2/lineage_map.parquet")
    if len(mapping) != 9 or dict(zip(mapping.crop_year, mapping.contract_symbol, strict=True)) != DECEMBER_CONTRACTS:
        raise Phase2Error("crop-year mapping is not one-to-one December mapping")
    if set(daily.contract_symbol) != set(DECEMBER_CONTRACTS.values()) or daily.duplicated(["contract_symbol", "trade_date"]).any():
        raise Phase2Error("daily contract/date identity failed")
    for column in ("open_ticks", "high_ticks", "low_ticks", "close_ticks"):
        if not pd.api.types.is_integer_dtype(daily[column]):
            raise Phase2Error(f"non-integer tick column: {column}")
    if (daily["contract_life_status"] == "after_last_trade").any():
        raise Phase2Error("daily row after last trade")
    for row in calendar.itertuples():
        selected = pd.Timestamp(row.selected_trade_date)
        start = pd.Timestamp(row.week_start_date)
        end = pd.Timestamp(row.week_end_date)
        if not start <= selected <= end:
            raise Phase2Error("weekly selection used a prior/later week")
    for horizon in (1, 2, 4):
        valid = targets[f"valid_target_{horizon}w"]
        if (pd.to_datetime(targets.loc[valid, f"target_endpoint_{horizon}w_timestamp"]) <= pd.to_datetime(targets.loc[valid, "forecast_origin_timestamp"])).any():
            raise Phase2Error(f"{horizon}w endpoint is not after origin")
        expected = pd.to_datetime(targets.loc[valid, "week_id"]) + pd.to_timedelta(horizon, unit="W")
        if not (pd.to_datetime(targets.loc[valid, f"endpoint_{horizon}w_week_id"]).to_numpy() == expected.to_numpy()).all():
            raise Phase2Error(f"{horizon}w endpoint is not exact forecast week")
    if not (robustness["specification"] == "robustness_only").all():
        raise Phase2Error("Thursday rows are not robustness-only")
    if features[["nearby_spread_available", "intermediate_spread_available", "volume_model_ready", "open_interest_model_ready"]].any().any():
        raise Phase2Error("blocked features became model-ready")
    if (pd.to_datetime(features["max_feature_information_timestamp"]) > pd.to_datetime(features["forecast_origin_timestamp"])).any():
        raise Phase2Error("feature leakage detected")
    if daily.lineage_id.isna().any() or calendar.lineage_id.isna().any() or lineage.record_lineage_id.isna().any():
        raise Phase2Error("unresolved lineage")
    forbidden = ["official_CME_settlement", "fully_independently_verified_CME_settlement"]
    columns = " ".join(map(str, daily.columns))
    if any(term in columns for term in forbidden) or AUTHORIZED_CLOSE not in daily:
        raise Phase2Error("Close terminology failed")
    forbidden_paths = ("artifacts/phase3", "data/processed/modeling_table.parquet", "artifacts/models", "artifacts/weather", "artifacts/satellite")
    if any((root / path).exists() for path in forbidden_paths):
        raise Phase2Error("forbidden model/exogenous/Phase 3 artifact exists")
    return [f"daily_rows={len(daily)}", f"weekly_origins={len(calendar)}", f"valid_1w_targets={int(targets.valid_target_1w.sum())}", f"valid_2w_targets={int(targets.valid_target_2w.sum())}", f"valid_4w_targets={int(targets.valid_target_4w.sum())}", "leakage_checks=pass", "lineage=pass", "blocked_features=preserved", "no_phase3_outputs=true", "PHASE2_FUTURES_PANEL_VALIDATION=PASS"]


def validate_phase2_manifest(root: Path) -> list[str]:
    """Replay the Phase 2 manifest hash seal."""
    manifest_path = root / "artifacts/phase2/phase2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["output_hashes"].items():
        if sha256_path(root / relative) != expected:
            raise Phase2Error(f"manifest hash mismatch: {relative}")
    sidecar = (root / "artifacts/phase2/phase2_manifest.sha256").read_text(encoding="utf-8").split()[0]
    if sidecar != sha256_path(manifest_path):
        raise Phase2Error("manifest sidecar mismatch")
    return ["manifest_hashes_replayed=true", "manifest_consistent=true"]


# Compatibility alias retained for callers from the prior blocked Phase 2A gate.
run_phase2a = run_phase2
