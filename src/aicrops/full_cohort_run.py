"""Complete-schedule candidate orchestration; never source or inference admission."""

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .full_cohort_replay import replay_full_cohort_fold
from .full_cohort_reporting import assemble_full_cohort_pairs, describe_full_cohort
from .full_cohort_training import fit_full_cohort_fold, fold_scopes, sha, write_json
from .m1_m2 import ESTIMATORS
from .m3_training import LAGS, META, M3TrainingError


def seal_code_archive(root, path, expected, *, resume=False):
    """Retain the exact source/lock bytes; verify them again on explicit resume."""
    root, path = Path(root).resolve(), Path(path)
    members = {}
    for name, digest in expected.items():
        source = Path(name).resolve()
        if not source.is_relative_to(root) or sha(source) != digest:
            raise M3TrainingError("as-run code must match sealed files within the checkout")
        members[source.relative_to(root).as_posix()] = (source, digest)
    if not resume:
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, (source, _) in members.items():
                archive.write(source, member)
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != len(members) or set(archive.namelist()) != set(members):
            raise M3TrainingError("as-run code archive inventory differs")
        for member, (_, digest) in members.items():
            if hashlib.sha256(archive.read(member)).hexdigest() != digest:
                raise M3TrainingError("as-run code archive bytes differ")


def complete_schedule(panel, oracle):
    """Check every original outer/inner membership before any model is fitted."""
    if (
        panel.row_id.duplicated().any()
        or not panel.season.isin(range(2017, 2025)).all()
        or set(panel.horizon_weeks) != {1, 2, 4}
    ):
        raise M3TrainingError("complete unique development panel, horizons 1/2/4 required")
    panel = panel.copy()
    for column in ("feature_cutoff", "target_end"):
        if any(pd.Timestamp(v).tzinfo is None for v in panel[column]):
            raise M3TrainingError("aware original development timestamps required")
        panel[column] = pd.to_datetime(panel[column], utc=True)
    if len(oracle) != 12:
        raise M3TrainingError("all twelve frozen comparator memberships required")
    result = []
    for horizon in (1, 2, 4):
        selected = (
            panel.loc[panel.horizon_weeks.eq(horizon)]
            .sort_values(["season", "feature_cutoff", "row_id"])
            .reset_index(drop=True)
        )
        for year in (2021, 2022, 2023, 2024):
            train, score, inner = fold_scopes(selected, year)
            references = [
                r for r in oracle if r["horizon_weeks"] == horizon and r["test_year"] == year
            ]
            actual = [
                dict(
                    validation_year=y,
                    train_row_ids=t.row_id.tolist(),
                    score_row_ids=v.row_id.tolist(),
                )
                for y, t, v in inner
            ]
            if (
                len(references) != 1
                or train.empty
                or score.empty
                or references[0]["train_row_ids"] != train.row_id.tolist()
                or references[0]["score_row_ids"] != score.row_id.tolist()
                or references[0]["inner_folds"] != actual
            ):
                raise M3TrainingError("actual run plan differs from frozen M2 membership")
            for lag in LAGS:
                result.append(
                    dict(
                        horizon_weeks=horizon,
                        test_year=year,
                        satellite_lag=lag,
                        train_row_ids=train.row_id.tolist(),
                        score_row_ids=score.row_id.tolist(),
                        inner_folds=actual,
                    )
                )
    return result


def checked_fold(panel, provider, task, output, *, seed=1729):
    """Resume only an immutable, replayed fold with identical source and scope."""
    output = Path(output)
    if not output.exists():
        fit_full_cohort_fold(
            panel,
            provider,
            test_year=task["test_year"],
            lag=task["satellite_lag"],
            output=output,
            seed=seed,
        )
    provider._verify()
    # Replay checks the complete inventory before loading trusted local models.
    replay = replay_full_cohort_fold(output)
    lineage = json.loads((output / "lineage.json").read_text(encoding="utf-8"))
    expected = dict(
        test_year=task["test_year"],
        satellite_lag=task["satellite_lag"],
        horizon_weeks=task["horizon_weeks"],
        seed=seed,
        source_manifest_sha256=provider.sha,
        input_classification=provider.manifest["classification"],
        study_design=provider.design.provenance(),
        train_row_ids=task["train_row_ids"],
        score_row_ids=task["score_row_ids"],
    )
    if any(lineage.get(k) != value for k, value in expected.items()):
        raise M3TrainingError("saved fold differs from requested source, seed or exact scope")
    tuning = lineage["inner_tuning"]
    for scope in task["inner_folds"]:
        rows = [r for r in tuning if r["validation_year"] == scope["validation_year"]]
        if not rows or any(
            r["train_row_ids"] != scope["train_row_ids"]
            or r["score_row_ids"] != scope["score_row_ids"]
            for r in rows
        ):
            raise M3TrainingError("saved tuning scope differs from frozen comparator")
    predictions = pd.read_parquet(output / "predictions.parquet")
    if (
        set(predictions.estimator) != set(ESTIMATORS)
        or not predictions.satellite_lag.eq(task["satellite_lag"]).all()
        or not predictions.horizon_weeks.eq(task["horizon_weeks"]).all()
        or not predictions.season.eq(task["test_year"]).all()
    ):
        raise M3TrainingError("saved forecast identity differs from requested fold")
    original = panel.set_index("row_id").loc[task["score_row_ids"], META[1:]]
    for _, group in predictions.groupby("estimator"):
        saved = group.set_index("row_id")[META[1:]]
        for frame in (saved, original):
            for column in ("feature_cutoff", "target_end"):
                frame[column] = pd.to_datetime(frame[column], utc=True)
        try:
            pd.testing.assert_frame_equal(saved, original, check_dtype=False)
        except AssertionError as error:
            raise M3TrainingError("saved forecast times differ from original panel") from error
    return predictions, replay


def execute_schedule(panel, provider, baseline, schedule, output, *, threads=1):
    """Run every declared fold, replay it, and save complete paired descriptions.

    The caller seals configuration and input files before invoking this function.
    An interrupted staging fold is never deleted or silently refitted.
    """
    output = Path(output)
    expected_keys = {
        (h, y, lag) for h in (1, 2, 4) for y in (2021, 2022, 2023, 2024) for lag in LAGS
    }
    keys = [(r["horizon_weeks"], r["test_year"], r["satellite_lag"]) for r in schedule]
    if len(keys) != 48 or set(keys) != expected_keys or threads < 1:
        raise M3TrainingError("complete forty-eight fold schedule and positive threads required")
    predictions, receipts = [], []
    with threadpool_limits(limits=threads):
        for task in schedule:
            h, year, lag = task["horizon_weeks"], task["test_year"], task["satellite_lag"]
            selected = panel.loc[panel.horizon_weeks.eq(h)].copy()
            folder = output / "folds" / f"h{h}_{year}_{lag}"
            values, replay = checked_fold(selected, provider, task, folder)
            predictions.append(values)
            receipts.append(
                dict(
                    horizon_weeks=h,
                    test_year=year,
                    satellite_lag=lag,
                    fold_manifest_sha256=sha(folder / "manifest.json"),
                    **replay,
                )
            )
            write_json(
                output / "progress.json",
                dict(
                    status="RUNNING_CANDIDATE_FITS",
                    completed_folds=len(receipts),
                    required_folds=48,
                    physical_source_admitted=False,
                    inferential_statistics_activated=False,
                ),
            )
    candidates = pd.concat(predictions, ignore_index=True)
    pairs, expected = assemble_full_cohort_pairs(baseline, candidates, design=provider.design)
    pooled, yearly, losses = describe_full_cohort(pairs, expected, design=provider.design)
    provider._verify()
    for name, frame in (
        ("predictions", candidates),
        ("paired_forecasts", pairs),
        ("expected_membership", expected),
        ("pooled", pooled),
        ("yearly", yearly),
        ("paired_losses", losses),
    ):
        path = output / f"{name}.parquet"
        if path.exists():
            raise M3TrainingError("refusing to overwrite saved full-run evidence")
        frame.to_parquet(path, index=False)
    write_json(output / "fold_replays.json", receipts)
    write_json(
        output / "progress.json",
        dict(
            status="COMPLETE_CANDIDATE_FITS_AND_DESCRIPTIONS",
            completed_folds=48,
            required_folds=48,
            physical_source_admitted=False,
            inferential_statistics_activated=False,
        ),
    )
    return dict(
        status="COMPLETE_REPLAYED_FITTING_AND_DESCRIPTIVE_CANDIDATE",
        completed_folds=len(receipts),
        outer_forecast_rows=len(candidates),
        saved_models=sum(r["saved_models"] for r in receipts),
        input_classification=provider.manifest["classification"],
        study_design=provider.design.provenance(),
        physical_source_admitted=False,
        inferential_statistics_activated=False,
        terminal_2025_outcomes_opened=False,
        all_three_research_questions_complete=False,
        public_release="PRIVATE_PENDING_RIGHTS_REVIEW",
    )
