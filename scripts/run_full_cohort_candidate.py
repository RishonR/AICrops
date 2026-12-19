"""Run the complete approved M3 candidate, saved-fit replay and paired descriptions.

Real canonical source assembly/admission remains an upstream dependency. This
command cannot admit physical sources, activate inference or complete RQ2/RQ3.
Default is preflight only; --execute explicitly starts fitting trusted local data.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aicrops.full_cohort_provider import FullCohortFeatureProvider  # noqa: E402
from aicrops.full_cohort_reporting import load_frozen_baseline  # noqa: E402
from aicrops.full_cohort_run import (  # noqa: E402
    complete_schedule,
    execute_schedule,
    seal_code_archive,
)
from aicrops.full_cohort_training import sha, write_json  # noqa: E402
from aicrops.m3_training import META, M3TrainingError  # noqa: E402
from aicrops.research_design import FullCohortStudyDesign  # noqa: E402

PANEL_SHA = "853ac5c7912bb8909629b438d193d4190870493028f55536fbd5f845fd09dbc5"
ORACLE_SHA = "e2784be799ae6b35ada0bff600613ab1d7f8ac3423f0d39ab5c8d935c0d71647"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-manifest", "panel", "membership-oracle", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--us-coverage", type=float, choices=(0.7, 0.8, 0.9), default=0.7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or (args.output.exists() and not args.resume):
        raise M3TrainingError("positive threads and a new output or explicit --resume required")
    if (args.output / "result.json").exists():
        raise M3TrainingError("completed runs cannot be overwritten")
    if sha(args.panel) != PANEL_SHA or sha(args.membership_oracle) != ORACLE_SHA:
        raise M3TrainingError("exact frozen development panel and membership oracle required")
    metadata = pd.read_parquet(args.panel, columns=META)
    if len(metadata) != 589 or not metadata.season.isin(range(2017, 2025)).all():
        raise M3TrainingError("development-only full original cohort required before target access")
    oracle = json.loads(args.membership_oracle.read_text(encoding="utf-8"))
    schedule = complete_schedule(metadata, oracle)
    design = FullCohortStudyDesign(
        ROOT / "artifacts/research_design/hybrid_full_cohort_20261025/authority.json"
    )
    provider = FullCohortFeatureProvider(
        args.source_manifest,
        args.source_manifest_sha256,
        args.output / "transforms",
        design=design,
        us_coverage_minimum=args.us_coverage,
    )
    if provider.manifest["classification"] != "REAL_SOURCE_CANDIDATE":
        raise M3TrainingError("this command requires the real canonical candidate")
    baseline = load_frozen_baseline(args.baseline)
    code = [
        Path(__file__),
        *sorted((ROOT / "src/aicrops").rglob("*.py")),
        *(ROOT / name for name in ("pyproject.toml", "uv.lock")),
    ]
    inputs = [args.source_manifest, args.panel, args.membership_oracle, args.baseline]
    config = dict(
        study_design=design.provenance(),
        inputs_sha256={str(p.resolve()): sha(p) for p in inputs},
        code_sha256={str(p.resolve()): sha(p) for p in code},
        us_coverage=args.us_coverage,
        threads=args.threads,
        seed=1729,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            joblib=joblib.__version__,
        ),
    )
    config_path = args.output / "configuration.json"
    if args.resume:
        if (
            not config_path.is_file()
            or json.loads(config_path.read_text(encoding="utf-8")) != config
            or json.loads((args.output / "schedule.json").read_text()) != schedule
        ):
            raise M3TrainingError("resume inputs, code, environment or schedule changed")
    else:
        args.output.mkdir(parents=True)
        write_json(config_path, config)
        write_json(args.output / "schedule.json", schedule)
    seal_code_archive(
        ROOT, args.output / "code_as_run.zip", config["code_sha256"], resume=args.resume
    )
    if not args.execute:
        print(
            json.dumps(
                dict(
                    status="PREFLIGHT_ONLY_NO_MODELS_FITTED",
                    planned_folds=48,
                    source_admitted=False,
                    inference_activated=False,
                )
            )
        )
        return
    try:
        panel = pd.read_parquet(args.panel)
        result = execute_schedule(
            panel, provider, baseline, schedule, args.output, threads=args.threads
        )
        if result["outer_forecast_rows"] != 2344 or result["saved_models"] != 696:
            raise M3TrainingError("complete original forecast/model inventory differs")
        for path, digest in config["inputs_sha256"].items():
            if sha(path) != digest:
                raise M3TrainingError("run input changed during execution")
        for path, digest in config["code_sha256"].items():
            if sha(path) != digest:
                raise M3TrainingError("run code changed during execution")
        result["artifact_sha256"] = {
            p.relative_to(args.output).as_posix(): sha(p)
            for p in sorted(args.output.rglob("*"))
            if p.is_file()
        }
        receipt = args.output / "result.json"
        write_json(receipt, result)
        print(json.dumps({
            **{key: value for key, value in result.items() if key != "artifact_sha256"},
            "result_sha256": sha(receipt),
        }))
    except Exception as error:
        failure = args.output / f"failure_{len(list(args.output.glob('failure_*.json'))):04d}.json"
        write_json(
            failure,
            dict(
                status="FAILED_NOT_COMPLETE",
                error_type=type(error).__name__,
                error=str(error),
                source_admitted=False,
                inference_activated=False,
            ),
        )
        raise


if __name__ == "__main__":
    main()
