"""Train reusable AICrops models from the audited local multimodal panel."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from aicrops.publication import build_feature_sets
from aicrops.training import TrainingSpec, run_training

DEFAULT_PANEL = Path("experiments/final-exploratory-proxy-v8/data/audited_multihorizon_panel.csv")
SELECTED_FEATURE_SETS = (
    "conventional_controls",
    "controls_plus_indices",
    "controls_plus_all_satellite",
)


def main() -> None:
    """Validate the local panel and execute an atomic CPU-parallel training replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--estimators", type=int, default=1_000)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=1729)
    arguments = parser.parse_args()

    if not arguments.panel.is_file():
        raise FileNotFoundError(f"audited training panel is missing: {arguments.panel}")
    panel = pd.read_csv(arguments.panel)
    available = build_feature_sets(panel)
    feature_sets = {name: available[name] for name in SELECTED_FEATURE_SETS}
    output = arguments.output or Path("experiments") / (
        "local-training-replay-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    result = run_training(
        panel,
        feature_sets,
        output,
        TrainingSpec(
            model_seed=arguments.seed,
            random_forest_estimators=arguments.estimators,
            random_forest_min_samples_leaf=3,
            random_forest_jobs=arguments.jobs,
        ),
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "model_count": result.model_count,
                "output": str(result.output_directory.resolve()),
                "scientific_status": "training_replay_not_new_empirical_evidence",
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
