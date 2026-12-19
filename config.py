"""
Configuration module for the AICrops research pipeline.

All path resolution is cross-platform via pathlib.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

# ─── Project Root (cross-platform) ──────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Paths:
    """All filesystem paths used by the pipeline."""
    root: Path = _PROJECT_ROOT
    data: Path = field(default_factory=lambda: _PROJECT_ROOT / "data")
    raw: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "raw")
    sentinel: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "sentinel")
    patches: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "patches")
    embeddings: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "embeddings")
    finance: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "finance")
    weather: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "weather")
    processed: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "processed")
    metadata: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "metadata")
    cache: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "cache")
    models: Path = field(default_factory=lambda: _PROJECT_ROOT / "models")
    results: Path = field(default_factory=lambda: _PROJECT_ROOT / "results")
    figures: Path = field(default_factory=lambda: _PROJECT_ROOT / "figures")
    logs: Path = field(default_factory=lambda: _PROJECT_ROOT / "logs")
    checkpoints: Path = field(default_factory=lambda: _PROJECT_ROOT / "checkpoints")
    experiments: Path = field(default_factory=lambda: _PROJECT_ROOT / "experiments")
    benchmarks: Path = field(default_factory=lambda: _PROJECT_ROOT / "benchmarks")
    paper: Path = field(default_factory=lambda: _PROJECT_ROOT / "paper")
    notes: Path = field(default_factory=lambda: _PROJECT_ROOT / "notebooks")

    @property
    def all_paths(self) -> list[Path]:
        return [
            self.data, self.raw, self.sentinel, self.patches,
            self.embeddings, self.finance, self.weather,
            self.processed, self.metadata, self.cache,
            self.models, self.results, self.figures,
            self.logs, self.checkpoints, self.experiments,
            self.benchmarks, self.paper, self.notes,
        ]

    def ensure_all(self) -> None:
        for p in self.all_paths:
            p.mkdir(parents=True, exist_ok=True)


# ─── Singleton path instance ────────────────────────────────────────────
paths = Paths()

# Backwards-compatible scalar aliases (used by existing modules via `from config import *`)
PROJECT_DIR: str = str(paths.root)
DATA_DIR: str = str(paths.data)
PATCH_DIR: str = str(paths.patches)
EMBEDDING_DIR: str = str(paths.embeddings)
RESULT_DIR: str = str(paths.results)
MODEL_DIR: str = str(paths.models)
FIGURE_DIR: str = str(paths.figures)
LOG_DIR: str = str(paths.logs)
RAW_DIR: str = str(paths.raw)
SENTINEL_DIR: str = str(paths.sentinel)
FINANCE_DIR: str = str(paths.finance)
WEATHER_DIR: str = str(paths.weather)
PROCESSED_DIR: str = str(paths.processed)
METADATA_DIR: str = str(paths.metadata)
CACHE_DIR: str = str(paths.cache)

# ─── Study area ────────────────────────────────────────────────────────
STATE: str = "Illinois"
START_YEAR: int = 2019
END_YEAR: int = 2021

# ─── Spatial grid ──────────────────────────────────────────────────────
GRID_ROWS: int = 20
GRID_COLS: int = 20

# ─── Sentinel configuration ────────────────────────────────────────────
BANDS: list[str] = ["B2", "B3", "B4", "B8"]  # Red, Green, NIR, SWIR
PATCH_SIZE: int = 32  # reduced from 256 for faster synthetic experimentation
CLOUD_THRESHOLD: float = 0.1

# ─── Foundation model ──────────────────────────────────────────────────
EMBEDDING_MODEL_NAME: str = "ibm/nasa-prithvi-100m-plus"
EMBEDDING_DIM: int = 768   # Prithvi hidden dimension — overridden at load time
# Legacy compatibility alias. New code must configure encoders externally.
MODEL_NAME: str = EMBEDDING_MODEL_NAME

# ─── Training ──────────────────────────────────────────────────────────
BATCH_SIZE: int = 16
VALIDATION_SPLIT: float = 0.2
RANDOM_SEED: int = 42
# Device selection belongs to optional model backends; importing configuration is CPU-safe.
DEVICE: str = "cpu"

# ─── Financial tickers ────────────────────────────────────────────────
AGRICULTURAL_TICKERS: list[str] = [
    "ZC=F", "ZS=F", "ZW=F",  # corn, soybean, wheat futures
    "DBA",  # Invesco DB Agriculture Fund
]

# ─── Logging ──────────────────────────────────────────────────────────
LOG_LEVEL: int = logging.INFO
LOG_FORMAT: str = "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s"
