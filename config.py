"""
Configuration file for AICrops project.
"""

import os
from pathlib import Path

# Project directories
PROJECT_DIR = "/c/AICrops"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
PATCH_DIR = os.path.join(DATA_DIR, "patches") 
EMBEDDING_DIR = os.path.join(DATA_DIR, "embeddings")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
FIGURE_DIR = os.path.join(PROJECT_DIR, "figures")  
LOG_DIR = os.path.join(PROJECT_DIR, "logs")

# Study area configuration
STATE = "Illinois"
START_YEAR = 2019
END_YEAR = 2021

# Spatial grid configuration
GRID_ROWS = 20
GRID_COLS = 20

# Satellite configuration  
BANDS = ["B2", "B3", "B4", "B8"]  # Visible spectrum bands
MODEL_NAME = "ibm/nasa-prithvi"
BATCH_SIZE = 16

# Device configuration
DEVICE = "cuda" if os.path.exists("/dev/nvidia0") else "cpu"

# Random seed for reproducibility
RANDOM_SEED = 42

# Data paths for key directories
RAW_DIR = os.path.join(DATA_DIR, "raw")
SENTINEL_DIR = os.path.join(DATA_DIR, "sentinel")
FINANCE_DIR = os.path.join(DATA_DIR, "finance")
WEATHER_DIR = os.path.join(DATA_DIR, "weather") 
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
METADATA_DIR = os.path.join(DATA_DIR, "metadata")
CACHE_DIR = os.path.join(DATA_DIR, "cache")

# Create directories if they don't exist
for dir_path in [
    DATA_DIR, PATCH_DIR, EMBEDDING_DIR, RESULT_DIR, MODEL_DIR, 
    FIGURE_DIR, LOG_DIR, RAW_DIR, SENTINEL_DIR, FINANCE_DIR,
    WEATHER_DIR, PROCESSED_DIR, METADATA_DIR, CACHE_DIR 
]:
    Path(dir_path).mkdir(parents=True, exist_ok=True)