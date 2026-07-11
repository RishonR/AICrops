# AICrops Project

A comprehensive AI-powered agricultural monitoring system that integrates satellite imagery, weather data, and financial indicators to predict crop yield and price movements.

## Overview

This project implements an end-to-end pipeline for:
1. Satellite image acquisition and processing
2. Feature embedding with foundation models
3. Weather data integration 
4. Financial market analysis (corn futures)
5. Machine learning models for prediction
6. Model evaluation and visualization

## Project Structure

```
AICrops/
├── config.py              # Main configuration file
├── pipeline.py            # Main execution pipeline
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── src/                   # Source code modules
│   ├── satellite.py       # Satellite data acquisition
│   ├── preprocessing.py   # Image preprocessing 
│   ├── embeddings.py      # Foundation model inference
│   ├── finance.py         # Financial data processing
│   ├── weather.py         # Weather data processing
│   ├── dataset.py         # Dataset merging and processing
│   ├── model.py           # Machine learning models
│   ├── evaluation.py      # Model evaluation and analysis
│   └── utils.py           # Utility functions
├── data/                  # Data directory  
│   ├── raw/               # Raw data files
│   ├── patches/           # Image patches
│   ├── embeddings/        # Embedding vectors  
│   ├── finance/           # Financial data
│   ├── weather/           # Weather data
│   ├── processed/         # Processed datasets
│   └── metadata/          # Metadata files
├── models/                # Trained model files
├── results/               # Model outputs and metrics
├── figures/               # Visualization outputs
├── logs/                  # Log files
└── tests/                 # Unit tests
```

## Key Features

### 1. Satellite Data Processing
- Uses Google Earth Engine for satellite image acquisition
- Generates 20x20 spatial grid over Illinois  
- Processes Sentinel-2 imagery with cloud masking
- Creates weekly composites for analysis

### 2. Foundation Model Embeddings  
- Utilizes IBM/NASA Prithvi foundation model
- Extracts feature vectors from image patches
- Supports batch processing for efficiency

### 3. Data Integration
- Combines satellite, weather, and financial data
- Creates unified dataset for training
- Implements robust data validation

### 4. Machine Learning Pipeline
- Implements multiple ML models (linear regression, random forest, XGBoost, LightGBM)
- Supports model evaluation and comparison 
- Provides feature importance analysis

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure the system by modifying `config.py` as needed

3. Run the pipeline:
```bash
python pipeline.py
```

## Requirements

See `requirements.txt` for a complete list of dependencies.

## Usage 

The main execution is handled through the `pipeline.py` script which orchestrates all components:

1. `satellite.py` - Acquires and processes satellite imagery
2. `preprocessing.py` - Preprocesses images into standard format  
3. `embeddings.py` - Extracts features using foundation models
4. `finance.py` - Downloads and processes financial data
5. `weather.py` - Downloads weather data for Illinois region
6. `dataset.py` - Merges all datasets together
7. `model.py` - Trains prediction models
8. `evaluation.py` - Evaluates and visualizes model performance

## Configuration

Main configuration is in `config.py`:
- Study area: Illinois
- Time period: 2019-2021  
- Grid resolution: 20x20 cells
- Satellite bands: B2, B3, B4, B8 (visible spectrum)
- Prediction horizon: 30 days

## License

This project is licensed under the MIT License - see the LICENSE file for details.