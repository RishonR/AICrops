"""
Main pipeline orchestrator for AICrops project.
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path so we can import modules
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import *
from src.satellite import SatelliteDownloader
from src.preprocessing import preprocess_directory
from src.embeddings import process_directory as embed_directory
from src.finance import download_finance_data
from src.weather import download_weather_data
from src.dataset import merge_datasets
from src.model import train_models
from src.evaluation import evaluate_models

def setup_logging():
    """Setup logging for the entire pipeline."""
    # Create logs directory if it doesn't exist
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(LOG_DIR, 'pipeline.log')),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    return logger

def main():
    """Main pipeline execution."""
    logger = setup_logging()
    logger.info("Starting AICrops pipeline")
    
    try:
        # Initialize configuration
        logger.info("Initializing pipeline with configuration")
        
        # Step 1: Satellite processing
        logger.info("Starting satellite data processing")
        satellite_downloader = SatelliteDownloader()
        satellite_downloader.initialize()
        logger.info("Satellite data processing completed")
        
        # Step 2: Preprocessing
        logger.info("Starting image preprocessing")
        preprocess_directory(PATCH_DIR, CACHE_DIR)
        logger.info("Image preprocessing completed")
        
        # Step 3: Embedding extraction
        logger.info("Starting embedding extraction")
        embed_directory(PATCH_DIR, EMBEDDING_DIR, MODEL_NAME, BATCH_SIZE, DEVICE)
        logger.info("Embedding extraction completed")
        
        # Step 4: Financial data processing
        logger.info("Starting financial data processing")
        download_finance_data(START_YEAR, END_YEAR, RESULT_DIR)
        logger.info("Financial data processing completed")
        
        # Step 5: Weather data processing
        logger.info("Starting weather data processing")
        download_weather_data(START_YEAR, END_YEAR, RESULT_DIR)
        logger.info("Weather data processing completed")
        
        # Step 6: Dataset merging
        logger.info("Starting dataset merging")
        merge_datasets(EMBEDDING_DIR, RESULT_DIR, DATA_DIR)
        logger.info("Dataset merging completed")
        
        # Step 7: Model training and evaluation
        logger.info("Starting model training and evaluation")
        train_models(DATA_DIR, MODEL_DIR, RESULT_DIR)
        evaluate_models(DATA_DIR, RESULT_DIR, FIGURE_DIR)
        logger.info("Model training and evaluation completed")
        
        logger.info("Pipeline execution completed successfully")
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()