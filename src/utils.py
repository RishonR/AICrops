"""
Utility functions for AICrops project.
"""

import os
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from config import *
import time
import functools

def setup_logging():
    """Setup logging for the entire project."""
    # Create logs directory if it doesn't exist
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    
    # Configure logging with multiple handlers
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(LOG_DIR, 'main.log')),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Logging setup completed")
    return logger

def validate_environment():
    """Validate that required environment is ready."""
    logger = logging.getLogger(__name__)
    logger.info("Validating environment")
    
    # Check directory structure
    required_dirs = [
        DATA_DIR, 
        PATCH_DIR,
        EMBEDDING_DIR,
        RESULT_DIR,
        MODEL_DIR,
        FIGURE_DIR,
        LOG_DIR,
        RAW_DIR,
        SENTINEL_DIR,
        FINANCE_DIR,
        WEATHER_DIR,
        PROCESSED_DIR,
        METADATA_DIR,
        CACHE_DIR
    ]
    
    for dir_path in required_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        
    logger.info("Environment validation completed successfully")
    return True

def get_file_count(directory):
    """Get count of files in a directory."""
    logger = logging.getLogger(__name__)
    logger.info(f"Counting files in {directory}")
    
    if not os.path.exists(directory):
        return 0
        
    count = 0
    for root, dirs, files in os.walk(directory):
        count += len(files)
        
    logger.info(f"Found {count} files in {directory}")
    return count

def time_it(func):
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger = logging.getLogger(__name__)
        logger.info(f"{func.__name__} executed in {end_time - start_time:.2f} seconds")
        return result
    return wrapper

def merge_dicts(dict1, dict2):
    """Merge two dictionaries."""
    logger = logging.getLogger(__name__)
    logger.info("Merging dictionaries")
    
    merged = dict1.copy()
    merged.update(dict2)
    
    logger.info("Dictionaries merged successfully") 
    return merged

def safe_create_directory(path):
    """Safely create directory if it doesn't exist."""
    logger = logging.getLogger(__name__)
    logger.info(f"Creating directory: {path}")
    
    Path(path).mkdir(parents=True, exist_ok=True)
    
    logger.info("Directory created successfully")
    return path

def format_datetime(dt):
    """Format datetime for logging."""
    return dt.strftime("%Y-%m-%d %H:%M:%S")

def validate_data_integrity(data, data_type="dataset"):
    """Validate basic data integrity."""
    logger = logging.getLogger(__name__)
    logger.info(f"Validating {data_type} integrity")
    
    if data is None:
        logger.warning(f"{data_type} is None")
        return False
        
    if isinstance(data, (pd.DataFrame, pd.Series)):
        # Check for missing values
        missing_count = data.isnull().sum().sum()
        if missing_count > 0:
            logger.warning(f"Found {missing_count} missing values in {data_type}")
        
        logger.info(f"{data_type} has {len(data)} rows and {len(data.columns) if hasattr(data, 'columns') else 'N/A'} columns")
    
    elif isinstance(data, np.ndarray):
        # Check for invalid values
        if np.isnan(data).any() or np.isinf(data).any():
            logger.warning(f"Found NaN or Inf values in {data_type}")
        
        logger.info(f"{data_type} has shape {data.shape}")
        
    logger.info(f"{data_type} integrity check completed")
    return True

def create_checkpoint_file(name, description=""):
    """Create checkpoint file."""
    logger = logging.getLogger(__name__)
    logger.info(f"Creating checkpoint: {name}")
    
    checkpoint_dir = os.path.join(LOG_DIR, 'checkpoints')
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = os.path.join(checkpoint_dir, f"{name}.ckpt")
    
    with open(checkpoint_path, 'w') as f:
        f.write(f"Checkpoint created: {name}\n")
        f.write(f"Description: {description}\n")
        f.write(f"Timestamp: {format_datetime(pd.Timestamp.now())}\n")
        
    logger.info(f"Checkpoint file created at {checkpoint_path}")
    return checkpoint_path

def read_checkpoint_file(checkpoint_path):
    """Read checkpoint file."""
    logger = logging.getLogger(__name__)
    logger.info(f"Reading checkpoint: {checkpoint_path}")
    
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            content = f.read()
            
        logger.info("Checkpoint file read successfully")
        return content
    else:
        logger.warning(f"Checkpoint file not found: {checkpoint_path}")
        return None

def log_execution_step(step_name):
    """Log execution step."""
    logger = logging.getLogger(__name__)
    logger.info(f"Executing step: {step_name}")
    
    # Create detailed log entry
    timestamp = format_datetime(pd.Timestamp.now())
    return f"[{timestamp}] Executing: {step_name}"

# Test the implementation when running directly
if __name__ == "__main__":
    setup_logging()
    validate_environment()
    print("Utils module test completed successfully")