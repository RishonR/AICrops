"""
Image preprocessing for AICrops project.
"""

import os
import numpy as np
import rasterio
import torch
from pathlib import Path
import logging
from config import *

logger = logging.getLogger(__name__)

def load_tiff(file_path):
    """Load GeoTIFF file."""
    try:
        logger.info(f"Loading TIFF: {file_path}")
        
        with rasterio.open(file_path) as src:
            # Read the image data 
            data = src.read()
            
            # Get metadata for reference
            meta = src.meta.copy()
            
        logger.info(f"TIFF loaded successfully, shape: {data.shape}")
        return data, meta
    except Exception as e:
        logger.error(f"Failed to load TIFF {file_path}: {str(e)}", exc_info=True)
        raise

def normalize(data):
    """Normalize image data."""
    try:
        logger.info("Normalizing image data")
        
        # Normalize to [0,1] range
        if data.max() > 0:
            normalized = data / data.max()
        else:
            normalized = data
            
        logger.info("Image data normalized successfully")
        return normalized
    except Exception as e:
        logger.error(f"Failed to normalize image data: {str(e)}", exc_info=True)
        raise

def resize(data, target_size=(256, 256)):
    """Resize image to target size."""
    try:
        logger.info(f"Resizing image to {target_size}")
        
        # Simple resizing (may be improved with interpolation methods)
        if len(data.shape) == 3:
            resized = np.resize(data, (data.shape[0], target_size[0], target_size[1]))
        else:
            resized = np.resize(data, target_size)
            
        logger.info("Image resized successfully")
        return resized
    except Exception as e:
        logger.error(f"Failed to resize image: {str(e)}", exc_info=True)
        raise

def convert_dtype(data, dtype=np.float32):
    """Convert data type."""
    try:
        logger.info(f"Converting data type to {dtype}")
        
        converted = data.astype(dtype)
        
        logger.info("Data type converted successfully")
        return converted
    except Exception as e:
        logger.error(f"Failed to convert data type: {str(e)}", exc_info=True)
        raise

def convert_tensor(data):
    """Convert numpy array to PyTorch tensor."""
    try:
        logger.info("Converting to PyTorch tensor")
        
        # Convert to tensor
        tensor = torch.from_numpy(data).float()
        
        logger.info("Converted to PyTorch tensor successfully")
        return tensor
    except Exception as e:
        logger.error(f"Failed to convert to tensor: {str(e)}", exc_info=True)
        raise

def save_processed(input_path, output_path):
    """Process and save a single image."""
    try:
        logger.info(f"Processing image: {input_path}")
        
        # Load image
        data, meta = load_tiff(input_path)
        
        # Normalize
        normalized = normalize(data)
        
        # Resize 
        resized = resize(normalized)
        
        # Convert to tensor
        tensor = convert_tensor(resized)
        
        # Save as numpy array
        np.save(output_path, tensor.numpy())
        
        logger.info(f"Image processed and saved: {output_path}")
        return tensor
        
    except Exception as e:
        logger.error(f"Failed to process image {input_path}: {str(e)}", exc_info=True)
        raise

def preprocess_directory(input_dir, output_dir):
    """Process entire directory of images."""
    try:
        logger.info(f"Preprocessing directory: {input_dir}")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Walk through input directory
        processed_count = 0
        
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if file.endswith('.tif'):
                    input_path = os.path.join(root, file)
                    
                    # Generate output path 
                    rel_path = os.path.relpath(root, input_dir)
                    output_subdir = os.path.join(output_dir, rel_path)
                    Path(output_subdir).mkdir(parents=True, exist_ok=True)
                    
                    filename = os.path.splitext(file)[0]
                    output_path = os.path.join(output_subdir, f"{filename}.npy")
                    
                    # Process image
                    save_processed(input_path, output_path)
                    processed_count += 1
                    
        logger.info(f"Preprocessing completed. Processed {processed_count} images")
        return processed_count
        
    except Exception as e:
        logger.error(f"Failed to preprocess directory {input_dir}: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running preprocessing test")
    try:
        # This would be called with actual directories
        logger.info("Preprocessing module test completed")
    except Exception as e:
        logger.error(f"Preprocessing test failed: {str(e)}", exc_info=True)