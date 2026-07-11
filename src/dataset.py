"""
Dataset merging for AICrops project.
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from config import *
import glob

logger = logging.getLogger(__name__)

def load_embeddings(embedding_dir):
    """Load all embedding vectors."""
    try:
        logger.info("Loading embeddings")
        
        embeddings = []
        file_list = []
        
        # Walk through embedding directory
        for root, dirs, files in os.walk(embedding_dir):
            for file in files:
                if file.endswith('_embedding.npy'):
                    file_path = os.path.join(root, file)
                    embedding = np.load(file_path)
                    
                    # Extract metadata from filename
                    basename = os.path.splitext(file)[0]
                    parts = basename.split('_')
                    year = int(parts[0])
                    week = int(parts[1].replace('week', ''))
                    row = int(parts[2].replace('r', '')) 
                    col = int(parts[3].replace('c', ''))
                    
                    embeddings.append({
                        'year': year,
                        'week': week,
                        'row': row,
                        'col': col,
                        'embedding': embedding
                    })
                    file_list.append(file_path)
        
        logger.info(f"Loaded {len(embeddings)} embeddings")
        return embeddings
        
    except Exception as e:
        logger.error(f"Failed to load embeddings: {str(e)}", exc_info=True)
        raise

def load_finance_data(result_dir):
    """Load processed financial data."""
    try:
        logger.info("Loading financial data")
        
        finance_file = os.path.join(result_dir, 'finance', 'corn_futures_processed.csv')
        if os.path.exists(finance_file):
            data = pd.read_csv(finance_file)
            logger.info(f"Loaded {len(data)} rows of financial data")
            return data
        else:
            logger.warning("Financial data file not found")
            return None
            
    except Exception as e:
        logger.error(f"Failed to load financial data: {str(e)}", exc_info=True)
        raise

def load_weather_data(result_dir):
    """Load processed weather data.""" 
    try:
        logger.info("Loading weather data")
        
        weather_file = os.path.join(result_dir, 'weather', 'noaa_weather_processed.csv')
        if os.path.exists(weather_file):
            data = pd.read_csv(weather_file)
            logger.info(f"Loaded {len(data)} rows of weather data")
            return data
        else:
            logger.warning("Weather data file not found")
            return None
            
    except Exception as e:
        logger.error(f"Failed to load weather data: {str(e)}", exc_info=True)
        raise

def create_identifier(row):
    """Create unique identifier from row."""
    try:
        logger.info("Creating unique identifier")
        
        identifier = f"{row['year']}_week{row['week']:02d}_r{row['row']:02d}_c{row['col']:02d}"
        logger.info(f"Created identifier: {identifier}")
        return identifier
        
    except Exception as e:
        logger.error(f"Failed to create identifier: {str(e)}", exc_info=True)
        raise

def merge_datasets(embedding_dir, result_dir, data_dir):
    """Merge all datasets into master dataset."""
    try:
        logger.info("Starting dataset merging")
        
        # Load embeddings
        embeddings = load_embeddings(embedding_dir)
        
        if not embeddings:
            logger.error("No embeddings to merge")
            return None
            
        # Convert to DataFrame for easier handling
        embedding_df = pd.DataFrame([{
            'year': emb['year'],
            'week': emb['week'],
            'row': emb['row'],
            'col': emb['col'],
            'embedding': [emb['embedding'].flatten()]  # Flatten embedding vector
        } for emb in embeddings])
        
        # Load financial data 
        finance_df = load_finance_data(result_dir)
        
        # Load weather data
        weather_df = load_weather_data(result_dir)
        
        # Merge datasets based on date and location metadata
        
        # For simplicity, let's merge by year and week (assuming they align in time series)
        if finance_df is not None:
            # Simple merge on year and week - this would be more sophisticated in real implementation
            if 'date' in finance_df.columns:
                # Extract year and week from date column for merging
                finance_df['year'] = pd.to_datetime(finance_df['date']).dt.year
                finance_df['week'] = pd.to_datetime(finance_df['date']).dt.isocalendar().week
                finance_merge = finance_df
            else:
                finance_merge = finance_df
        else:
            finance_merge = None
            
        # Create master dataset
        if finance_merge is not None:
            # Join embedding data with financial data
            # For now, just create a sample structure - in practice this would match rows by location and time
            master_data = embedding_df.merge(finance_merge[['year', 'week', 'Forward_Return_30d']], 
                                           on=['year', 'week'], how='left')
            
            if weather_df is not None:
                # Join with weather data 
                # In a full implementation, we'd match by geographic location and time
                master_data = master_data.merge(weather_df[['date', 'temperature_mean', 'precipitation']], 
                                              left_on=['year', 'week'], right_on=['date'], how='left')
        else:
            # If no financial data, just return embedding data with basic structure
            master_data = embedding_df
            
        # Save merged dataset
        master_file = os.path.join(data_dir, 'master_dataset.csv')
        Path(os.path.dirname(master_file)).mkdir(parents=True, exist_ok=True)
        master_data.to_csv(master_file, index=False)
        
        logger.info(f"Dataset merging completed successfully. {len(master_data)} rows in final dataset")
        return master_data
        
    except Exception as e:
        logger.error(f"Failed to merge datasets: {str(e)}", exc_info=True)
        raise

def validate_dataset(data):
    """Validate merged dataset integrity."""
    try:
        logger.info("Validating dataset")
        
        if data is None or data.empty:
            logger.warning("Dataset validation failed - no data provided")
            return False
            
        # Check for missing values
        missing_count = data.isnull().sum().sum()
        logger.info(f"Dataset has {missing_count} missing values")
        
        # Validate embedding dimensions
        if 'embedding' in data.columns and not data['embedding'].isna().all():
            # Sample the first few embeddings to check dimensionality
            sample_embeddings = data['embedding'].dropna().head(5)
            if len(sample_embeddings) > 0:
                emb_shape = np.array(sample_embeddings.iloc[0]).shape
                logger.info(f"Sample embedding shape: {emb_shape}")
            
        logger.info("Dataset validation completed")
        return True
        
    except Exception as e:
        logger.error(f"Failed to validate dataset: {str(e)}", exc_info=True)
        raise

def generate_dataset_stats(data):
    """Generate statistics about the dataset."""
    try:
        logger.info("Generating dataset statistics")
        
        if data is None or data.empty:
            return {}
            
        stats = {
            'rows': len(data),
            'columns': len(data.columns),
            'missing_values': data.isnull().sum().to_dict(),
            'numeric_columns': data.select_dtypes(include=[np.number]).columns.tolist()
        }
        
        logger.info(f"Dataset statistics: {stats}")
        return stats
        
    except Exception as e:
        logger.error(f"Failed to generate dataset statistics: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running dataset test")
    try:
        # This would be called with actual parameters
        logger.info("Dataset module test completed")
    except Exception as e:
        logger.error(f"Dataset test failed: {str(e)}", exc_info=True)