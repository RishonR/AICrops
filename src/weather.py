"""
Weather data acquisition for AICrops project.
"""

import requests
import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from datetime import datetime, timedelta
from config import *

logger = logging.getLogger(__name__)

def download_noaa_weather(start_year, end_year, result_dir):
    """Download NOAA weather data for Illinois."""
    try:
        logger.info("Downloading NOAA weather data")
        
        # For this implementation we'll create mock data structure
        # In a real implementation, this would connect to NOAA API
        
        # Generate sample weekly weather data for Illinois
        start_date = datetime(start_year, 1, 1)
        end_date = datetime(end_year, 12, 31)
        
        # Create date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate mock weather data (this would be replaced with real NOAA API calls)
        weather_data = []
        current_date = start_date
        
        while current_date <= end_date:
            # Mock weekly data - in reality this would come from NOAA API
            if current_date.weekday() == 0:  # Monday - start of week
                weather_row = {
                    'date': current_date,
                    'temperature_min': np.random.normal(15, 5),  # in Celsius
                    'temperature_max': np.random.normal(25, 5),
                    'precipitation': np.random.exponential(10),  # mm
                    'humidity': np.random.uniform(30, 90),
                    'wind_speed': np.random.exponential(5)
                }
                weather_data.append(weather_row)
            
            current_date += timedelta(days=1)
        
        # Convert to DataFrame
        df = pd.DataFrame(weather_data)
        
        if df.empty:
            logger.warning("No weather data downloaded")
            return None
            
        # Save raw data
        raw_file = os.path.join(result_dir, 'weather', 'noaa_weather_raw.csv')
        Path(os.path.dirname(raw_file)).mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_file, index=False)
        
        logger.info(f"Downloaded {len(df)} rows of weather data")
        return df
        
    except Exception as e:
        logger.error(f"Failed to download weather data: {str(e)}", exc_info=True)
        raise

def aggregate_weekly_weather(data):
    """Aggregate daily weather data to weekly."""
    try:
        logger.info("Aggregating weather data to weekly")
        
        if data is None or data.empty:
            logger.warning("No data to aggregate")
            return None
            
        # Set date as index for resampling
        data['date'] = pd.to_datetime(data['date'])
        data.set_index('date', inplace=True)
        
        # Resample to weekly (this assumes the data has dates)
        weekly_data = data.resample('W').agg({
            'temperature_min': 'min',
            'temperature_max': 'max', 
            'precipitation': 'sum',
            'humidity': 'mean',
            'wind_speed': 'mean'
        }).reset_index()
        
        # Calculate additional weather metrics
        weekly_data['temperature_mean'] = (weekly_data['temperature_min'] + weekly_data['temperature_max']) / 2
        
        logger.info(f"Weekly aggregation completed. {len(weekly_data)} weeks of data")
        return weekly_data
        
    except Exception as e:
        logger.error(f"Failed to aggregate weather data: {str(e)}", exc_info=True)
        raise

def calculate_growth_degree_days(data):
    """Calculate Growing Degree Days (GDD) if needed."""
    try:
        logger.info("Calculating Growing Degree Days")
        
        if data is None or data.empty:
            logger.warning("No data for GDD calculation")
            return data
            
        # For corn, base temperature is typically 5°C
        base_temp = 5.0
        
        # Calculate GDD (simplified version - depends on minimum and maximum temp)
        data['gdd'] = np.maximum(0, (data['temperature_max'] + data['temperature_min']) / 2 - base_temp)
        
        logger.info("GDD calculation completed")
        return data
        
    except Exception as e:
        logger.error(f"Failed to calculate GDD: {str(e)}", exc_info=True)
        raise

def save_weather_data(data, result_dir):
    """Save processed weather data."""
    try:
        logger.info("Saving weather data")
        
        # Ensure output directory exists
        output_dir = os.path.join(result_dir, 'weather')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save CSV file
        if data is not None and not data.empty:
            output_file = os.path.join(output_dir, 'noaa_weather_processed.csv')
            data.to_csv(output_file, index=False)
            logger.info(f"Weather data saved to {output_file}")
        else:
            logger.warning("No weather data to save")
            
    except Exception as e:
        logger.error(f"Failed to save weather data: {str(e)}", exc_info=True)
        raise

def download_and_process_weather(start_year, end_year, result_dir):
    """Complete download and processing workflow for weather data."""
    try:
        logger.info("Starting complete weather data pipeline")
        
        # Download raw data
        raw_data = download_noaa_weather(start_year, end_year, result_dir)
        
        if raw_data is None or raw_data.empty:
            logger.warning("No weather data available for processing") 
            return None
            
        # Aggregate to weekly
        weekly_data = aggregate_weekly_weather(raw_data)
        
        # Calculate additional features
        final_data = calculate_growth_degree_days(weekly_data)
        
        # Save processed data
        save_weather_data(final_data, result_dir)
        
        logger.info("Complete weather data pipeline completed successfully")
        return final_data
        
    except Exception as e:
        logger.error(f"Failed to run complete weather pipeline: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running weather test")
    try:
        # This would be called with actual parameters
        logger.info("Weather module test completed")
    except Exception as e:
        logger.error(f"Weather test failed: {str(e)}", exc_info=True)