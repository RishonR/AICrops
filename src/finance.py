"""
Financial data acquisition for AICrops project.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from config import *

logger = logging.getLogger(__name__)

def download_finance_data(start_year, end_year, result_dir):
    """Download corn futures data."""
    try:
        logger.info("Downloading corn futures data")
        
        # Use corn futures ticker
        # Corn futures symbol on Yahoo Finance 
        corn_ticker = "ZC=F"  # Corn futures
        
        # Download data for the specified years
        start_date = f"{start_year}-01-01"
        end_date = f"{end_year}-12-31"
        
        data = yf.download(corn_ticker, start=start_date, end=end_date)
        
        if data.empty:
            logger.warning("No financial data downloaded")
            return None
            
        # Save raw data
        raw_file = os.path.join(result_dir, 'finance', 'corn_futures_raw.csv')
        Path(os.path.dirname(raw_file)).mkdir(parents=True, exist_ok=True)
        data.to_csv(raw_file)
        
        logger.info(f"Downloaded {len(data)} rows of corn futures data")
        return data
        
    except Exception as e:
        logger.error(f"Failed to download financial data: {str(e)}", exc_info=True)
        raise

def calculate_returns(data, horizon=30):
    """Calculate returns over specified horizon."""
    try:
        logger.info(f"Calculating returns over {horizon}-day horizon")
        
        # Calculate simple daily return
        data['Return'] = data['Close'].pct_change()
        
        # Calculate return over specified horizon (forward looking)
        data[f'Forward_Return_{horizon}d'] = data['Close'].shift(-horizon) / data['Close'] - 1
        
        # Remove NaN rows
        data = data.dropna()
        
        logger.info(f"Returns calculated. Found {len(data)} valid return observations")
        return data
        
    except Exception as e:
        logger.error(f"Failed to calculate returns: {str(e)}", exc_info=True)
        raise

def calculate_volatility(data, window=30):
    """Calculate rolling volatility."""
    try:
        logger.info(f"Calculating rolling volatility with {window}-day window")
        
        # Calculate daily returns if not already done
        if 'Return' not in data.columns:
            data['Return'] = data['Close'].pct_change()
            
        # Calculate rolling volatility (standard deviation of returns)
        data[f'Volatility_{window}d'] = data['Return'].rolling(window=window).std()
        
        # Remove NaN rows
        data = data.dropna()
        
        logger.info(f"Volatility calculated. Found {len(data)} valid volatility observations")
        return data
        
    except Exception as e:
        logger.error(f"Failed to calculate volatility: {str(e)}", exc_info=True)
        raise

def calculate_features(data):
    """Calculate financial features including momentum, etc."""
    try:
        logger.info("Calculating financial features")
        
        # Calculate various technical indicators and features
        if 'Return' not in data.columns:
            data['Return'] = data['Close'].pct_change()
            
        # Moving averages
        data['MA_5'] = data['Close'].rolling(window=5).mean()
        data['MA_10'] = data['Close'].rolling(window=10).mean()
        data['MA_20'] = data['Close'].rolling(window=20).mean()
        
        # Momentum indicators
        data['Momentum_10'] = data['Close'] - data['Close'].shift(10)
        data['Momentum_30'] = data['Close'] - data['Close'].shift(30)
        
        # Volume features 
        data['Volume_MA'] = data['Volume'].rolling(window=5).mean()
        data['Volume_Ratio'] = data['Volume'] / data['Volume_MA']
        
        # Remove NaN rows
        data = data.dropna()
        
        logger.info(f"Financial features calculated. Found {len(data)} valid feature observations")
        return data
        
    except Exception as e:
        logger.error(f"Failed to calculate financial features: {str(e)}", exc_info=True)
        raise

def save_finance_data(data, result_dir):
    """Save processed financial data."""
    try:
        logger.info("Saving financial data")
        
        # Ensure output directory exists
        output_dir = os.path.join(result_dir, 'finance')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save CSV file
        if data is not None and not data.empty:
            output_file = os.path.join(output_dir, 'corn_futures_processed.csv')
            data.to_csv(output_file)
            logger.info(f"Financial data saved to {output_file}")
        else:
            logger.warning("No financial data to save")
            
    except Exception as e:
        logger.error(f"Failed to save financial data: {str(e)}", exc_info=True)
        raise

def download_and_process_finance(start_year, end_year, result_dir):
    """Complete download and processing workflow for financial data."""
    try:
        logger.info("Starting complete financial data pipeline")
        
        # Download raw data
        raw_data = download_finance_data(start_year, end_year, result_dir)
        
        if raw_data is None or raw_data.empty:
            logger.warning("No financial data available for processing")
            return None
        
        # Calculate returns
        data_with_returns = calculate_returns(raw_data)
        
        # Calculate volatility
        data_with_volatility = calculate_volatility(data_with_returns) 
        
        # Calculate additional features
        final_data = calculate_features(data_with_volatility)
        
        # Save processed data
        save_finance_data(final_data, result_dir)
        
        logger.info("Complete financial data pipeline completed successfully")
        return final_data
        
    except Exception as e:
        logger.error(f"Failed to run complete finance pipeline: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running finance test")
    try:
        # This would be called with actual parameters
        logger.info("Finance module test completed")
    except Exception as e:
        logger.error(f"Finance test failed: {str(e)}", exc_info=True)