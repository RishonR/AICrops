"""
Unit tests for AICrops project modules.
"""

import unittest
import sys
import os

# Add src directory to path 
sys.path.insert(0, '/c/AICrops/src')

from config import *
from src.satellite import SatelliteDownloader
from src.preprocessing import preprocess_directory
from src.embeddings import process_directory as embed_directory
from src.finance import download_and_process_finance
from src.weather import download_and_process_weather
from src.dataset import merge_datasets

class TestConfig(unittest.TestCase):
    """Test configuration values."""
    
    def test_config_values(self):
        """Test that config values are correctly set."""
        self.assertEqual(STATE, "Illinois")
        self.assertEqual(START_YEAR, 2019)
        self.assertEqual(END_YEAR, 2021)
        self.assertEqual(GRID_ROWS, 20)
        self.assertEqual(GRID_COLS, 20)
        self.assertEqual(BATCH_SIZE, 16)
        self.assertIn(MODEL_NAME, ["ibm/nasa-prithvi"])

class TestSatelliteModule(unittest.TestCase):
    """Test satellite module functionality."""
    
    def test_satellite_downloader_creation(self):
        """Test that SatelliteDownloader can be instantiated."""
        downloader = SatelliteDownloader()
        self.assertIsNotNone(downloader)
        
    def test_initialization_placeholder(self):
        """Placeholder for initialization tests."""
        # Tests would require Earth Engine setup
        self.assertTrue(True)

class TestFinanceModule(unittest.TestCase):
    """Test finance module functionality."""
    
    def test_finance_download_function_exists(self):
        """Test that finance download function exists."""
        # Test import and basic structure, not actual download
        self.assertTrue(callable(download_and_process_finance))
        
class TestWeatherModule(unittest.TestCase):  
    """Test weather module functionality."""
    
    def test_weather_download_function_exists(self):
        """Test that weather download function exists."""
        # Test import and basic structure, not actual download
        self.assertTrue(callable(download_and_process_weather))

class TestDatasetModule(unittest.TestCase):
    """Test dataset module functionality."""
    
    def test_merge_datasets_exists(self):
        """Test that merge datasets function exists."""
        # Test import 
        self.assertTrue(callable(merge_datasets))

if __name__ == '__main__':
    unittest.main()