# config.py

# Configuration settings for the MLB Betting Analyzer project

import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'retrosheet')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')

# Model parameters
MODEL_PARAMS = {
    'learning_rate': 0.01,
    'n_estimators': 100,
    'max_depth': 5,
}

# Year range for analysis
YEAR_RANGE = range(2010, 2022)  # 2010 to 2021 inclusive

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(levelname)s - %(message)s',
}