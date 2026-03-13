"""
Centralized settings for the AI Stock Signal System.
"""

import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_files")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Stock Symbols (NSE example)
# Note: For yfinance, NSE stocks usually have the '.NS' suffix
SYMBOLS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]

# Data Fetching Settings
FETCH_PERIOD = "2y"  # How much historical data to fetch
FETCH_INTERVAL = "1d"  # Daily data

# Technical Indicator Settings
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
SMA_FAST = 20
SMA_SLOW = 50
BB_LENGTH = 20
BB_STD = 2.0

# Labelling Settings
FUTURE_DAYS = 10
TARGET_RETURN_PCT = 5.0  # 5%

# Modeling Settings
CV_FOLDS = 5
RANDOM_STATE = 42

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
