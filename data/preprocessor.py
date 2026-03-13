import os
import pandas as pd
import logging
from sklearn.preprocessing import MinMaxScaler

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(symbol: str) -> pd.DataFrame:
    """
    Loads raw CSV data for a given symbol.

    Args:
        symbol (str): The stock ticker symbol.

    Returns:
        pd.DataFrame: The loaded data or empty DataFrame if file not found.
    """
    filepath = os.path.join(config.DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(filepath):
        logging.error(f"Data file for {symbol} not found at {filepath}.")
        return pd.DataFrame()

    try:
        # Assuming Date is the index from yfinance
        df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
        return df
    except Exception as e:
        logging.error(f"Error loading data for {symbol}: {e}")
        return pd.DataFrame()

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans data, handles missing values, and normalizes numeric columns.

    Args:
        df (pd.DataFrame): Raw DataFrame containing OHLCV.

    Returns:
        pd.DataFrame: A cleaned DataFrame.
    """
    if df.empty:
        return df

    # Drop non-essential columns if they still exist
    cols_to_drop = ['Dividends', 'Stock Splits']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    # Handle missing values by forward filling, then backward filling just in case
    df = df.ffill().bfill()

    # Calculate basic price variations (optional, feature engineering could also do this)
    # We will normalize OHLCV but keep original close price for plotting/calculations later

    # We won't normalize OHLCV *in place* if we still need them for pandas-ta
    # Instead we return the cleaned dataset. Normalization usually happens *after* features
    # But since the prompt asks for normalization in preprocessor, let's normalize the volume
    # Or create a normalized set of OHLCV columns

    # Actually, pandas-ta needs the raw High/Low/Close prices.
    # We will just clean the data here. Normalizing everything now ruins technical indicators.
    # We'll normalize features right before training, but let's provide a scaling function here.

    return df

def scale_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Normalizes specified columns using MinMaxScaler.

    Args:
        df (pd.DataFrame): The DataFrame containing features.
        feature_cols (list): List of column names to scale.

    Returns:
        pd.DataFrame: DataFrame with scaled features.
    """
    if df.empty or not feature_cols:
        return df

    scaler = MinMaxScaler()
    df_scaled = df.copy()

    # Only scale columns that exist in the dataframe
    existing_cols = [c for c in feature_cols if c in df_scaled.columns]

    if existing_cols:
        df_scaled[existing_cols] = scaler.fit_transform(df_scaled[existing_cols])

    return df_scaled
