import pandas as pd
import pandas_ta as ta
import logging

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes and appends technical indicators to the DataFrame using pandas-ta.

    Indicators:
    - RSI
    - MACD (MACD, Histogram, Signal)
    - SMA (20, 50)
    - Bollinger Bands (Lower, Mid, Upper)
    - Volume Ratio (Volume / 20-day SMA Volume)

    Args:
        df (pd.DataFrame): OHLCV DataFrame.

    Returns:
        pd.DataFrame: DataFrame with newly added technical indicator columns.
    """
    if df.empty:
        logging.warning("Received empty DataFrame. Cannot compute indicators.")
        return df

    # Work on a copy to avoid SettingWithCopyWarning
    df = df.copy()

    try:
        # 1. RSI
        df.ta.rsi(length=config.RSI_PERIOD, append=True)

        # 2. MACD
        df.ta.macd(fast=config.MACD_FAST, slow=config.MACD_SLOW, signal=config.MACD_SIGNAL, append=True)

        # 3. SMA (20 and 50)
        df.ta.sma(length=config.SMA_FAST, append=True)
        df.ta.sma(length=config.SMA_SLOW, append=True)

        # 4. Bollinger Bands
        df.ta.bbands(length=config.BB_LENGTH, std=config.BB_STD, append=True)

        # 5. Volume Ratio
        # Compute a 20-day SMA of Volume to compare against current volume
        df['Vol_SMA_20'] = df.ta.sma(close=df['Volume'], length=20)
        df['Volume_Ratio'] = df['Volume'] / df['Vol_SMA_20']

        # Drop intermediate column
        df.drop(columns=['Vol_SMA_20'], inplace=True)

        # Clean up any NaNs created by lagging indicators
        df.dropna(inplace=True)

    except Exception as e:
        logging.error(f"Error computing technical indicators: {e}")

    return df
