import os
import yfinance as yf
import pandas as pd
import logging

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_data(symbol: str, period: str = config.FETCH_PERIOD, interval: str = config.FETCH_INTERVAL) -> pd.DataFrame:
    """
    Fetches historical stock data for a given symbol using yfinance.

    Args:
        symbol (str): The stock ticker symbol.
        period (str): The period of data to download.
        interval (str): The interval of the data.

    Returns:
        pd.DataFrame: A DataFrame containing the historical data or an empty DataFrame if fetching fails.
    """
    logging.info(f"Fetching data for {symbol}...")
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)

        if df.empty:
            logging.warning(f"No data returned for {symbol}. It might be delisted or the symbol is incorrect.")
            return df

        # Ensure index is datetime and localized/timezone-naive as needed
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # Optional: you can drop unneeded columns
        if 'Dividends' in df.columns:
            df.drop(columns=['Dividends'], inplace=True)
        if 'Stock Splits' in df.columns:
            df.drop(columns=['Stock Splits'], inplace=True)

        return df

    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return pd.DataFrame()

def save_data(df: pd.DataFrame, symbol: str):
    """
    Saves the fetched data to a CSV file.

    Args:
        df (pd.DataFrame): The stock data DataFrame.
        symbol (str): The stock ticker symbol.
    """
    if df.empty:
        logging.warning(f"Dataframe is empty for {symbol}. Nothing to save.")
        return

    filepath = os.path.join(config.DATA_DIR, f"{symbol}.csv")
    try:
        df.to_csv(filepath)
        logging.info(f"Data for {symbol} successfully saved to {filepath}.")
    except Exception as e:
        logging.error(f"Failed to save data for {symbol}: {e}")

def fetch_and_save_all():
    """
    Fetches and saves data for all symbols specified in the config.
    """
    for symbol in config.SYMBOLS:
        df = fetch_data(symbol)
        if not df.empty:
            save_data(df, symbol)

if __name__ == "__main__":
    fetch_and_save_all()
