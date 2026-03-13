import pandas as pd
import logging

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates binary labels for machine learning.
    Label is 1 (BUY) if the stock price rises by a target percentage
    within the target number of future days, otherwise 0.

    Args:
        df (pd.DataFrame): Dataframe with 'Close' price.

    Returns:
        pd.DataFrame: DataFrame with added 'Label' column.
    """
    if df.empty or 'Close' not in df.columns:
        logging.warning("Dataframe is empty or missing 'Close' column. Cannot label data.")
        return df

    # Shift close prices forward to see the future close price N days from now
    df['Future_Close'] = df['Close'].shift(-config.FUTURE_DAYS)

    # Calculate percentage return over the N days
    df['Future_Return_Pct'] = ((df['Future_Close'] - df['Close']) / df['Close']) * 100

    # 1 if return >= target %, 0 otherwise
    df['Label'] = (df['Future_Return_Pct'] >= config.TARGET_RETURN_PCT).astype(int)

    # Drop intermediate columns
    df.drop(columns=['Future_Close', 'Future_Return_Pct'], inplace=True)

    # Note: The last N days will have NaNs in 'Future_Close', resulting in false 0 labels
    # We should ideally drop them for training, but keep them for prediction.
    # We will let the trainer handle dropping recent unlabelled rows, or drop them here
    # but keep the last row for predicting today.
    # Actually, shifting causes NaNs in Future_Close, and Future_Return_Pct becomes NaN.
    # So `(NaN >= 5.0)` is False. Thus it creates label 0.

    return df
