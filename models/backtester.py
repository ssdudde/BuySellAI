import os
import pandas as pd
import logging
import joblib

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def backtest(df: pd.DataFrame, symbol: str) -> dict:
    """
    Simulates trading using the trained model over the historical data.
    Buys at Close if Signal=1, holds for FUTURE_DAYS, then sells at Close.

    Args:
        df (pd.DataFrame): Dataframe containing 'Close' price and computed features.
        symbol (str): Stock ticker symbol.

    Returns:
        dict: Backtest metrics (win rate, total return, number of trades).
    """
    model_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_model.pkl")
    features_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_features.pkl")

    if not os.path.exists(model_filepath) or not os.path.exists(features_filepath):
        logging.error(f"Cannot run backtest: model or features missing for {symbol}.")
        return {}

    try:
        model = joblib.load(model_filepath)
        features = joblib.load(features_filepath)
    except Exception as e:
        logging.error(f"Failed to load model for backtesting {symbol}: {e}")
        return {}

    # Extract historical dataset (excluding rows missing features)
    bt_df = df.copy()

    # Determine which rows we can predict on
    # We will just predict on the entire dataset and see what would have happened

    missing_features = [f for f in features if f not in bt_df.columns]
    if missing_features:
        logging.error(f"Missing features for backtest {symbol}: {missing_features}")
        return {}

    # Drop rows with NaNs in features
    bt_df.dropna(subset=features, inplace=True)
    if bt_df.empty:
        logging.warning(f"No valid data points for backtesting {symbol}.")
        return {}

    X = bt_df[features]
    predictions = model.predict(X)
    bt_df['Predicted_Signal'] = predictions

    # Initialize Backtest Variables
    initial_capital = 10000.0  # Starting with $10,000 for relative calc
    capital = initial_capital
    trades = 0
    winning_trades = 0

    # We simulate a simple strategy:
    # If Predicted_Signal == 1 today, we buy at tomorrow's Open (or today's Close).
    # We hold for FUTURE_DAYS, then sell at that day's Close.
    # To keep it simple, we buy at today's Close and sell at Close N days later.
    # Note: Overlapping trades can happen. We just compute individual trade returns.

    # Find indices where Signal is 1
    buy_indices = bt_df.index[bt_df['Predicted_Signal'] == 1].tolist()

    # Filter out buys that are too close to the end (can't complete FUTURE_DAYS)
    # We can use integer positions instead of datetime index for easier look-ahead
    bt_df = bt_df.reset_index()
    buy_positions = bt_df[bt_df['Predicted_Signal'] == 1].index.tolist()

    trade_returns = []

    for idx in buy_positions:
        sell_idx = idx + config.FUTURE_DAYS
        if sell_idx < len(bt_df):
            buy_price = bt_df.loc[idx, 'Close']
            sell_price = bt_df.loc[sell_idx, 'Close']

            trade_return = (sell_price - buy_price) / buy_price
            trade_returns.append(trade_return)

            trades += 1
            if trade_return > 0:
                winning_trades += 1

    # Calculate metrics
    if trades > 0:
        win_rate = (winning_trades / trades) * 100
        # Compounded return: Product of (1 + trade_return)
        total_return_multiplier = 1.0
        for r in trade_returns:
            total_return_multiplier *= (1 + r)

        total_return_pct = (total_return_multiplier - 1) * 100

        logging.info(f"--- {symbol} Backtest Results ---")
        logging.info(f"Total Trades: {trades}")
        logging.info(f"Winning Trades: {winning_trades}")
        logging.info(f"Win Rate: {win_rate:.2f}%")
        logging.info(f"Total Return: {total_return_pct:.2f}%")

        return {
            'Trades': trades,
            'Win Rate (%)': round(win_rate, 2),
            'Total Return (%)': round(total_return_pct, 2)
        }
    else:
        logging.info(f"No trades generated for {symbol} during backtest.")
        return {
            'Trades': 0,
            'Win Rate (%)': 0.0,
            'Total Return (%)': 0.0
        }
