import os
import matplotlib.pyplot as plt
import pandas as pd
import logging
import joblib

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def plot_signals(df: pd.DataFrame, symbol: str):
    """
    Generates a chart showing price action and predicted BUY signals.

    Args:
        df (pd.DataFrame): Dataframe with features and 'Close' price.
        symbol (str): Stock ticker symbol.
    """
    if df.empty:
        logging.error(f"Cannot plot empty dataframe for {symbol}.")
        return

    model_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_model.pkl")
    features_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_features.pkl")

    if not os.path.exists(model_filepath) or not os.path.exists(features_filepath):
        logging.warning(f"Model or features missing for {symbol}. Will only plot price.")
        predictions_available = False
    else:
        try:
            model = joblib.load(model_filepath)
            features = joblib.load(features_filepath)
            predictions_available = True
        except Exception as e:
            logging.error(f"Failed to load model for plotting {symbol}: {e}")
            predictions_available = False

    plot_df = df.copy()

    if predictions_available:
        # Predict on valid data points
        valid_df = plot_df.dropna(subset=features).copy()
        if not valid_df.empty:
            X = valid_df[features]
            predictions = model.predict(X)
            valid_df['Predicted_Signal'] = predictions

            # Merge predictions back to main dataframe
            plot_df = plot_df.join(valid_df[['Predicted_Signal']], how='left')
        else:
            plot_df['Predicted_Signal'] = 0
    else:
        plot_df['Predicted_Signal'] = 0

    # Plot
    plt.figure(figsize=(14, 7))
    plt.plot(plot_df.index, plot_df['Close'], label=f"{symbol} Close Price", color='black', alpha=0.6)

    # Plot BUY signals (if any)
    buy_signals = plot_df[plot_df['Predicted_Signal'] == 1]
    if not buy_signals.empty:
        plt.scatter(buy_signals.index, buy_signals['Close'], label='BUY Signal', marker='^', color='green', s=100)

    # Adding title and labels
    plt.title(f"{symbol} Price Action & AI BUY Signals")
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    # Save plot
    output_filepath = os.path.join(config.OUTPUT_DIR, f"{symbol}_chart.png")
    try:
        plt.savefig(output_filepath, bbox_inches='tight')
        logging.info(f"Saved chart for {symbol} to {output_filepath}")
    except Exception as e:
        logging.error(f"Failed to save chart for {symbol}: {e}")
    finally:
        plt.close()
