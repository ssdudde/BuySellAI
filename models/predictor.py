import os
import pandas as pd
import logging
import joblib

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def predict(df: pd.DataFrame, symbol: str) -> dict:
    """
    Loads the saved model and predicts the current market signal.

    Args:
        df (pd.DataFrame): Dataframe with latest features (must include the last row).
        symbol (str): The stock ticker symbol.

    Returns:
        dict: A dictionary containing the prediction signal and confidence score.
    """
    if df.empty:
        logging.error(f"Cannot predict {symbol} with empty dataframe.")
        return {'Signal': 'ERROR', 'Confidence': 0.0, 'Price': 0.0}

    model_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_model.pkl")
    features_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_features.pkl")

    if not os.path.exists(model_filepath) or not os.path.exists(features_filepath):
        logging.error(f"Model or features not found for {symbol}.")
        return {'Signal': 'ERROR', 'Confidence': 0.0, 'Price': 0.0}

    try:
        model = joblib.load(model_filepath)
        features = joblib.load(features_filepath)
    except Exception as e:
        logging.error(f"Failed to load model for {symbol}: {e}")
        return {'Signal': 'ERROR', 'Confidence': 0.0, 'Price': 0.0}

    # Extract the latest row (the current day)
    latest_data = df.iloc[-1:]
    current_price = latest_data['Close'].values[0]

    # Verify all required features are present
    missing_features = [f for f in features if f not in latest_data.columns]
    if missing_features:
        logging.error(f"Missing features for {symbol} prediction: {missing_features}")
        return {'Signal': 'ERROR', 'Confidence': 0.0, 'Price': current_price}

    X_latest = latest_data[features]

    try:
        # Get probability of class 1 (BUY)
        prob = model.predict_proba(X_latest)[0]
        buy_prob = prob[1]

        # We can set a threshold for BUY, default is 0.5 from standard predict,
        # but we can output BUY if prob > 0.5 else HOLD.
        if buy_prob >= 0.5:
            signal = "BUY"
            confidence = buy_prob
        else:
            signal = "HOLD"
            # Confidence in HOLD is probability of class 0
            confidence = prob[0]

        return {
            'Signal': signal,
            'Confidence': round(confidence * 100, 2), # as percentage
            'Price': round(current_price, 2)
        }

    except Exception as e:
        logging.error(f"Prediction failed for {symbol}: {e}")
        return {'Signal': 'ERROR', 'Confidence': 0.0, 'Price': current_price}
