import os
import pandas as pd
import numpy as np
import logging
import joblib

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model(df: pd.DataFrame, symbol: str):
    """
    Trains an ensemble model (XGBoost + Random Forest) on the provided dataset
    and saves the best model to disk.

    Args:
        df (pd.DataFrame): The labeled dataset.
        symbol (str): The stock symbol (used for saving the model).
    """
    if df.empty or 'Label' not in df.columns:
        logging.error(f"Invalid dataset for training {symbol}.")
        return

    # Drop the last FUTURE_DAYS rows because we don't have true labels for them yet
    train_df = df.iloc[:-config.FUTURE_DAYS].copy()

    # Define features
    exclude_cols = ['Label', 'Open', 'High', 'Low', 'Close', 'Volume']
    features = [col for col in train_df.columns if col not in exclude_cols]

    if not features:
        logging.error(f"No features available for training {symbol}.")
        return

    X = train_df[features]
    y = train_df['Label']

    # Class distribution check
    if len(y.unique()) < 2:
        logging.warning(f"Only one class present in {symbol}. Cannot train model.")
        return

    # Initialize Base Models
    rf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE)
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=config.RANDOM_STATE)

    # Voting Classifier
    ensemble = VotingClassifier(estimators=[('rf', rf), ('xgb', xgb)], voting='soft')

    # TimeSeries Cross-Validation
    tscv = TimeSeriesSplit(n_splits=config.CV_FOLDS)

    logging.info(f"Evaluating {symbol} ensemble model with TimeSeriesSplit...")
    try:
        cv_scores = cross_val_score(ensemble, X, y, cv=tscv, scoring='f1')
        logging.info(f"{symbol} F1 CV Scores: {cv_scores}")
        logging.info(f"{symbol} Mean F1 Score: {np.mean(cv_scores):.4f}")
    except Exception as e:
        logging.error(f"Cross validation failed for {symbol}: {e}")

    # Train on full valid dataset
    logging.info(f"Training final ensemble model for {symbol}...")
    ensemble.fit(X, y)

    # Evaluation on training set (just for basic sanity check)
    y_pred = ensemble.predict(X)
    logging.info(f"{symbol} Training Accuracy: {accuracy_score(y, y_pred):.4f}")
    logging.info(f"{symbol} Training Precision: {precision_score(y, y_pred, zero_division=0):.4f}")
    logging.info(f"{symbol} Training Recall: {recall_score(y, y_pred, zero_division=0):.4f}")

    # Save the model and the feature names used
    model_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_model.pkl")
    features_filepath = os.path.join(config.MODEL_DIR, f"{symbol}_features.pkl")
    try:
        joblib.dump(ensemble, model_filepath)
        joblib.dump(features, features_filepath)
        logging.info(f"Model and features saved for {symbol} at {config.MODEL_DIR}")
    except Exception as e:
        logging.error(f"Failed to save model for {symbol}: {e}")
