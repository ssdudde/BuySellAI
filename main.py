import logging

import config
from data import fetcher, preprocessor
from features import indicators, labeller
from models import trainer, predictor, backtester
from reports import plotter, summary

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pipeline():
    """
    Orchestrates the full pipeline:
    Fetch -> Clean -> Features -> Train -> Predict -> Report
    """
    logging.info("Starting AI Stock Signal Pipeline...")
    results = {}

    for symbol in config.SYMBOLS:
        logging.info(f"\n{'='*40}")
        logging.info(f"Processing {symbol}")
        logging.info(f"{'='*40}")

        # 1. Fetch
        df_raw = fetcher.fetch_data(symbol)
        if df_raw.empty:
            logging.error(f"Failed to fetch data for {symbol}. Skipping.")
            continue
        fetcher.save_data(df_raw, symbol)

        # 2. Clean / Preprocess
        df = preprocessor.load_data(symbol)
        if df.empty:
            continue
        df_clean = preprocessor.preprocess_data(df)

        # 3. Features & Indicators
        df_features = indicators.add_indicators(df_clean)

        # 4. Labelling
        df_labeled = labeller.create_labels(df_features)

        # Drop any remaining NaNs before training/predicting (except label NaNs for latest N days)
        # We handle dropping unlabelled rows in trainer.py

        # 5. Train
        trainer.train_model(df_labeled, symbol)

        # Optional: Run Backtest
        backtester.backtest(df_labeled, symbol)

        # 6. Predict (Current Signal)
        # Prediction needs the features for the latest date
        prediction = predictor.predict(df_labeled, symbol)
        results[symbol] = prediction

        # 7. Report / Plotting
        plotter.plot_signals(df_labeled, symbol)

    # Output Summary
    summary.display_summary(results)
    logging.info("Pipeline Execution Completed.")

if __name__ == "__main__":
    run_pipeline()
