import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')

def display_summary(results: dict):
    """
    Prints a clean terminal table with the latest predictions.

    Args:
        results (dict): A dictionary where keys are stock symbols and values
                        are dictionaries containing Signal, Confidence, and Price.
    """
    if not results:
        logging.info("No results to display.")
        return

    # Print header
    header = f"{'Stock':<15} | {'Signal':<8} | {'Confidence (%)':<15} | {'Price':<10}"
    separator = "-" * len(header)

    logging.info(f"\n{separator}")
    logging.info(f"{'AI STOCK SIGNAL SUMMARY':^{len(header)}}")
    logging.info(f"{separator}")
    logging.info(header)
    logging.info(separator)

    # Print rows
    for symbol, data in results.items():
        signal = data.get('Signal', 'N/A')
        confidence = data.get('Confidence', 'N/A')
        price = data.get('Price', 'N/A')

        row = f"{symbol:<15} | {signal:<8} | {confidence:<15} | {price:<10}"
        logging.info(row)

    logging.info(f"{separator}\n")
