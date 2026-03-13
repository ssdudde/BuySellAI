import schedule
import time
import logging

from main import run_pipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def job():
    """
    Job to be scheduled.
    """
    logging.info("Scheduled Job Started: Running Pipeline")
    try:
        run_pipeline()
    except Exception as e:
        logging.error(f"Error executing scheduled pipeline: {e}")
    logging.info("Scheduled Job Finished.")

def start_scheduler():
    """
    Initializes and starts the scheduler to run the pipeline
    every weekday (Monday-Friday) at 9:15 AM.
    """
    logging.info("Starting scheduler. Waiting for scheduled tasks...")

    # Schedule for 09:15 AM every weekday
    schedule.every().monday.at("09:15").do(job)
    schedule.every().tuesday.at("09:15").do(job)
    schedule.every().wednesday.at("09:15").do(job)
    schedule.every().thursday.at("09:15").do(job)
    schedule.every().friday.at("09:15").do(job)

    while True:
        schedule.run_pending()
        time.sleep(60)

if __name__ == "__main__":
    start_scheduler()
