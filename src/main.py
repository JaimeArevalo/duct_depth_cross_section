# src/main.py
import os
import sys
import json
import logging
from pathlib import Path
from tqdm import tqdm
import pandas as pd

from config import BASE_DIR, OUTPUT_DIR, REPORT_DIR, CSV_PATH
from processing import process_json_image
from visualization import generate_boxplot


# LOGGING CONFIGURATION
LOG_FILE = REPORT_DIR / "execution.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)


def main():
    try:
        logger.info(f"🔍 Searching for JSON files in: {BASE_DIR}")
        json_files = list(BASE_DIR.glob("*.json"))
        if not json_files:
            logger.warning("⚠️ No JSON files found in the dataset.")
            return

        results = []

        # Dataset Processing
        for json_path in tqdm(json_files, desc="Processing ducts"):
            try:
                res = process_json_image(json_path)
                if res:
                    results.append(res)
            except Exception as e:
                logger.error(f"❌ Error processing {json_path.name}: {e}")

        if not results:
            logger.warning("⚠️ No valid results generated.")
            return

        # Save CSV to 'Report'
        try:
            df = pd.DataFrame(results)
            csv_path = REPORT_DIR / "occupancy_results.csv"
            df.to_csv(csv_path, index=False)
            logger.info(f"✅ Results saved to: {csv_path}")
        except Exception as e:
            logger.exception(f"💥 Error while saving CSV: {e}")

        # Generate boxplot in 'Report'
        try:
            generate_boxplot(results, REPORT_DIR)
            logger.info(f"📈 Boxplot successfully saved in: {REPORT_DIR}")
        except Exception as e:
            logger.exception(f"💥 Error while generating boxplot: {e}")

        logger.info("🎯 All done. Files generated inside the 'Report' folder.")

    except Exception as e:
        logger.exception(f"🚨 Unexpected error in main execution: {e}")


if __name__ == "__main__":
    main()
