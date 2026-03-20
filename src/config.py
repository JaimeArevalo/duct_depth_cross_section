# src/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

# Base Paths

ROOT_DIR = Path(__file__).resolve().parents[1]

# Folder containing the original input images and JSON annotations
BASE_DIR = Path(os.getenv("BASE_DIR", str(ROOT_DIR / "Original_Dataset_Labeling"))).resolve()

# Folder for processed and rectified images
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(ROOT_DIR / "output_frontal_proportional_rectified"))).resolve()

# Folder for reports (CSV + boxplot)
REPORT_DIR = Path(os.getenv("REPORT_DIR", str(ROOT_DIR / "Report"))).resolve()

# Create directories if they do not exist
for d in (BASE_DIR, OUTPUT_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Files
CSV_NAME = os.getenv("RESULTS_CSV", "occupancy_results.csv")

# CSV will be saved directly inside the Report folder
CSV_PATH = REPORT_DIR / CSV_NAME

# Processing Parameters
OUT_SIZE = int(os.getenv("OUT_SIZE", 512))
INNER_PAD = int(os.getenv("INNER_PAD", 40))
INNER_RATIO = float(os.getenv("INNER_RATIO", 0.80))
MIN_CABLE_AREA = int(os.getenv("MIN_CABLE_AREA", 4))

# Label Classes
CLASS_DUCT_CIRC = ["Circular Duct"]
CLASS_DUCT_RECT = ["Rectangular Duct"]
CLASS_CABLE = ["Cable"]
