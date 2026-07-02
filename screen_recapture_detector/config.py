import os
from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Dataset Configuration
DATASET_DIR = BASE_DIR / "dataset"
REAL_DATA_DIR = DATASET_DIR / "real"
SCREEN_DATA_DIR = DATASET_DIR / "screen"

# Model Configuration
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "classifier.pkl"
MODEL_TYPE = "random_forest"  # Options: "random_forest", "gradient_boosting"

# Feature Extraction Settings
IMAGE_SIZE = (256, 256)  # Resize size for feature extraction
RANDOM_SEED = 42

# Inference Settings
CLASSIFICATION_THRESHOLD = 0.50

# Output Directories
OUTPUT_DIR = BASE_DIR / "outputs"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = OUTPUT_DIR / "roc_curve.png"
RESULTS_CSV_PATH = OUTPUT_DIR / "results.csv"
LOGS_DIR = OUTPUT_DIR / "logs"
LOG_FILE_PATH = LOGS_DIR / "detector.log"

# Demo Settings
DEMO_DIR = BASE_DIR / "demo"
DEMO_TEMPLATES_DIR = DEMO_DIR / "templates"
DEMO_PORT = 5000

def create_required_directories():
    """Ensure all required directories in the project structure exist."""
    directories = [
        REAL_DATA_DIR,
        SCREEN_DATA_DIR,
        MODEL_DIR,
        OUTPUT_DIR,
        LOGS_DIR,
        DEMO_TEMPLATES_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

# Auto-initialize directories when config is loaded
create_required_directories()
