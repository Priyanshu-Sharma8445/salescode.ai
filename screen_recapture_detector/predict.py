import os
import sys
import warnings

# Suppress warnings from libraries (OpenCV, numpy, scikit-learn)
os.environ['OPENCV_LOGGING_LEVEL'] = 'OFF'
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path

# Add parent directory to path to enable imports
sys.path.append(str(Path(__file__).resolve().parent))

import config
from utils.image_loader import load_image
from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_all_features
from models.model_utils import load_classifier

def main():
    # Ensure there is exactly one argument (image path)
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: python predict.py <path_to_image>\n")
        sys.exit(1)
        
    image_path = sys.argv[1]
    
    # Load the trained classifier
    clf = load_classifier(config.MODEL_PATH)
    if clf is None:
        sys.stderr.write(f"Error: Model file not found at {config.MODEL_PATH}. Please run training first.\n")
        sys.exit(1)
        
    # Load image
    img = load_image(image_path)
    if img is None:
        sys.stderr.write(f"Error: Could not load image from {image_path}. Check path and file format.\n")
        sys.exit(1)
        
    try:
        # Preprocess and extract features
        gray, hsv, ycrcb, _ = preprocess_image(img, config.IMAGE_SIZE)
        features = extract_all_features(gray, hsv, ycrcb)
        
        # Reshape for single sample prediction
        features = features.reshape(1, -1)
        
        # Predict probability of screen recapture (class 1)
        prob = clf.predict_proba(features)[0, 1]
        
        # Print ONLY the probability to stdout
        print(f"{prob:.2f}")
        
    except Exception as e:
        sys.stderr.write(f"Error: Failed to process image or run inference: {str(e)}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
