import os
import sys
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add parent directory to path so we can import modules correctly if run from project root
sys.path.append(str(Path(__file__).resolve().parent))

import config
from utils.image_loader import load_image
from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_all_features
from utils.metrics import compute_classification_metrics
from utils.helpers import setup_logger, save_confusion_matrix_plot, save_roc_curve_plot
from models.train_classifier import get_classifier
from models.model_utils import save_classifier

def load_dataset_and_extract_features(logger):
    """
    Loads all images from real and screen dataset directories and extracts feature vectors.
    """
    X = []
    y = []
    
    # Supported formats
    valid_extensions = {'.jpg', '.jpeg', '.png'}
    
    # Process Real Images (Class 0)
    real_paths = [p for p in config.REAL_DATA_DIR.iterdir() if p.suffix.lower() in valid_extensions]
    logger.info(f"Found {len(real_paths)} real images in {config.REAL_DATA_DIR}")
    
    for idx, path in enumerate(real_paths):
        img = load_image(path)
        if img is None:
            logger.warning(f"Failed to load real image: {path.name}")
            continue
        try:
            gray, hsv, ycrcb, _ = preprocess_image(img, config.IMAGE_SIZE)
            features = extract_all_features(gray, hsv, ycrcb)
            X.append(features)
            y.append(0)  # Real class
        except Exception as e:
            logger.error(f"Error extracting features from {path.name}: {str(e)}")
            
    # Process Screen Images (Class 1)
    screen_paths = [p for p in config.SCREEN_DATA_DIR.iterdir() if p.suffix.lower() in valid_extensions]
    logger.info(f"Found {len(screen_paths)} screen recapture images in {config.SCREEN_DATA_DIR}")
    
    for idx, path in enumerate(screen_paths):
        img = load_image(path)
        if img is None:
            logger.warning(f"Failed to load screen image: {path.name}")
            continue
        try:
            gray, hsv, ycrcb, _ = preprocess_image(img, config.IMAGE_SIZE)
            features = extract_all_features(gray, hsv, ycrcb)
            X.append(features)
            y.append(1)  # Screen recapture class
        except Exception as e:
            logger.error(f"Error extracting features from {path.name}: {str(e)}")
            
    return np.array(X), np.array(y)

def main():
    logger = setup_logger("train", config.LOG_FILE_PATH)
    logger.info("Starting training pipeline...")
    
    # Ensure dataset directories exist
    config.create_required_directories()
    
    # Load and extract
    X, y = load_dataset_and_extract_features(logger)
    
    if len(X) == 0:
        logger.error("No images found or successfully processed in dataset directories!")
        logger.error(f"Please populate:\n - {config.REAL_DATA_DIR}\n - {config.SCREEN_DATA_DIR}")
        sys.exit(1)
        
    classes, counts = np.unique(y, return_counts=True)
    logger.info(f"Dataset summary - Loaded {len(X)} samples. Classes: {dict(zip(classes, counts))}")
    
    # Check if we have at least one sample of each class
    if len(classes) < 2:
        logger.error("Training requires samples from BOTH classes (0=real, 1=screen) to proceed.")
        sys.exit(1)
        
    # Split dataset
    logger.info("Splitting dataset into train/test splits (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=config.RANDOM_SEED, stratify=y
    )
    
    # Initialize classifier
    logger.info(f"Initializing classifier: {config.MODEL_TYPE} (seed={config.RANDOM_SEED})...")
    clf = get_classifier(config.MODEL_TYPE, config.RANDOM_SEED)
    
    # Train
    logger.info("Training classifier...")
    clf.fit(X_train, y_train)
    logger.info("Training completed.")
    
    # Predict on test set
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= config.CLASSIFICATION_THRESHOLD).astype(int)
    
    # Compute metrics
    metrics = compute_classification_metrics(y_test, y_pred, y_prob)
    
    # Log and print metrics
    logger.info("================== TEST SPLIT METRICS ==================")
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall:    {metrics['recall']:.4f}")
    logger.info(f"F1 Score:  {metrics['f1']:.4f}")
    logger.info(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    logger.info("========================================================")
    
    # Save model
    logger.info(f"Saving trained classifier to: {config.MODEL_PATH}")
    success = save_classifier(clf, config.MODEL_PATH)
    if success:
        logger.info("Model saved successfully.")
    else:
        logger.error("Failed to save model file.")
        
    # Generate and save diagnostic plots
    logger.info("Generating and saving validation plots...")
    save_confusion_matrix_plot(y_test, y_pred, config.CONFUSION_MATRIX_PATH)
    logger.info(f"Confusion Matrix saved to {config.CONFUSION_MATRIX_PATH}")
    
    save_roc_curve_plot(y_test, y_prob, config.ROC_CURVE_PATH)
    logger.info(f"ROC Curve saved to {config.ROC_CURVE_PATH}")
    
    logger.info("Training pipeline finished successfully.")

if __name__ == "__main__":
    main()
