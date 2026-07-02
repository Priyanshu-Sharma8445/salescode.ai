import os
import sys
import csv
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent))

import config
from utils.image_loader import load_image
from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_all_features
from utils.metrics import compute_classification_metrics
from utils.helpers import setup_logger, save_confusion_matrix_plot, save_roc_curve_plot
from models.model_utils import load_classifier

def main():
    logger = setup_logger("evaluate", config.LOG_FILE_PATH)
    logger.info("Starting model evaluation...")
    
    # Load classifier
    logger.info(f"Loading classifier from {config.MODEL_PATH}...")
    clf = load_classifier(config.MODEL_PATH)
    if clf is None:
        logger.error(f"Failed to load classifier from {config.MODEL_PATH}. Make sure to run train.py first.")
        sys.exit(1)
        
    valid_extensions = {'.jpg', '.jpeg', '.png'}
    
    # Track files and results
    image_records = []
    X = []
    y_true = []
    
    # Helper to scan folders
    def scan_folder(folder_path, label):
        if not folder_path.exists():
            logger.warning(f"Directory does not exist: {folder_path}")
            return
        paths = [p for p in folder_path.iterdir() if p.suffix.lower() in valid_extensions]
        for path in paths:
            img = load_image(path)
            if img is None:
                logger.warning(f"Failed to load image: {path.name}")
                continue
            try:
                gray, hsv, ycrcb, _ = preprocess_image(img, config.IMAGE_SIZE)
                features = extract_all_features(gray, hsv, ycrcb)
                X.append(features)
                y_true.append(label)
                image_records.append((str(path.resolve()), label))
            except Exception as e:
                logger.error(f"Error processing {path.name}: {str(e)}")

    # Scan dataset
    logger.info("Scanning and extracting features from dataset...")
    scan_folder(config.REAL_DATA_DIR, 0)
    scan_folder(config.SCREEN_DATA_DIR, 1)
    
    if len(X) == 0:
        logger.error("No images found for evaluation.")
        sys.exit(1)
        
    X = np.array(X)
    y_true = np.array(y_true)
    
    # Predict
    logger.info("Running classifier inference...")
    y_prob = clf.predict_proba(X)[:, 1]
    y_pred = (y_prob >= config.CLASSIFICATION_THRESHOLD).astype(int)
    
    # Compute metrics
    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    
    logger.info("================ EVALUATION METRICS ================")
    logger.info(f"Total Images: {len(X)}")
    logger.info(f"Accuracy:     {metrics['accuracy']:.4f}")
    logger.info(f"Precision:    {metrics['precision']:.4f}")
    logger.info(f"Recall:       {metrics['recall']:.4f}")
    logger.info(f"F1 Score:     {metrics['f1']:.4f}")
    logger.info(f"ROC AUC:      {metrics['roc_auc']:.4f}")
    logger.info("====================================================")
    
    # Save CSV results
    config.RESULTS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing detailed results to {config.RESULTS_CSV_PATH}...")
    try:
        with open(config.RESULTS_CSV_PATH, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['image_path', 'true_label', 'predicted_probability', 'predicted_label'])
            for (path, label), prob, pred in zip(image_records, y_prob, y_pred):
                writer.writerow([path, label, f"{prob:.4f}", pred])
        logger.info("Results CSV written successfully.")
    except Exception as e:
        logger.error(f"Failed to write CSV: {str(e)}")
        
    # Generate and save diagnostic plots
    logger.info("Generating and saving evaluation plots...")
    save_confusion_matrix_plot(y_true, y_pred, config.CONFUSION_MATRIX_PATH)
    logger.info(f"Confusion Matrix saved to {config.CONFUSION_MATRIX_PATH}")
    
    save_roc_curve_plot(y_true, y_prob, config.ROC_CURVE_PATH)
    logger.info(f"ROC Curve saved to {config.ROC_CURVE_PATH}")
    
    logger.info("Evaluation completed successfully.")

if __name__ == "__main__":
    main()
