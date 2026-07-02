from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
from typing import Dict, Any

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Computes all standard classification metrics.
    
    Args:
        y_true: Ground truth labels (binary 0 or 1).
        y_pred: Predicted class labels.
        y_prob: Predicted probabilities for class 1.
        
    Returns:
        dict: Containing accuracy, precision, recall, f1, and roc_auc.
    """
    metrics = {}
    
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
    
    try:
        # ROC AUC requires at least one positive and one negative sample
        if len(np.unique(y_true)) > 1:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        else:
            metrics['roc_auc'] = 0.5
    except Exception:
        metrics['roc_auc'] = 0.5
        
    return metrics
