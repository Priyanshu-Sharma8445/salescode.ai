from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from typing import Any

def get_classifier(model_type: str = "random_forest", random_seed: int = 42) -> Any:
    """
    Instantiates and returns a classification model based on type.
    
    Args:
        model_type: Type of classifier ("random_forest" or "gradient_boosting").
        random_seed: Random seed for reproducibility.
        
    Returns:
        Classifier instance.
    """
    if model_type == "random_forest":
        # Random Forest: highly robust, prevents overfitting, multi-core inference/training
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_seed,
            n_jobs=-1
        )
    elif model_type == "gradient_boosting":
        # Histogram-based Gradient Boosting: scikit-learn's fast LightGBM equivalent
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=10,
            learning_rate=0.08,
            random_state=random_seed
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'random_forest' or 'gradient_boosting'.")
