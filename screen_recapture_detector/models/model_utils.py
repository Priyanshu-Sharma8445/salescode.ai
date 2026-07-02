import pickle
from pathlib import Path
from typing import Any, Optional

def save_classifier(model: Any, filepath: Path | str) -> bool:
    """
    Saves a trained model to a file using pickle.
    
    Args:
        model: Trained classifier object.
        filepath: Target save path.
        
    Returns:
        bool: True if successful, False otherwise.
    """
    path = Path(filepath)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        return True
    except Exception:
        return False

def load_classifier(filepath: Path | str) -> Optional[Any]:
    """
    Loads a model from a file using pickle.
    
    Args:
        filepath: Path to the model file.
        
    Returns:
        The loaded classifier object, or None if loading failed.
    """
    path = Path(filepath)
    if not path.exists():
        return None
    try:
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception:
        return None
