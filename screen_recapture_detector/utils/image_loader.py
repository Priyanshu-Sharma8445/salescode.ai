import os
import cv2
import numpy as np
from pathlib import Path
from typing import Optional

def load_image(image_path: str | Path) -> Optional[np.ndarray]:
    """
    Loads an image from the specified path using OpenCV.
    Supports JPG, JPEG, and PNG formats.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        np.ndarray: Loaded image in BGR format, or None if loading failed.
    """
    path = Path(image_path)
    
    # Check if file exists
    if not path.exists():
        return None
        
    # Check if it is a file
    if not path.is_file():
        return None
        
    # Validate extension
    ext = path.suffix.lower()
    if ext not in ['.jpg', '.jpeg', '.png']:
        return None
        
    try:
        # Read the image using OpenCV
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            return None
        return image
    except Exception:
        return None
