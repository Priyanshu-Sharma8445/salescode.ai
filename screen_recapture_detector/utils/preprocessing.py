import cv2
import numpy as np
from typing import Tuple

def resize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resizes the input image to the target size.
    Uses bilinear interpolation.
    """
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)

def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Converts a BGR image to grayscale.
    """
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def to_hsv(image: np.ndarray) -> np.ndarray:
    """
    Converts a BGR image to HSV color space.
    """
    if len(image.shape) == 2:
        # If grayscale, replicate channels to make pseudo BGR before conversion
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def to_ycrcb(image: np.ndarray) -> np.ndarray:
    """
    Converts a BGR image to YCrCb color space.
    """
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

def preprocess_image(image: np.ndarray, target_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocesses the BGR image for all feature extractors.
    
    Returns:
        gray: Grayscale resized image
        hsv: HSV resized image
        ycrcb: YCrCb resized image
        bgr_resized: BGR resized image
    """
    bgr_resized = resize_image(image, target_size)
    gray = to_grayscale(bgr_resized)
    hsv = to_hsv(bgr_resized)
    ycrcb = to_ycrcb(bgr_resized)
    return gray, hsv, ycrcb, bgr_resized
