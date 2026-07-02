import cv2
import numpy as np
from typing import Dict, List, Tuple

# Module-level cache to store precomputed distance grids for FFT radial band extraction
_FFT_DISTANCE_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}

def get_fft_distance_grid(h: int, w: int) -> Tuple[np.ndarray, float]:
    """Retrieves or computes the distance grid for the radial FFT features."""
    key = (h, w)
    if key not in _FFT_DISTANCE_CACHE:
        y, x = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        distances = np.sqrt((y - cy)**2 + (x - cx)**2)
        max_dist = np.sqrt(cy**2 + cx**2)
        _FFT_DISTANCE_CACHE[key] = (distances, max_dist)
    return _FFT_DISTANCE_CACHE[key]

def compute_skewness(arr: np.ndarray, mean: float, std: float) -> float:
    """Computes the skewness of a 1D or ND numpy array safely."""
    if std < 1e-6:
        return 0.0
    diff = arr - mean
    skew = np.mean(diff ** 3) / (std ** 3)
    return float(skew)

def compute_kurtosis(arr: np.ndarray, mean: float, std: float) -> float:
    """Computes the kurtosis (excess) of a 1D or ND numpy array safely."""
    if std < 1e-6:
        return 0.0
    diff = arr - mean
    kurt = np.mean(diff ** 4) / (std ** 4) - 3.0
    return float(kurt)

def extract_lbp_features(gray: np.ndarray) -> np.ndarray:
    """
    Computes an optimized vectorized Local Binary Patterns (LBP) histogram.
    Uses 8-neighbor circular/square neighborhood and fast np.bincount.
    
    Args:
        gray: Grayscale image of shape (H, W).
        
    Returns:
        np.ndarray: Normalized 256-bin LBP histogram.
    """
    h, w = gray.shape
    padded = np.pad(gray, 1, mode='edge')
    
    # 8 neighbors shifts (dy, dx, bit_shift)
    shifts = [
        (-1, -1, 0), # Top-Left
        (-1,  0, 1), # Top
        (-1,  1, 2), # Top-Right
        ( 0,  1, 3), # Right
        ( 1,  1, 4), # Bottom-Right
        ( 1,  0, 5), # Bottom
        ( 1, -1, 6), # Bottom-Left
        ( 0, -1, 7)  # Left
    ]
    
    lbp = np.zeros((h, w), dtype=np.uint8)
    center = padded[1:-1, 1:-1]
    
    for dy, dx, bit in shifts:
        neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp += ((neighbor >= center).astype(np.uint8) << bit)
        
    # Use np.bincount which is 10-50x faster than np.histogram for integer arrays
    hist = np.bincount(lbp.ravel(), minlength=256)
    hist_norm = hist.astype(np.float32)
    hist_norm /= (hist_norm.sum() + 1e-7)
    
    return hist_norm

def extract_fft_features(gray: np.ndarray) -> np.ndarray:
    """
    Computes 2D Fourier Transform (FFT) features.
    Uses cached grids for rapid calculation of radial bands.
    
    Args:
        gray: Grayscale image of shape (H, W).
        
    Returns:
        np.ndarray: FFT feature vector (8 elements).
    """
    h, w = gray.shape
    # 2D Fast Fourier Transform
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    
    # Magnitude spectrum on log scale
    magnitude = np.log(1.0 + np.abs(fshift))
    
    # Global magnitude stats
    mag_mean = float(np.mean(magnitude))
    mag_std = float(np.std(magnitude))
    mag_max = float(np.max(magnitude))
    
    # Entropy of frequency distribution
    mag_sum = np.sum(magnitude)
    p = magnitude / (mag_sum + 1e-7)
    entropy = -np.sum(p * np.log(p + 1e-9))
    
    # Radial bands using cache
    distances, max_dist = get_fft_distance_grid(h, w)
    
    total_energy = mag_sum + 1e-7
    band_0 = float(np.sum(magnitude[distances < 0.1 * max_dist]) / total_energy)
    band_1 = float(np.sum(magnitude[(distances >= 0.1 * max_dist) & (distances < 0.3 * max_dist)]) / total_energy)
    band_2 = float(np.sum(magnitude[(distances >= 0.3 * max_dist) & (distances < 0.6 * max_dist)]) / total_energy)
    band_3 = float(np.sum(magnitude[distances >= 0.6 * max_dist]) / total_energy)
    
    return np.array([mag_mean, mag_std, mag_max, entropy, band_0, band_1, band_2, band_3], dtype=np.float32)

def extract_color_features(hsv: np.ndarray, ycrcb: np.ndarray) -> np.ndarray:
    """
    Computes statistical moments (mean, std, skewness) for HSV and YCrCb color channels.
    
    Args:
        hsv: HSV format image.
        ycrcb: YCrCb format image.
        
    Returns:
        np.ndarray: Color feature vector (18 elements).
    """
    features = []
    
    # HSV channels
    for i in range(3):
        channel = hsv[:, :, i].astype(np.float32)
        mean = float(np.mean(channel))
        std = float(np.std(channel))
        skew = compute_skewness(channel, mean, std)
        features.extend([mean, std, skew])
        
    # YCrCb channels
    for i in range(3):
        channel = ycrcb[:, :, i].astype(np.float32)
        mean = float(np.mean(channel))
        std = float(np.std(channel))
        skew = compute_skewness(channel, mean, std)
        features.extend([mean, std, skew])
        
    return np.array(features, dtype=np.float32)

def extract_gradient_features(gray: np.ndarray) -> np.ndarray:
    """
    Computes Sobel gradient magnitude and Laplacian sharpness statistics using fast CV_32F.
    
    Args:
        gray: Grayscale image.
        
    Returns:
        np.ndarray: Gradient feature vector (5 elements).
    """
    # Laplacian variance in 32-bit float (faster than 64-bit float)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    laplacian_var = float(np.var(laplacian))
    
    # Sobel gradients in 32-bit float
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    
    grad_mean = float(np.mean(grad_mag))
    grad_std = float(np.std(grad_mag))
    grad_skew = compute_skewness(grad_mag, grad_mean, grad_std)
    grad_kurt = compute_kurtosis(grad_mag, grad_mean, grad_std)
    
    return np.array([laplacian_var, grad_mean, grad_std, grad_skew, grad_kurt], dtype=np.float32)

def extract_all_features(gray: np.ndarray, hsv: np.ndarray, ycrcb: np.ndarray) -> np.ndarray:
    """
    Extracts and concatenates all features into a single 1D feature vector.
    
    Args:
        gray: Preprocessed grayscale image.
        hsv: Preprocessed HSV image.
        ycrcb: Preprocessed YCrCb image.
        
    Returns:
        np.ndarray: Unified 1D feature vector.
    """
    lbp_feats = extract_lbp_features(gray)
    fft_feats = extract_fft_features(gray)
    color_feats = extract_color_features(hsv, ycrcb)
    grad_feats = extract_gradient_features(gray)
    
    # Concatenate all into a single vector
    return np.concatenate([lbp_feats, fft_feats, color_feats, grad_feats])
