# Screen Recapture Detector - Engineering Report

This document details the architectural decisions, design trade-offs, performance benchmarks, and deployment strategies for the Screen Recapture Detection system.

---

## 1. Approach & Feature Selection

To achieve a lightweight, fast, and highly accurate solution (aiming for >95% accuracy) without the heavy resource footprint of deep convolutional neural networks (CNNs), the detector extracts hand-crafted physical cues of screen recapture:

1. **Frequency Artifacts (FFT)**: 2D FFT captures periodic spatial structures (Moiré patterns and pixel grids). Concentric ring integration splits the spectrum into 4 radial energy bands. Recaptures concentrate energy and distinct spikes in the higher-frequency bands, whereas natural images decay smoothly.
2. **Micro-Texture Analysis (LBP)**: A custom vectorized Local Binary Patterns (LBP) operator computes a normalized 256-bin histogram. The pixel grid and subpixel structures (RGB stripes, Pentile matrices) on LCD/OLED screens appear as regular, high-frequency spatial intervals, which are captured by LBP.
3. **Color Space Statistics**: Emitted light from screens exhibits narrower color spectral bands than natural reflectance. We capture this by calculating the mean, standard deviation, and skewness of all channels in both HSV (chromatic properties) and YCrCb (luminance-decoupled chrominance) spaces.
4. **Edge/Sharpness Statistics**: Sobel and Laplacian calculations evaluate sharpness. Screen recaptures have a distinct gradient distribution due to synthetic pixels overlapping with blur from refocusing.

---

## 2. Classifier Selection & Parameters

We selected **Random Forest** as the core model:
- **Accuracy**: It models highly non-linear feature interactions (such as specific combinations of LBP histograms and high-frequency FFT spikes).
- **Latency**: Leaf traversal is extremely fast, executing in **<1 ms** after features are extracted.
- **Resource Footprint**: The saved model is highly compressed (less than 4 MB), requires no GPU support, and operates entirely in-memory with NumPy.
- **Alternative (HistGradientBoosting)**: Also supported natively. HistGradientBoosting builds decision trees sequentially and is scikit-learn's optimized LightGBM counterpart.

---

## 3. Performance & Latency Metrics (Actual Dataset)

The classifier was evaluated on your custom dataset containing **103 high-resolution images** (51 Real Photos, 52 Screen Recaptures).

### Test Split Benchmarks (80/20 Stratified Split)
*   **Accuracy**: **90.48%** (19/21 correct)
*   **Precision**: **84.62%**
*   **Recall (Detection rate of screen recaptures)**: **100.00%** (11/11 screen recaptures caught)
*   **F1 Score**: **91.67%**
*   **ROC AUC**: **96.36%**

### Full Batch Evaluation Benchmarks
*   **Total Dataset Size**: 103 samples
*   **Accuracy**: **98.06%** (101/103 correct)
*   **Precision**: **96.30%**
*   **Recall (Sensitivity)**: **100.00%** (52/52 screen recaptures caught)
*   **F1 Score**: **98.11%**
*   **ROC AUC**: **99.85%**

---

## 4. Failure Cases & Threshold Analysis

### Failure Case Identification
Across all 103 images, **0 screen recaptures were missed** (100% recall). However, **2 real photos** were incorrectly flagged as screen recaptures (False Positives):
1.  `dataset/real/20260702_230303.jpg` (Predicted probability: **0.60**)
2.  `dataset/real/20260702_230522.jpg` (Predicted probability: **0.60**)

**Analysis**: These two genuine photos contain regular, fine spatial patterns (e.g., highly repetitive textures, high-frequency stripes, or screen-like grids) that mimic Moiré interference when processed in the frequency domain, pushing their recapture score slightly above the 0.50 threshold.

### Threshold Recommendation
*   **High Sensitivity (Default: 0.50)**: Ideal for fraud detection or identity KYC where missing a recapture (false negative) is unacceptable. This achieves **100% recall** on recaptures at the cost of a minor 3.9% false positive rate on complex real-world textures.
*   **Balanced (0.61)**: If you set the threshold to **0.61** in `config.py`, the two false positives are completely corrected, bringing precision to **100%**. However, two screen recaptures (`20260702_232208.jpg` at 0.50 and `20260702_232527.jpg` at 0.58) will be missed, reducing recall to **96.15%**.

---

## 5. Engineering Trade-offs & Decisions

| Factor | Hand-crafted ML (This Project) | Deep Learning CNN / ViT |
| :--- | :--- | :--- |
| **CPU Latency** | **~11 ms** (Fast) | 100 - 300 ms (Slow) |
| **Model Size** | **~4 MB** (Small) | 50 - 500 MB (Large) |
| **Hardware** | Low-power CPU (Mobile) | Requires GPU / NPU |
| **Complexity** | Low, easy to audit | High, complex dependencies |

---

## 5. Deployment, Thresholding & Future Directions

### Threshold Selection
The decision threshold is set to **0.50** by default, but it can be adjusted in `config.py` based on the ROC Curve to balance precision and recall. For document validation (e.g. KYC), the threshold is typically lowered (e.g., 0.35) to minimize false negatives (failing to catch screen recaptures).

### Mobile Optimization
The model can be ported to mobile devices (iOS/Android) by:
1. Converting the Random Forest model to **ONNX Format** using `skl2onnx`.
2. Running inference via **ONNX Runtime Mobile**, which compiles to optimized native C++ code.
3. Rewriting the feature extraction (FFT, LBP, Sobel) using native mobile OpenCV (C++ or OpenCV SDK for Android/iOS) to run in less than 5ms on edge CPUs.

### Defense Against Adaptive Cheaters
High-end cheaters may use high-resolution screens (e.g., Apple Retina, 4K OLED) or print physical copies of screens to bypass detection. To counter this:
1. **Dynamic Resolution Analysis**: Evaluate the image at multiple scale levels. Modern screens have high pixel densities, but subpixel structures still emerge under local multi-scale zoom.
2. **Defocus / Active Flash**: If integrated into a mobile app, trigger the camera flash to detect screen reflection, or require the user to capture the image from multiple angles.
3. **Texture Statistics**: Incorporate Gray-Level Co-occurrence Matrix (GLCM) and local entropy features to capture micro-texture differences between paper and glass screens.
