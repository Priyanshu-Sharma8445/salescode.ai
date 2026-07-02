# Screen Recapture Detector

A production-grade, lightweight, and fast machine learning classifier designed to distinguish between authentic photographs and recaptured screen images (photos of screens). It achieves high discriminative power with an inference latency of **~11 ms on CPU** and no heavy neural network dependencies, making it ideal for mobile devices and edge deployment.

---

## Features & Cues Detected

Instead of relying on heavy deep neural networks, this detector extracts physical artifacts typical of screen recaptures:
1. **Moiré & Subpixel Grid Patterns**: Captured via 2D Fast Fourier Transform (FFT) radial bands and custom vectorised Local Binary Patterns (LBP) histogram analysis.
2. **Color Gamut Emission**: Computed using statistical moments (mean, standard deviation, skewness) across the HSV and YCrCb color spaces.
3. **Edge Sharpness & Blur**: Derived from Sobel gradient distributions and Laplacian variance.

---

## Project Structure

```text
screen_recapture_detector/
│
├── dataset/                     # Local dataset directory
│   ├── real/                    # Subfolder containing genuine photographs
│   └── screen/                  # Subfolder containing photos of screens
│
├── demo/                        # Interactive web interface
│   ├── app.py                   # Flask server application
│   └── templates/
│       └── index.html           # Dark glassmorphism frontend dashboard
│
├── models/                      # Classifier code and model storage
│   ├── classifier.pkl           # Saved serialized Random Forest classifier
│   ├── model_utils.py           # Serialization (pickle) helper functions
│   └── train_classifier.py      # Classifier builder (Random Forest / Gradient Boosting)
│
├── outputs/                     # Diagnostic graphs and audit results
│   ├── confusion_matrix.png     # Validation confusion matrix plot
│   ├── roc_curve.png            # ROC Curve plot
│   ├── results.csv              # Batch predictions CSV log
│   └── logs/
│       └── detector.log         # Combined system logger output
│
├── utils/                       # Core helper modules
│   ├── feature_extractor.py     # FFT, LBP, Color, and Gradient feature algorithms
│   ├── helpers.py               # Plotting and logging configuration
│   ├── image_loader.py          # Format-checking and image reading wrapper
│   ├── metrics.py               # Classification performance calculations
│   └── preprocessing.py         # Resizing and color conversions
│
├── config.py                    # Global paths, thresholds, and parameters
├── evaluate.py                  # Evaluation script for batch datasets
├── predict.py                   # Strict CLI prediction utility
├── requirements.txt             # Project library requirements
└── README.md                    # System documentation
```

---

## Installation

Ensure you have Python 3.11 installed. Clone this repository, navigate to the project directory, and install the dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Populate the Dataset
Organize your train/test images inside the `dataset` folder:
- Place genuine photos in `dataset/real/`
- Place photos of screens in `dataset/screen/`
Supported file types are `.jpg`, `.jpeg`, and `.png`.

### 2. Train the Model
Extract features and train the classifier:
```bash
python train.py
```
This script will split your dataset 80/20, train the classifier, output performance metrics to the console, save the model object at `models/classifier.pkl`, and generate training plots in `outputs/`.

### 3. Evaluate the Model
Evaluate the classifier on the entire dataset to generate comprehensive reports:
```bash
python evaluate.py
```
This updates evaluation curves in `outputs/` and writes prediction scores for each file into a clean spreadsheet at `outputs/results.csv`.

### 4. Direct CLI Prediction
Predict recapture probability for a single image:
```bash
python predict.py path/to/image.jpg
```
**Output Example:**
```text
0.87
```
*Note: The CLI is strictly configured to output only the floating probability (0.00 to 1.00) to stdout, suppressing all logging. 0 indicates a real photo, and 1 indicates a screen recapture.*

### 5. Launch the Web Demo
Boot the local Flask server to inspect images in an interactive GUI:
```bash
python demo/app.py
```
Open [http://localhost:5000](http://localhost:5000) in your web browser. Drag-and-drop any image to instantly visualize features and prediction results.
