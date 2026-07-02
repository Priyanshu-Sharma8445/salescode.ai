import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from utils.image_loader import load_image
from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_all_features
from models.model_utils import load_classifier

app = Flask(__name__, template_folder=str(config.DEMO_TEMPLATES_DIR))

# Global classifier instance loaded on startup
clf = None

def get_model():
    global clf
    if clf is None:
        clf = load_classifier(config.MODEL_PATH)
    return clf

@app.route('/')
def index():
    """Renders the main dashboard UI."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload and returns recapture probability."""
    if 'image' not in request.files:
        return jsonify({'status': 'error', 'message': 'No image file uploaded'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'Empty filename'}), 400
        
    # Check extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ['.jpg', '.jpeg', '.png']:
        return jsonify({'status': 'error', 'message': 'Unsupported file format. Use JPG, JPEG, or PNG.'}), 400
        
    try:
        # Load model
        model = get_model()
        if model is None:
            return jsonify({
                'status': 'error',
                'message': 'Classifier model is not trained yet. Run train.py first.'
            }), 500
            
        # Read image from request buffer directly into OpenCV
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None or img.size == 0:
            return jsonify({'status': 'error', 'message': 'Corrupted or invalid image file'}), 400
            
        start_time = time.perf_counter()
        
        # Preprocess and extract features
        gray, hsv, ycrcb, _ = preprocess_image(img, config.IMAGE_SIZE)
        features = extract_all_features(gray, hsv, ycrcb)
        
        # Inference
        features = features.reshape(1, -1)
        prob = float(model.predict_proba(features)[0, 1])
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # Binary prediction label based on threshold
        pred_label = 1 if prob >= config.CLASSIFICATION_THRESHOLD else 0
        pred_str = "Screen Recapture" if pred_label == 1 else "Real Photo"
        
        return jsonify({
            'status': 'success',
            'probability': prob,
            'prediction': pred_str,
            'class': pred_label,
            'elapsed_ms': round(elapsed_ms, 2)
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Inference error: {str(e)}'}), 500

if __name__ == '__main__':
    # Initialize classifier on startup to avoid load latency on first request
    get_model()
    app.run(host='0.0.0.0', port=config.DEMO_PORT, debug=True)
