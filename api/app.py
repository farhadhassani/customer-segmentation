"""
Flask API for Customer Segment Prediction
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import joblib
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.chdir(BASE_DIR)

from src.config import MODELS_DIR
from src.data_loader import preprocess_data

app = Flask(__name__)
CORS(app)

kmeans_model = None
scaler = None
feature_names = None


def load_models():
    """Load clustering model and scaler"""
    global kmeans_model, scaler, feature_names
    
    print("Loading models...")
    
    model_path = os.path.join(MODELS_DIR, "kmeans_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    
    if not os.path.exists(model_path):
        print("[ERROR] Model not found")
        return False
    
    kmeans_model = joblib.load(model_path)
    
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print("[OK] Loaded scaler")
    
    # Get feature names from config
    from src.config import FEATURES_TO_INCLUDE
    feature_names = FEATURES_TO_INCLUDE
    
    print(f"[OK] Loaded K-Means model with {kmeans_model.n_clusters} clusters")
    return True


@app.route('/', methods=['GET'])
def health_check():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'service': 'Customer Segmentation API',
        'model_loaded': kmeans_model is not None,
        'n_clusters': kmeans_model.n_clusters if kmeans_model else None
    }), 200


@app.route('/predict', methods=['POST'])
def predict_segment():
    """Predict customer segment"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Select features
        available_features = [f for f in feature_names if f in df.columns]
        if len(available_features) < len(feature_names) * 0.8:
            return jsonify({'error': 'Missing required features'}), 400
        
        X = df[available_features]
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Predict segment
        segment = int(kmeans_model.predict(X_scaled)[0])
        distance_to_center = np.linalg.norm(X_scaled - kmeans_model.cluster_centers_[segment])
        
        response = {
            'customer_id': data.get('customer_id', 'unknown'),
            'segment': segment,
            'segment_name': f'Segment_{segment}',
            'distance_to_center': float(distance_to_center),
            'confidence': 'high' if distance_to_center < 1.0 else 'medium' if distance_to_center < 2.0 else 'low'
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Batch segment prediction"""
    try:
        data = request.get_json()
        
        if not data or 'customers' not in data:
            return jsonify({'error': 'No customers provided'}), 400
        
        customers = data['customers']
        results = []
        
        for i, customer in enumerate(customers):
            try:
                df = pd.DataFrame([customer])
                available_features = [f for f in feature_names if f in df.columns]
                X = df[available_features]
                X_scaled = scaler.transform(X)
                segment = int(kmeans_model.predict(X_scaled)[0])
                
                results.append({
                    'index': i,
                    'customer_id': customer.get('customer_id', f'customer_{i}'),
                    'segment': segment,
                    'segment_name': f'Segment_{segment}'
                })
            except Exception as e:
                results.append({
                    'index': i,
                    'error': str(e)
                })
        
        return jsonify({
            'total_customers': len(customers),
            'processed': len(results),
            'results': results
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("="*60)
    print("Customer Segmentation API")
    print("="*60)
    
    if not load_models():
        print("[ERROR] Failed to load models. Run clustering first:")
        print("  python run_clustering.py")
        sys.exit(1)
    
    print("\nAPI endpoints:")
    print("  GET  /              - Health check")
    print("  POST /predict       - Predict single customer segment")
    print("  POST /predict/batch - Batch segment prediction")
    print("\nServer starting on http://localhost:5002")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5002)

