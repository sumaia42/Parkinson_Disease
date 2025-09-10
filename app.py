from flask import Flask, render_template, request
import numpy as np
import joblib
from datetime import datetime
import logging

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model data
try:
    model_data = joblib.load('model.joblib')
    SELECTED_FEATURES = model_data['feature_names']
    logger.info("Model loaded successfully with features: %s", SELECTED_FEATURES)
except Exception as e:
    logger.error("Failed to load model: %s", str(e))
    raise

# Typical ranges for each feature
TYPICAL_RANGES = {
    'spread1': (0.0, 1.0),
    'PPE': (0.0, 1.0),
    'spread2': (-10.0, 10.0),
    'MDVP:Fo(Hz)': (80.0, 200.0),
    'MDVP:Flo(Hz)': (60.0, 180.0),
    'MDVP:Shimmer': (0.0, 1.0),
    'MDVP:APQ': (0.0, 1.0),
    'HNR': (0.0, 30.0),
    'Shimmer:APQ5': (0.0, 1.0),
    'MDVP:Shimmer(dB)': (0.0, 1.0)
}

# Sample hospital data
HOSPITALS = [
    {
        "name": "National Institute of Neurosciences",
        "location": "Dhaka",
        "phone": "+880 2 9128650",
        "specialist": "Dr. A.K.M. Mosharraf Hossain"
    },
    {
        "name": "Bangabandhu Sheikh Mujib Medical University",
        "location": "Dhaka",
        "phone": "+880 2 8610791",
        "specialist": "Dr. Quazi Deen Mohammad"
    }
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    return render_template('analysis.html', 
                         features=SELECTED_FEATURES,
                         missing_fields=[])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form_data = request.form
        features = []
        
        for feature_name in SELECTED_FEATURES:
            value = form_data.get(feature_name, '0')
            try:
                features.append(float(value))
            except ValueError:
                features.append(0.0)
        
        features = np.array(features)
        scaled_features = model_data['scaler'].transform(features.reshape(1, -1))
        
        rf_proba = model_data['rf_model'].predict_proba(scaled_features)[0][1]
        dt_proba = model_data['dt_model'].predict_proba(scaled_features)[0][1]
        final_proba = (rf_proba + dt_proba) / 2
        
        feature_data = []
        for i, feature_name in enumerate(SELECTED_FEATURES):
            feature_data.append({
                'name': feature_name,
                'value': features[i],
                'typical_min': TYPICAL_RANGES[feature_name][0],
                'typical_max': TYPICAL_RANGES[feature_name][1],
                'scaled_value': scaled_features[0][i]
            })
        
        result = {
            'prediction': 'Positive' if final_proba >= 0.5 else 'Negative',
            'probability': float(final_proba),
            'confidence': f"{final_proba*100:.1f}%",
            'features': {f: float(v) for f, v in zip(SELECTED_FEATURES, features)},
            'feature_data': feature_data,
            'feature_names': SELECTED_FEATURES,
            'timestamp': datetime.now().strftime("%B %d, %Y at %H:%M")
        }
        
        return render_template('results.html', result=result)
    
    except Exception as e:
        logger.error("Prediction error: %s", str(e))
        return render_template('error.html', 
                            error="An error occurred during analysis. Please check your inputs and try again.")

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/resources')
def resources():
    return render_template('resources.html', hospitals=HOSPITALS)

@app.errorhandler(404)
def page_not_found(e):
    return render_template('error.html', 
                         error="The page you requested was not found."), 404

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)