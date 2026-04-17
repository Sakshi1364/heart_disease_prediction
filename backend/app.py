"""
backend/app.py
--------------
Flask REST API for Heart Disease Prediction.
Serves Random Forest model predictions.

Run:
    python backend/app.py
Then open: http://localhost:5000
"""

import os
import sys
import json
import numpy as np

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

# ── Add project root to path ──────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

app = Flask(
    __name__,
    template_folder=os.path.join(ROOT, "frontend", "templates"),
    static_folder=os.path.join(ROOT, "frontend", "static")
)
CORS(app)

# ── Lazy-load models (loaded once on first request) ───────────────────────────
_rf_model   = None
_scaler     = None

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

FEATURE_INFO = {
    "age"     : {"label": "Age",                          "unit": "years",   "min": 20,  "max": 80,  "step": 1},
    "sex"     : {"label": "Sex",                          "unit": "",        "min": 0,   "max": 1,   "step": 1,   "options": {"0": "Female", "1": "Male"}},
    "cp"      : {"label": "Chest Pain Type",              "unit": "",        "min": 0,   "max": 3,   "step": 1,   "options": {"0": "Typical Angina", "1": "Atypical Angina", "2": "Non-Anginal Pain", "3": "Asymptomatic"}},
    "trestbps": {"label": "Resting Blood Pressure",       "unit": "mm Hg",  "min": 90,  "max": 200, "step": 1},
    "chol"    : {"label": "Serum Cholesterol",            "unit": "mg/dl",  "min": 100, "max": 600, "step": 1},
    "fbs"     : {"label": "Fasting Blood Sugar > 120",   "unit": "",        "min": 0,   "max": 1,   "step": 1,   "options": {"0": "No", "1": "Yes"}},
    "restecg" : {"label": "Resting ECG Results",          "unit": "",        "min": 0,   "max": 2,   "step": 1,   "options": {"0": "Normal", "1": "ST-T Abnormality", "2": "LV Hypertrophy"}},
    "thalach" : {"label": "Max Heart Rate Achieved",      "unit": "bpm",    "min": 60,  "max": 220, "step": 1},
    "exang"   : {"label": "Exercise Induced Angina",      "unit": "",        "min": 0,   "max": 1,   "step": 1,   "options": {"0": "No", "1": "Yes"}},
    "oldpeak" : {"label": "ST Depression (Oldpeak)",      "unit": "",        "min": 0.0, "max": 6.2, "step": 0.1},
    "slope"   : {"label": "Slope of Peak Exercise ST",   "unit": "",        "min": 0,   "max": 2,   "step": 1,   "options": {"0": "Upsloping", "1": "Flat", "2": "Downsloping"}},
    "ca"      : {"label": "Major Vessels (0–3)",          "unit": "",        "min": 0,   "max": 3,   "step": 1},
    "thal"    : {"label": "Thalassemia",                  "unit": "",        "min": 1,   "max": 3,   "step": 1,   "options": {"1": "Normal", "2": "Fixed Defect", "3": "Reversible Defect"}},
}


def get_scaler():
    global _scaler
    if _scaler is None:
        from src.data_preprocessing import load_data, preprocess
        data_path = os.path.join(ROOT, "data", "heart.csv")
        if os.path.exists(data_path):
            df = load_data(data_path)
            _, _, _, _, _scaler, _ = preprocess(df)
        else:
            _scaler = None
    return _scaler


def get_rf_model():
    global _rf_model
    if _rf_model is None:
        model_path = os.path.join(ROOT, "models", "rf_model.pkl")
        if os.path.exists(model_path):
            import joblib
            _rf_model = joblib.load(model_path)
    return _rf_model





# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", feature_info=FEATURE_INFO)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received"}), 400

        # Validate all features present
        missing = [f for f in FEATURE_NAMES if f not in data]
        if missing:
            return jsonify({"error": f"Missing features: {missing}"}), 400

        # Build input array
        raw_input = np.array([[float(data[f]) for f in FEATURE_NAMES]])

        # Scale input
        scaler = get_scaler()
        if scaler:
            input_scaled = scaler.transform(raw_input)
        else:
            input_scaled = raw_input

        results = {}

        # ── Random Forest prediction ──
        rf = get_rf_model()
        if rf:
            rf_pred  = int(rf.predict(input_scaled)[0])
            rf_proba = float(rf.predict_proba(input_scaled)[0][1])
            results["random_forest"] = {
                "prediction" : rf_pred,
                "probability": round(rf_proba * 100, 2),
                "label"      : "Heart Disease Detected" if rf_pred else "No Heart Disease",
                "confidence" : round(max(rf_proba, 1 - rf_proba) * 100, 2)
            }
        else:
            results["random_forest"] = {"error": "Model not trained yet. Run: python main.py"}

        # Overall risk
        prob = results["random_forest"].get("probability")
        results["overall"] = {
            "avg_probability": prob,
            "risk_level"     : _risk_level(prob) if prob else "Unknown"
        }

        return jsonify({"success": True, "results": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feature-info", methods=["GET"])
def feature_info():
    return jsonify(FEATURE_INFO)


@app.route("/api/model-status", methods=["GET"])
def model_status():
    rf_exists = os.path.exists(os.path.join(ROOT, "models", "rf_model.pkl"))
    data_exists = os.path.exists(os.path.join(ROOT, "data", "heart.csv"))
    return jsonify({
        "random_forest": rf_exists,
        "dataset"      : data_exists
    })


@app.route("/api/sample", methods=["GET"])
def sample_patient():
    """Return a sample patient for demo purposes."""
    samples = {
        "high_risk": {
            "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
            "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
            "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
        },
        "low_risk": {
            "age": 35, "sex": 0, "cp": 1, "trestbps": 110,
            "chol": 180, "fbs": 0, "restecg": 0, "thalach": 190,
            "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2
        }
    }
    sample_type = request.args.get("type", "high_risk")
    return jsonify(samples.get(sample_type, samples["high_risk"]))


def _risk_level(probability):
    if probability < 30:
        return "Low Risk"
    elif probability < 60:
        return "Moderate Risk"
    else:
        return "High Risk"


if __name__ == "__main__":
    print("\n🩺 Heart Disease Prediction API")
    print("================================")
    print("🌐 Open your browser at: http://localhost:5000")
    print("📡 API endpoint: http://localhost:5000/api/predict")
    print("================================\n")
    app.run(debug=True, host="0.0.0.0", port=5000)