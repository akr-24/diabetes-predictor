"""
Diabetes Predictor — Flask REST API
Exposes /predict and /health endpoints for real-time diabetes risk inference.
"""

import os
import json
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template_string

MODEL_DIR = "models"

app = Flask(__name__)

model = None
scaler = None
metadata = None


def load_artefacts():
    global model, scaler, metadata
    model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        metadata = json.load(f)


ORIGINAL_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


def _engineer(data: dict) -> np.ndarray:
    """Replicate the feature engineering from training."""
    vals = {feat: float(data[feat]) for feat in ORIGINAL_FEATURES}

    vals["Glucose_BMI"] = vals["Glucose"] * vals["BMI"]
    vals["Age_Pregnancies"] = vals["Age"] * vals["Pregnancies"]
    vals["Insulin_Glucose_Ratio"] = (
        vals["Insulin"] / vals["Glucose"] if vals["Glucose"] != 0 else 0.0
    )

    feature_order = metadata["feature_names"]
    return np.array([[vals[f] for f in feature_order]])


INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Diabetes Risk Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #f0f4f8;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .card {
    background: #fff;
    border-radius: 16px;
    box-shadow: 0 4px 24px rgba(0,0,0,.08);
    width: 100%;
    max-width: 480px;
    padding: 36px 32px;
  }
  h1 {
    font-size: 1.5rem;
    color: #1a202c;
    text-align: center;
    margin-bottom: 4px;
  }
  .subtitle {
    text-align: center;
    color: #718096;
    font-size: .85rem;
    margin-bottom: 28px;
  }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    overflow: hidden;
  }
  label {
    display: flex;
    flex-direction: column;
    font-size: .8rem;
    font-weight: 600;
    color: #4a5568;
  }
  label span { margin-bottom: 4px; }
  input {
    width: 100%;
    min-width: 0;
    padding: 10px 12px;
    border: 1.5px solid #e2e8f0;
    border-radius: 8px;
    font-size: .95rem;
    outline: none;
    transition: border .2s;
  }
  input:focus { border-color: #667eea; }
  .btn {
    margin-top: 22px;
    width: 100%;
    padding: 13px;
    border: none;
    border-radius: 10px;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: #fff;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity .2s;
  }
  .btn:hover { opacity: .9; }
  .btn:disabled { opacity: .5; cursor: not-allowed; }
  .result {
    margin-top: 20px;
    padding: 18px;
    border-radius: 10px;
    text-align: center;
    display: none;
  }
  .result.positive {
    background: #fff5f5;
    border: 1.5px solid #fc8181;
    color: #c53030;
  }
  .result.negative {
    background: #f0fff4;
    border: 1.5px solid #68d391;
    color: #276749;
  }
  .result .label { font-size: 1.15rem; font-weight: 700; }
  .result .prob  { font-size: .85rem; margin-top: 6px; opacity: .8; }
  .error {
    margin-top: 16px;
    color: #e53e3e;
    text-align: center;
    font-size: .85rem;
    display: none;
  }
</style>
</head>
<body>
<div class="card">
  <h1>Diabetes Risk Predictor</h1>
  <p class="subtitle">Enter clinical parameters to check diabetes risk</p>

  <form id="form" class="grid">
    <label><span>Pregnancies</span>
      <input name="Pregnancies" type="number" step="1" min="0" placeholder="e.g. 2" required></label>
    <label><span>Glucose (mg/dL)</span>
      <input name="Glucose" type="number" step="0.1" min="0" placeholder="e.g. 120" required></label>
    <label><span>Blood Pressure</span>
      <input name="BloodPressure" type="number" step="0.1" min="0" placeholder="e.g. 72" required></label>
    <label><span>Skin Thickness</span>
      <input name="SkinThickness" type="number" step="0.1" min="0" placeholder="e.g. 30" required></label>
    <label><span>Insulin (mu U/ml)</span>
      <input name="Insulin" type="number" step="0.1" min="0" placeholder="e.g. 80" required></label>
    <label><span>BMI</span>
      <input name="BMI" type="number" step="0.1" min="0" placeholder="e.g. 28.5" required></label>
    <label><span>Diabetes Pedigree</span>
      <input name="DiabetesPedigreeFunction" type="number" step="0.001" min="0" placeholder="e.g. 0.35" required></label>
    <label><span>Age</span>
      <input name="Age" type="number" step="1" min="1" placeholder="e.g. 35" required></label>
  </form>

  <button class="btn" id="submit" onclick="predict()">Predict</button>

  <div class="result" id="result">
    <div class="label" id="res-label"></div>
    <div class="prob"  id="res-prob"></div>
  </div>
  <div class="error" id="error"></div>
</div>

<script>
async function predict() {
  const btn = document.getElementById('submit');
  const form = document.getElementById('form');
  const resBox = document.getElementById('result');
  const errBox = document.getElementById('error');

  if (!form.checkValidity()) { form.reportValidity(); return; }

  btn.disabled = true;
  btn.textContent = 'Predicting...';
  resBox.style.display = 'none';
  errBox.style.display = 'none';

  const data = {};
  new FormData(form).forEach((v, k) => { data[k] = parseFloat(v); });

  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data)
    });
    const json = await resp.json();

    if (!resp.ok) { throw new Error(json.error || 'Prediction failed'); }

    resBox.className = 'result ' + (json.prediction === 1 ? 'positive' : 'negative');
    document.getElementById('res-label').textContent =
      json.prediction === 1 ? 'High Risk — Diabetic' : 'Low Risk — Non-Diabetic';
    document.getElementById('res-prob').textContent =
      'Confidence: ' + (Math.max(json.probability.diabetic, json.probability.non_diabetic) * 100).toFixed(1) + '%';
    resBox.style.display = 'block';
  } catch (e) {
    errBox.textContent = e.message;
    errBox.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Predict';
  }
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model": metadata["best_model"] if metadata else "not loaded",
    })


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)

    missing = [f for f in ORIGINAL_FEATURES if f not in body]
    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    try:
        features = _engineer(body)
    except (ValueError, KeyError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    if metadata.get("uses_scaler"):
        features = scaler.transform(features)

    proba = model.predict_proba(features)[0]
    prediction = int(model.predict(features)[0])

    return jsonify({
        "prediction": prediction,
        "label": "Diabetic" if prediction == 1 else "Non-Diabetic",
        "probability": {
            "non_diabetic": round(float(proba[0]), 4),
            "diabetic": round(float(proba[1]), 4),
        },
        "model_used": metadata["best_model"],
    })


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "best_model": metadata["best_model"],
        "features": metadata["feature_names"],
        "input_features_required": ORIGINAL_FEATURES,
        "metrics": metadata["metrics"],
    })


if __name__ == "__main__":
    load_artefacts()
    app.run(host="0.0.0.0", port=5000, debug=True)
