# Diabetes Predictor System

A Python-based ML inference service with a web UI and REST APIs to predict diabetes risk using clinical features (glucose, BMI, age, etc.).

## Project Structure

```
diabetes-predictor/
├── data/
│   └── diabetes.csv          # Pima Indians Diabetes Dataset
├── models/                   # Generated after training
│   ├── model.pkl             # Best trained model
│   ├── scaler.pkl            # Fitted StandardScaler
│   └── metadata.json         # Feature list + evaluation metrics
├── train.py                  # Feature engineering & model training pipeline
├── app.py                    # Flask REST API + web UI for inference
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

This will:
1. Load and clean the dataset (impute physiologically invalid zeros)
2. Engineer derived features (Glucose×BMI, Age×Pregnancies, Insulin/Glucose ratio)
3. Train **Logistic Regression** and **Random Forest** with 5-fold stratified cross-validation
4. Evaluate both models (accuracy, precision, recall, F1, ROC-AUC)
5. Persist the best model, scaler, and metadata to `models/`

## Run the API Server

> **Note:** You must run `python train.py` first to generate the model files (`models/*.pkl`). These are not included in the repo and are required before starting the server.

```bash
python app.py
```

The server starts on `http://localhost:5000`.

## Web UI

Open `http://localhost:5000` in your browser. The UI provides a simple form to enter the 8 clinical parameters (Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age). Hit **Predict** to get an instant result — a green or red card showing the risk level and confidence score.

![Web UI Screenshot](assets/ui-screenshot.png)

![Prediction Result](assets/ui-result-screenshot.png)

## API Endpoints

### `GET /health`
Health check.

### `GET /model-info`
Returns model metadata, features, and evaluation metrics.

### `POST /predict`
Predict diabetes risk for a single patient.

**Request body (JSON):**
```json
{
  "Pregnancies": 6,
  "Glucose": 148,
  "BloodPressure": 72,
  "SkinThickness": 35,
  "Insulin": 0,
  "BMI": 33.6,
  "DiabetesPedigreeFunction": 0.627,
  "Age": 50
}
```

**Response:**
```json
{
  "prediction": 1,
  "label": "Diabetic",
  "probability": {
    "non_diabetic": 0.2135,
    "diabetic": 0.7865
  },
  "model_used": "RandomForest"
}
```

## Technologies

- **Python** — core language
- **Scikit-learn** — model training, evaluation, preprocessing
- **Pandas / NumPy** — data manipulation and feature engineering
- **Flask** — REST API serving + web UI
