"""
Diabetes Predictor — Training Pipeline
Trains Logistic Regression and Random Forest models on the Pima Indians
Diabetes dataset, evaluates with cross-validation and ROC-AUC, and
persists the best model + scaler for serving.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix,
)

DATA_PATH = os.path.join("data", "diabetes.csv")
MODEL_DIR = "models"


# ── Feature Engineering ─────────────────────────────────────────────
def load_and_engineer(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)

    # Columns where 0 is physiologically impossible → treat as missing
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_invalid] = df[zero_invalid].replace(0, np.nan)

    # Impute with median (robust to outliers)
    df[zero_invalid] = df[zero_invalid].fillna(df[zero_invalid].median())

    # Derived features
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Age_Pregnancies"] = df["Age"] * df["Pregnancies"]
    df["Insulin_Glucose_Ratio"] = df["Insulin"] / df["Glucose"]

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return X, y


# ── Evaluation Helper ───────────────────────────────────────────────
def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    print(f"\n{'=' * 50}")
    print(f"  {name}")
    print(f"{'=' * 50}")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:<12}: {v}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes'])}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return metrics


# ── Main Training Routine ───────────────────────────────────────────
def main():
    print("Loading data and engineering features …")
    X, y = load_and_engineer(DATA_PATH)
    print(f"  Dataset shape: {X.shape}  |  Positive rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    feature_names = list(X.columns)

    # ── Models ──────────────────────────────────────────────────────
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=5,
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for name, model in models.items():
        data = X_train_sc if name == "LogisticRegression" else X_train
        test_data = X_test_sc if name == "LogisticRegression" else X_test

        # Cross-validation
        cv_scores = cross_val_score(model, data, y_train, cv=cv, scoring="roc_auc")
        print(f"\n{name} CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        model.fit(data, y_train)
        metrics = evaluate(name, model, test_data, y_test)
        metrics["cv_roc_auc_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_roc_auc_std"] = round(cv_scores.std(), 4)
        results.append(metrics)

    # ── Select best model by ROC-AUC on test set ────────────────────
    best = max(results, key=lambda r: r["roc_auc"])
    best_name = best["model"]
    best_model = models[best_name]
    print(f"\n[BEST] {best_name}  (ROC-AUC = {best['roc_auc']})")

    # ── Persist artefacts ───────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    meta = {
        "best_model": best_name,
        "feature_names": feature_names,
        "metrics": results,
        "uses_scaler": best_name == "LogisticRegression",
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nArtefacts saved to  {MODEL_DIR}/")
    print("  • model.pkl   — trained estimator")
    print("  • scaler.pkl  — fitted StandardScaler")
    print("  • metadata.json — feature list + evaluation metrics")


if __name__ == "__main__":
    main()
