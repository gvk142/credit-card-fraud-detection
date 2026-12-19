from fastapi import FastAPI, HTTPException
import logging
import numpy as np
import pandas as pd
import mlflow
import os
from pathlib import Path
from pydantic import BaseModel
from typing import List
from scipy.stats import ks_2samp

# app = FastAPI()
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="XGBoost Model with Prediction Drift Monitoring via MLflow",
    version="1.0.0"
)

# Define the input schema
class Transaction(BaseModel):
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float; V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float

# Global placeholders
model = None
threshold = 0.9587  # Validation Max F1 threshold
reference_distribution = None

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
MODEL_PATH = BASE_DIR / "xgboost_model.json"
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Fraud_Detection_Monitoring")
DEFAULT_TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
DRIFT_P_VALUE_THRESHOLD = 0.05

mlflow.set_tracking_uri(TRACKING_URI)
try:
    mlflow.set_experiment(EXPERIMENT_NAME)
except Exception:
    logger.exception("Could not initialize the MLflow experiment")


def load_reference_distribution():
    reference_path = Path(
        os.getenv("REFERENCE_DATA_PATH", str(BASE_DIR / "reference_data.csv"))
    )
    if not reference_path.is_absolute():
        reference_path = BASE_DIR / reference_path
    if not reference_path.is_file():
        logger.info("Drift baseline not loaded; reference CSV not found at %s", reference_path)
        return None

    try:
        reference_data = pd.read_csv(reference_path)
        missing_columns = set(FEATURE_COLUMNS) - set(reference_data.columns)
        if missing_columns:
            logger.error("Reference CSV is missing feature columns: %s", sorted(missing_columns))
            return None

        reference_data = reference_data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()
        if reference_data.empty:
            logger.error("Reference CSV has no complete numeric transaction rows")
            return None
        logger.info("Loaded %s reference rows for drift monitoring", len(reference_data))
        return reference_data
    except Exception:
        logger.exception("Could not load drift reference CSV: %s", reference_path)
        return None


reference_distribution = load_reference_distribution()


def log_mlflow_run(run_name, params, metrics):
    try:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
    except Exception:
        logger.exception("Could not log %s run to MLflow", run_name)


def log_prediction_metrics(endpoint, probabilities, predictions):
    log_mlflow_run(
        "fraud-prediction",
        {
            "endpoint": endpoint,
            "model_artifact": MODEL_PATH.name,
            "decision_threshold": threshold,
        },
        {
            "batch_size": float(len(predictions)),
            "fraud_count": float(np.sum(predictions)),
            "fraud_ratio": float(np.mean(predictions)),
            "mean_fraud_probability": float(np.mean(probabilities)),
        },
    )


try:
    from xgboost import XGBClassifier
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
except Exception as exc:
    print(f"Could not load model artifact: {exc}")
    model = None

@app.get("/health")
def health_check():
    return {"status": "healthy" if model is not None else "degraded", "model_loaded": model is not None}

#endpoint for sending a single transaction for prediction
@app.post("/predict")
def predict(transaction: Transaction):
    if model is None:
        raise HTTPException(status_code=503, detail="Model could not be loaded. Re-export a compatible XGBoost model.")

    try:
        # Convert input data to DataFrame
        input_data = pd.DataFrame([transaction.dict()])
        
        # Apply the configured threshold to the class-1 probability
        probability = model.predict_proba(input_data)[0, 1]
        prediction = int(probability >= threshold)
        log_prediction_metrics(
            "/predict", np.asarray([probability]), np.asarray([prediction])
        )
        
        # Return prediction
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

#endpoint for sending a batch of transactions for prediction    
@app.post("/predictbatch")
def predictbatch(transactions: List[Transaction]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model could not be loaded. Re-export a compatible XGBoost model.")
    if not transactions:
        raise HTTPException(status_code=400, detail="Provide at least one transaction.")

    try:
        # Convert input data to DataFrame
        input_data = pd.DataFrame([t.dict() for t in transactions])
        
        # Apply the configured threshold to class-1 probabilities
        probabilities = model.predict_proba(input_data)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        log_prediction_metrics("/predictbatch", probabilities, predictions)
        
        # Return predictions
        return {"predictions": predictions.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/monitor/drift")
def monitor_drift(transactions: List[Transaction]):
    if reference_distribution is None:
        raise HTTPException(
            status_code=503,
            detail="Drift baseline is unavailable. Set REFERENCE_DATA_PATH to a CSV containing the 30 model features.",
        )
    if not transactions:
        raise HTTPException(status_code=400, detail="Provide at least one transaction.")

    incoming_data = pd.DataFrame([transaction.dict() for transaction in transactions])
    feature_results = {}
    drifted_features = []
    metrics = {
        "features_checked": float(len(FEATURE_COLUMNS)),
    }

    for column in FEATURE_COLUMNS:
        statistic, p_value = ks_2samp(reference_distribution[column], incoming_data[column])
        statistic = float(statistic)
        p_value = float(p_value)
        is_drifted = p_value < DRIFT_P_VALUE_THRESHOLD
        feature_results[column] = {
            "ks_statistic": statistic,
            "p_value": p_value,
            "drift_detected": is_drifted,
        }
        metrics[f"ks_stat_{column}"] = statistic
        metrics[f"p_value_{column}"] = p_value
        if is_drifted:
            drifted_features.append(column)

    metrics["drift_detected"] = float(bool(drifted_features))
    metrics["drifted_feature_count"] = float(len(drifted_features))
    log_mlflow_run(
        "feature-drift-check",
        {"endpoint": "/monitor/drift", "p_value_threshold": DRIFT_P_VALUE_THRESHOLD},
        metrics,
    )

    return {
        "drift_status": "Drift Detected" if drifted_features else "Stable",
        "drifted_features": drifted_features,
        "feature_results": feature_results,
    }



