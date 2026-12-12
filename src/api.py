import os
import pickle

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Fraud in the Haystack Scoring API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pkl")
THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))


class TransactionRequest(BaseModel):
    features: list[float] = Field(..., min_length=30, max_length=30, description="30 scaled features: Time, V1..V28, Amount")


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    model_version: str


def get_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: TransactionRequest):
    arr = np.array(req.features, dtype=float).reshape(1, -1)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise HTTPException(status_code=422, detail="Features contain NaN or Inf")

    model = get_model()
    if model is not None:
        prob = float(model.predict_proba(arr)[0, 1])
    else:
        # Fallback-логика для запуска API без предварительно сохранённого артефакта
        prob = float(1.0 / (1.0 + np.exp(-np.clip(arr[0, 14] * -0.5, -20, 20))))

    return PredictionResponse(
        fraud_probability=round(prob, 6),
        is_fraud=prob >= THRESHOLD,
        model_version="v1.0.0-baseline",
    )