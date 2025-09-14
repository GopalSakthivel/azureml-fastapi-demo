# app/main.py
from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import os
from pydantic import BaseModel
from typing import List

MODEL_PATH = os.environ.get("MODEL_PATH", "model/model.joblib")

app = FastAPI(title="FastAPI + Sklearn Demo")

class PredictRequest(BaseModel):
    input: List[List[float]]

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Could not load model at {MODEL_PATH}: {e}")

@app.get("/")
def root():
    return {"message": "FastAPI model demo. POST /predict with JSON {\"input\": [[...]]}"}

@app.post("/predict")
def predict(req: PredictRequest):
    global model
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    X = np.array(req.input)
    preds = model.predict(X).tolist()
    return {"predictions": preds}
