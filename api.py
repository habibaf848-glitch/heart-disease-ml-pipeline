from typing import Optional
import traceback
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from fastapi.responses import FileResponse, JSONResponse

MODEL_PATH = "model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Heart Disease Risk API", version="1.0.0")

BASE_DIR = Path(__file__).resolve().parent

@app.get("/", include_in_schema=False)
def serve_index():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse(
        status_code=200,
        content={
            "message": "Heart Disease API is running",
            "docs": "/docs",
            "health": "/health",
        },
    )

class PatientFeatures(BaseModel):
    age: float
    sex: str
    cp: str
    trestbps: Optional[float] = None
    chol: Optional[float] = None
    fbs: Optional[object] = None
    restecg: Optional[str] = None
    thalach: Optional[float] = None
    exang: Optional[object] = None
    oldpeak: Optional[float] = None
    slope: Optional[str] = None
    ca: Optional[float] = None
    thal: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: PatientFeatures):
    try:
        row = features.model_dump()
        df = pd.DataFrame([row])

        if hasattr(model, "feature_names_in_"):
            expected_cols = list(model.feature_names_in_)
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[expected_cols]

        prediction = int(model.predict(df)[0])
        response = {
            "prediction": prediction,
            "label": "heart_disease_risk" if prediction == 1 else "no_heart_disease_risk",
        }
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)[0]
            response["probability_class_1"] = float(probs[1])
            response["probabilities"] = [float(p) for p in probs]
        return response
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
