"""
app.py — Stage 4.1: FastAPI inference service.
Implement GET /health and POST /predict, then demonstrate it from the operations notebook.

Run:  uvicorn app:app --reload
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
def _load_threshold():
    """Operating point: env var wins (deployment override), then the value training
    measured, then 0.5. A ward trades false alarms for missed readmissions here,
    without retraining anything."""
    override = os.getenv("READMISSION_THRESHOLD")
    if override:
        return float(override)
    chosen = ARTIFACTS / "threshold.json"
    if chosen.exists():
        return float(json.loads(chosen.read_text())["threshold"])
    return 0.5


THRESHOLD = _load_threshold()

app = FastAPI(title="Hospital Readmission Predictor", version="1.0")


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


# TODO (Stage 4.1):
# - Lazily load artifacts/best_model.pkl and artifacts/input_columns.json.
# - GET  /health  -> {"status": ..., "model_loaded": bool}.
# - POST /predict -> align the incoming features to the training columns (missing -> NaN; the
#   pipeline imputes), return {"readmission_probability", "readmitted_30d", "threshold"}.
#   Validate the payload (reject an empty features dict with 422) and log every prediction to
#   artifacts/predictions.log (governance). Note: JSON has no NaN, so clients send null / omit fields.

_MODEL = None
_COLUMNS = None


def load_model():
    """Load the promoted model + its training columns once, on first use.

    The pickle is the FULL sklearn Pipeline (ColumnTransformer + classifier), so
    preprocessing can never drift apart from the model it was fit with.
    """
    global _MODEL, _COLUMNS
    if _MODEL is None:
        _MODEL = joblib.load(ARTIFACTS / "best_model.pkl")
        _COLUMNS = json.loads((ARTIFACTS / "input_columns.json").read_text())
    return _MODEL, _COLUMNS


def log_prediction(record):
    """Append one prediction to artifacts/predictions.log (JSON lines) for governance."""
    ARTIFACTS.mkdir(exist_ok=True)
    with open(ARTIFACTS / "predictions.log", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    try:
        model, columns = load_model()
        return {"status": "ok", "model_loaded": model is not None,
                "n_input_columns": len(columns)}
    except FileNotFoundError:
        # the service is up but unservable — say so instead of returning a false OK
        return {"status": "model_unavailable", "model_loaded": False}


@app.post("/predict")
def predict(request: PredictRequest):
    if not request.features:
        raise HTTPException(status_code=422, detail="features must not be empty")

    try:
        model, columns = load_model()
    except FileNotFoundError:
        raise HTTPException(status_code=503,
                            detail="model artefacts not found — run src/train.py first")

    unknown = [k for k in request.features if k not in columns]
    if len(unknown) == len(request.features):
        raise HTTPException(
            status_code=422,
            detail=f"no recognised feature in payload; expected any of {columns[:5]}...")

    # align to the training columns: absent/null -> NaN, which the pipeline's imputers fill
    row = pd.DataFrame([{c: request.features.get(c) for c in columns}], columns=columns)

    try:
        probability = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"could not score payload: {exc}") from exc

    response = {
        "readmission_probability": round(probability, 4),
        "readmitted_30d": int(probability >= THRESHOLD),
        "threshold": THRESHOLD,
    }
    log_prediction({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_features_received": len(request.features),
        "n_features_missing": sum(1 for c in columns if request.features.get(c) is None),
        "unknown_features": unknown,
        **response,
    })
    return response
