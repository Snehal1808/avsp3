"""
Optional FastAPI service for AeroSense.
Run from repository root:
    uvicorn backend.api:app --host 0.0.0.0 --port 8000
The service expects raw C-MAPSS telemetry rows, not OpenSky flight-position data.
"""
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from preprocessing import RAW_COLUMNS, make_engine_predictions
from backend.storage import init_db, save_observation, load_history

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fd004_rul_model.joblib"
app = FastAPI(title="AeroSense Predictive Maintenance API", version="1.0.0")
_artifact = None

class TelemetryRequest(BaseModel):
    rows: list[list[float]] = Field(min_length=1, description="Rows in the 26-column C-MAPSS order")

@app.on_event("startup")
def startup():
    init_db()

def get_artifact():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail=f"Model not found: {MODEL_PATH}")
        try:
            _artifact = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Model load failed: {exc}")
    return _artifact

@app.get("/health")
def health():
    return {"status":"ok","model_file_present":MODEL_PATH.exists()}

@app.get("/schema")
def schema():
    return {"columns":RAW_COLUMNS,"column_count":len(RAW_COLUMNS)}

@app.post("/predict")
def predict(payload: TelemetryRequest):
    try:
        if any(len(row) != 26 for row in payload.rows):
            raise ValueError("Every telemetry row must contain exactly 26 values.")
        raw = pd.DataFrame(payload.rows, columns=RAW_COLUMNS)
        raw["engine_id"] = pd.to_numeric(raw.engine_id).astype(int)
        raw["cycle"] = pd.to_numeric(raw.cycle).astype(int)
        predictions, _ = make_engine_predictions(raw, get_artifact())
        results = []
        for r in predictions.to_dict(orient="records"):
            rul = float(r["predicted_RUL"])
            status = "Critical" if rul <= 20 else "Warning" if rul <= 50 else "Healthy"
            save_observation(int(r["engine_id"]), int(r["last_cycle"]), rul, status)
            results.append({"engine_id":int(r["engine_id"]),"last_cycle":int(r["last_cycle"]),
                            "predicted_RUL":rul,"health_status":status})
        return {"count":len(results),"predictions":results}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/history")
def history(limit: int = 100):
    return load_history(max(1,min(limit,1000))).to_dict(orient="records")
