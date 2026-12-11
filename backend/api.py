"""Optional FastAPI service for AeroSense C-MAPSS RUL inference.

Run from repository root:
    uvicorn backend.api:app --host 0.0.0.0 --port 8000

The service accepts raw NASA C-MAPSS telemetry, not live aircraft or flight data.
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from preprocessing import RAW_COLUMNS, make_engine_predictions, validate_telemetry
from backend.storage import init_db, load_history, save_observation

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fd004_rul_model.joblib"
app = FastAPI(
    title="AeroSense Predictive Maintenance API",
    description="RUL regression on NASA C-MAPSS FD004 simulated turbofan telemetry.",
    version="1.1.0",
)
_artifact = None


class TelemetryRequest(BaseModel):
    rows: list[list[float]] = Field(
        min_length=1,
        max_length=10000,
        description="Rows in the 26-column C-MAPSS order returned by GET /schema.",
    )


@app.on_event("startup")
def startup() -> None:
    init_db()


def get_artifact() -> dict:
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="RUL model artifact is unavailable.")
        try:
            artifact = joblib.load(MODEL_PATH)
            if not isinstance(artifact, dict) or not {"model", "feature_cols"}.issubset(artifact):
                raise ValueError("Artifact must contain model and feature_cols.")
            _artifact = artifact
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc
    return _artifact


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_file_present": MODEL_PATH.exists()}


@app.get("/schema")
def schema() -> dict:
    return {"columns": RAW_COLUMNS, "column_count": len(RAW_COLUMNS)}


@app.post("/predict")
def predict(payload: TelemetryRequest) -> dict:
    try:
        if any(len(row) != len(RAW_COLUMNS) for row in payload.rows):
            raise ValueError(f"Every telemetry row must contain exactly {len(RAW_COLUMNS)} values.")
        raw = validate_telemetry(pd.DataFrame(payload.rows, columns=RAW_COLUMNS))
        predictions, _ = make_engine_predictions(raw, get_artifact())
        results = []
        for row in predictions.to_dict(orient="records"):
            rul = float(row["predicted_RUL"])
            status = "Critical" if rul <= 20 else "Warning" if rul <= 50 else "Healthy"
            engine_id, cycle = int(row["engine_id"]), int(row["last_cycle"])
            save_observation(engine_id, cycle, rul, status)
            results.append({
                "engine_id": engine_id,
                "last_cycle": cycle,
                "predicted_RUL": rul,
                "health_status": status,
            })
        return {"count": len(results), "predictions": results}
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction could not be completed.") from exc


@app.get("/history")
def history(limit: int = Query(default=100, ge=1, le=1000)) -> list[dict]:
    return load_history(limit).to_dict(orient="records")
