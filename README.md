# AeroSense — Engine Health & Predictive Maintenance

AeroSense is an educational predictive-maintenance dashboard using the NASA
C-MAPSS FD004 simulated turbofan degradation benchmark. It combines XGBoost
remaining-useful-life (RUL) regression, sensor feature engineering, exploratory
Isolation Forest anomaly scoring, telemetry replay, model diagnostics and
prediction-history storage.

> Scope: simulated benchmark data only. This is not connected to a real
> aircraft, does not diagnose confirmed physical faults, and must not be used
> for maintenance or flight-safety decisions.

## Features
- Fleet-level RUL and health-band overview.
- Upload and validation of 26-column NASA C-MAPSS TXT/CSV telemetry.
- Per-engine final-cycle RUL predictions from the bundled model.
- Cycle-by-cycle replay of uploaded historical telemetry.
- Sensor trends and exploratory Isolation Forest anomaly scoring.
- Global tree feature importance and optional local SHAP explanations.
- Prediction and alert history using SQLite.
- Optional FastAPI service for health, schema, prediction and history.
- Experimental LSTM autoencoder training script, separate from deployed inference.

## Run locally
Python 3.10+ is recommended.

    git clone https://github.com/Snehal1808/avsp3.git
    cd avsp3
    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Upload a raw NASA C-MAPSS FD004 telemetry file under Data Upload & Prediction.
The bundled final-cycle prediction CSV can populate the overview, but
cycle-level sensor diagnostics require raw telemetry.

## Optional API
    uvicorn backend.api:app --host 0.0.0.0 --port 8000

Endpoints:
- GET /health — service and model-file status.
- GET /schema — required 26-column row order.
- POST /predict — submit rows in C-MAPSS column order.
- GET /history?limit=100 — recent saved predictions.

Interactive API documentation: /docs.

## Storage
The default SQLite path is a temporary writable directory. Set
AEROSENSE_DB_PATH to a writable persistent volume when available. Temporary
filesystems can be reset during restarts or redeploys; SQLite on Streamlit
Community Cloud is not durable history storage. Use managed PostgreSQL for
reliable multi-user persistence.

## Tests
    pip install -r requirements-dev.txt
    pytest -q

## Model and data notes
See MODEL_CARD.md and FEATURE_UPGRADE_README.md for scope, limitations and
experimental features. Reproduce evaluation with engine-wise holdouts before
reporting model metrics.
