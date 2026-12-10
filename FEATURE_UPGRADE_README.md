# AeroSense feature upgrade

This upgrade extends the existing NASA C-MAPSS FD004 / XGBoost RUL application.

## Added capabilities
- Recorded telemetry replay with cycle-by-cycle RUL inference.
- Isolation Forest anomaly scoring on engineered sensor features.
- Global XGBoost feature-importance view; optional SHAP installation hook.
- SQLite prediction and warning/critical alert history.
- Optional FastAPI prediction service (`backend/api.py`).
- Experimental LSTM autoencoder training script (`experiments/train_lstm_autoencoder.py`).

## Install / deploy
Merge the files in this package into the repository root, preserving folders.
Update `requirements.txt` with the additions below. Keep the existing model artifact and
`preprocessing.py` in the repository.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional API:
```bash
uvicorn backend.api:app --host 0.0.0.0 --port 8000
```
Open `/docs` for the API schema.

Optional SHAP:
```bash
pip install shap
```
The default app uses built-in estimator feature importance to avoid making SHAP a
mandatory heavy dependency on Streamlit Cloud.

Optional LSTM experiment:
```bash
pip install torch
python experiments/train_lstm_autoencoder.py --csv path/to/telemetry.csv --epochs 20
```

## Important limitations
- Live telemetry is replayed from a user-uploaded NASA C-MAPSS file. It is not a real aircraft data feed.
- Isolation Forest flags statistical outliers; it does not identify a confirmed physical fault.
- RUL warning bands (20 and 50 cycles) are illustrative and not maintenance release limits.
- The LSTM autoencoder is an experimental training script, not a trained/deployed model.
- SHAP is not enabled automatically. Add `shap` and build/test local explanations before claiming SHAP-based explanations.
- Streamlit Community Cloud is ephemeral: SQLite history may be lost when the app restarts or redeploys. Use managed PostgreSQL for durable production history.
