# Deployment notes

## Streamlit Community Cloud
1. Select this repository and the reviewed main branch.
2. Set the app entry point to app.py.
3. Keep requirements.txt at the repository root.
4. Verify models/fd004_rul_model.joblib exists and is readable.
5. Reboot after dependency or configuration changes.

## SQLite and ephemeral filesystems
The application defaults to a temporary writable path to avoid writing a
database inside a potentially read-only source directory. Temporary files are
not durable and can disappear after restart, rebuild or instance replacement.
Set AEROSENSE_DB_PATH only to a writable persistent mount. For reliable
long-lived history, use managed PostgreSQL.

## Common deployment checks
- Keep Python package versions compatible with the serialized model artifact.
- If model loading fails, check scikit-learn and XGBoost versions against the
  training environment.
- Check the exact case-sensitive model path.
- For SQLite errors, verify the configured directory is writable.
- Inspect deployment logs for full tracebacks; never expose secrets.

## Pre-publish validation
Run pip install -r requirements-dev.txt && pytest -q locally. Launch
streamlit run app.py and exercise upload, prediction, replay, history and
alerts using a small FD004 sample.
