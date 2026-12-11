from __future__ import annotations

import io
import numpy as np
import pandas as pd

RAW_COLUMNS = (
    ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
ROLLING_WINDOW = 5


def load_telemetry(uploaded_file) -> pd.DataFrame:
    """
    Load C-MAPSS telemetry in either:
      - whitespace-delimited NASA TXT format (26 columns, no header), or
      - CSV format with the 26 expected column names.
    """
    name = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        # Also support a CSV export that has no header.
        if df.shape[1] == 26 and not set(RAW_COLUMNS).issubset(df.columns):
            df = pd.read_csv(io.BytesIO(raw_bytes), header=None, names=RAW_COLUMNS)
    else:
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            sep=r"\s+",
            header=None,
            names=RAW_COLUMNS,
            engine="python",
        )

    # Normalize column labels and validate the raw schema.
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Input must contain the 26 C-MAPSS columns. Missing: "
            + ", ".join(missing)
        )

    df = df[RAW_COLUMNS].copy()
    for col in RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["engine_id", "cycle"]].isna().any().any():
        raise ValueError("engine_id and cycle must contain valid numeric values.")
    if df[SENSOR_COLUMNS + ["setting_1", "setting_2", "setting_3"]].isna().all().all():
        raise ValueError("No numeric sensor or operating-setting data was found.")

    df = df.dropna(subset=["engine_id", "cycle"])
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("The uploaded telemetry file is empty.")
    return df


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Must remain consistent with the model-training notebook."""
    data = raw.copy().sort_values(["engine_id", "cycle"]).reset_index(drop=True)

    for sensor in SENSOR_COLUMNS:
        grouped = data.groupby("engine_id", sort=False)[sensor]

        data[f"{sensor}_roll_mean"] = grouped.transform(
            lambda s: s.rolling(window=ROLLING_WINDOW, min_periods=1).mean()
        )
        data[f"{sensor}_roll_std"] = grouped.transform(
            lambda s: s.rolling(window=ROLLING_WINDOW, min_periods=2).std()
        ).fillna(0)
        data[f"{sensor}_diff"] = grouped.diff().fillna(0)

    return data


def make_engine_predictions(raw: pd.DataFrame, artifact: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      predictions: one final-cycle prediction per engine
      featured: all rows with engineered features (used for sensor diagnostics)
    """
    featured = engineer_features(raw)
    feature_cols = artifact["feature_cols"]

    missing = [c for c in feature_cols if c not in featured.columns]
    if missing:
        raise ValueError(
            "Feature engineering did not produce the model's expected columns: "
            + ", ".join(missing[:10])
        )

    final_rows = (
        featured.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .copy()
    )

    X = final_rows[feature_cols]
    model = artifact["model"]
    pred = model.predict(X)
    cap = float(artifact.get("rul_cap", 125))
    final_rows["predicted_RUL"] = np.clip(pred, 0, cap)

    predictions = final_rows[
        ["engine_id", "cycle", "predicted_RUL"]
    ].rename(columns={"cycle": "last_cycle"})
    predictions = predictions.sort_values("engine_id").reset_index(drop=True)

    return predictions, featured
