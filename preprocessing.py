from __future__ import annotations

import io
import numpy as np
import pandas as pd

RAW_COLUMNS = (
    ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
ROLLING_WINDOW = 5


def validate_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize raw 26-column C-MAPSS telemetry."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Telemetry must be supplied as a pandas DataFrame.")
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    missing = [c for c in RAW_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError("Input must contain the 26 C-MAPSS columns. Missing: " + ", ".join(missing))
    out = out[RAW_COLUMNS].copy()
    for col in RAW_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out.empty:
        raise ValueError("The uploaded telemetry file is empty.")
    if out[["engine_id", "cycle"]].isna().any().any():
        raise ValueError("engine_id and cycle must contain valid numeric values.")
    ids = out[["engine_id", "cycle"]].to_numpy(dtype=float)
    if not np.isfinite(ids).all() or (ids % 1 != 0).any():
        raise ValueError("engine_id and cycle must be finite whole numbers.")
    out[["engine_id", "cycle"]] = out[["engine_id", "cycle"]].astype(int)
    if (out[["engine_id", "cycle"]] <= 0).any().any():
        raise ValueError("engine_id and cycle must be positive.")
    if out.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine_id/cycle rows were found.")
    measurements = SETTING_COLUMNS + SENSOR_COLUMNS
    values = out[measurements].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Sensor and operating-setting values must be finite.")
    if np.isnan(values).all():
        raise ValueError("No numeric sensor or operating-setting data was found.")
    return out.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def load_telemetry(uploaded_file) -> pd.DataFrame:
    """Load whitespace-delimited NASA TXT or CSV C-MAPSS telemetry."""
    name = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if df.shape[1] == 26 and not set(RAW_COLUMNS).issubset(df.columns):
            df = pd.read_csv(io.BytesIO(raw_bytes), header=None, names=RAW_COLUMNS)
    else:
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=r"\s+", header=None,
                         names=RAW_COLUMNS, engine="python")
    return validate_telemetry(df)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build rolling and delta features while preserving model feature names."""
    data = validate_telemetry(raw)
    for col in SETTING_COLUMNS + SENSOR_COLUMNS:
        data[col] = data.groupby("engine_id", sort=False)[col].transform(
            lambda s: s.ffill().bfill()
        ).fillna(0.0)
    for sensor in SENSOR_COLUMNS:
        grouped = data.groupby("engine_id", sort=False)[sensor]
        data[f"{sensor}_roll_mean"] = grouped.transform(
            lambda s: s.rolling(window=ROLLING_WINDOW, min_periods=1).mean()
        )
        data[f"{sensor}_roll_std"] = grouped.transform(
            lambda s: s.rolling(window=ROLLING_WINDOW, min_periods=2).std()
        ).fillna(0.0)
        data[f"{sensor}_diff"] = grouped.diff().fillna(0.0)
    return data


def make_engine_predictions(raw: pd.DataFrame, artifact: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return final-cycle RUL predictions and all engineered telemetry rows."""
    if not isinstance(artifact, dict) or "model" not in artifact or "feature_cols" not in artifact:
        raise ValueError("Model artifact must contain 'model' and 'feature_cols'.")
    feature_cols = artifact["feature_cols"]
    if not isinstance(feature_cols, (list, tuple)) or not feature_cols:
        raise ValueError("Model artifact feature_cols must be a non-empty list.")
    featured = engineer_features(raw)
    missing = [c for c in feature_cols if c not in featured.columns]
    if missing:
        raise ValueError("Feature engineering did not produce expected columns: " + ", ".join(missing[:10]))
    final_rows = featured.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1).copy()
    X = final_rows[list(feature_cols)]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Engineered model features contain non-finite values.")
    pred = np.asarray(artifact["model"].predict(X), dtype=float).reshape(-1)
    if len(pred) != len(final_rows) or not np.isfinite(pred).all():
        raise ValueError("Model returned invalid or non-finite RUL predictions.")
    cap = float(artifact.get("rul_cap", 125))
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Model artifact rul_cap must be a positive finite number.")
    final_rows["predicted_RUL"] = np.clip(pred, 0, cap)
    predictions = final_rows[["engine_id", "cycle", "predicted_RUL"]].rename(columns={"cycle": "last_cycle"})
    return predictions.sort_values("engine_id").reset_index(drop=True), featured


def fit_condition_aware_anomaly_model(featured: pd.DataFrame, contamination: float = 0.03):
    """Fit Isolation Forest models within operating regimes inferred from engine settings.

    Regimes are discovered from the three C-MAPSS operating settings. A global
    detector is used for small regimes to avoid fitting unstable local models.
    Scores are relative anomaly scores, not calibrated failure probabilities.
    """
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import RobustScaler, StandardScaler

    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5.")
    required = ["engine_id", "cycle"] + SETTING_COLUMNS
    missing = [c for c in required if c not in featured.columns]
    if missing:
        raise ValueError("Missing operating-condition columns: " + ", ".join(missing))

    feature_cols = [
        c for c in featured.columns
        if c.startswith("sensor_") and
        (c.endswith("_roll_mean") or c.endswith("_roll_std") or c.endswith("_diff"))
    ]
    if not feature_cols:
        raise ValueError("No engineered sensor features are available.")
    X = featured[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if len(X) < 20:
        raise ValueError("At least 20 telemetry rows are required for anomaly detection.")

    settings = featured[SETTING_COLUMNS].replace([np.inf, -np.inf], np.nan)
    settings = settings.fillna(settings.median()).fillna(0.0)
    settings_scaler = StandardScaler()
    settings_scaled = settings_scaler.fit_transform(settings)
    distinct = np.unique(np.round(settings_scaled, decimals=5), axis=0).shape[0]
    n_regimes = max(1, min(6, distinct, len(featured) // 40))

    if n_regimes == 1:
        regime_ids = np.zeros(len(featured), dtype=int)
    else:
        regime_ids = KMeans(n_clusters=n_regimes, n_init=10, random_state=42).fit_predict(settings_scaled)

    # Global fallback keeps small clusters usable without overfitting.
    global_scaler = RobustScaler()
    global_X = global_scaler.fit_transform(X)
    global_detector = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=42
    ).fit(global_X)

    labels = np.zeros(len(featured), dtype=bool)
    scores = np.zeros(len(featured), dtype=float)
    model_details = []
    for regime_id in sorted(np.unique(regime_ids)):
        positions = np.flatnonzero(regime_ids == regime_id)
        local_X = X.iloc[positions]
        used_local_model = len(positions) >= 40
        if used_local_model:
            scaler = RobustScaler()
            transformed = scaler.fit_transform(local_X)
            detector = IsolationForest(
                n_estimators=200, contamination=contamination, random_state=42
            ).fit(transformed)
            labels[positions] = detector.predict(transformed) == -1
            scores[positions] = -detector.score_samples(transformed)
        else:
            labels[positions] = global_detector.predict(global_X[positions]) == -1
            scores[positions] = -global_detector.score_samples(global_X[positions])
        model_details.append({
            "operating_regime": f"Regime {int(regime_id) + 1}",
            "observations": int(len(positions)),
            "detector": "regime-specific" if used_local_model else "global fallback",
        })

    result = featured[["engine_id", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS].copy()
    result["operating_regime"] = [f"Regime {int(x) + 1}" for x in regime_ids]
    result["anomaly"] = labels
    result["anomaly_score"] = scores
    metadata = {
        "n_regimes": int(n_regimes),
        "regimes": model_details,
        "min_local_model_rows": 40,
        "method": "KMeans on operating settings + regime-specific Isolation Forest",
    }
    return result, metadata, feature_cols


def evaluate_anomaly_models(featured: pd.DataFrame, contamination: float = 0.03, train_fraction: float = 0.70):
    """Compare global and condition-aware Isolation Forest on a per-engine temporal holdout.

    Models are fitted on each engine's earlier cycles and evaluated on its later
    cycles. With no ground-truth fault labels, outputs are descriptive diagnostics,
    not precision/recall or proof of predictive superiority.
    """
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import RobustScaler, StandardScaler

    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5.")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.")
    feature_cols = [
        c for c in featured.columns
        if c.startswith("sensor_") and
        (c.endswith("_roll_mean") or c.endswith("_roll_std") or c.endswith("_diff"))
    ]
    required = ["engine_id", "cycle"] + SETTING_COLUMNS
    missing = [c for c in required + feature_cols if c not in featured.columns]
    if missing:
        raise ValueError("Missing evaluation columns: " + ", ".join(missing[:10]))
    if len(feature_cols) == 0:
        raise ValueError("No engineered sensor features are available.")

    data = featured.copy().sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    train_mask = pd.Series(False, index=data.index)
    for _, indices in data.groupby("engine_id", sort=False).groups.items():
        ordered = data.loc[list(indices)].sort_values("cycle").index
        split = max(1, min(len(ordered) - 1, int(np.floor(len(ordered) * train_fraction))))
        train_mask.loc[ordered[:split]] = True
    train = data.loc[train_mask].copy()
    test = data.loc[~train_mask].copy()
    if len(train) < 40 or len(test) < 20:
        raise ValueError("Need at least 40 training and 20 held-out observations; upload longer engine histories.")

    X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_test = test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    global_scaler = RobustScaler().fit(X_train)
    global_train = global_scaler.transform(X_train)
    global_test = global_scaler.transform(X_test)
    global_model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(global_train)
    global_train_scores = -global_model.score_samples(global_train)
    global_test_scores = -global_model.score_samples(global_test)
    global_threshold = float(np.quantile(global_train_scores, 1 - contamination))
    global_flags = global_test_scores >= global_threshold

    settings_scaler = StandardScaler().fit(train[SETTING_COLUMNS])
    settings_train = settings_scaler.transform(train[SETTING_COLUMNS])
    settings_test = settings_scaler.transform(test[SETTING_COLUMNS])
    distinct = np.unique(np.round(settings_train, 5), axis=0).shape[0]
    n_regimes = max(1, min(6, distinct, len(train) // 40))
    if n_regimes == 1:
        train_regimes = np.zeros(len(train), dtype=int)
        test_regimes = np.zeros(len(test), dtype=int)
    else:
        clusterer = KMeans(n_clusters=n_regimes, n_init=10, random_state=42).fit(settings_train)
        train_regimes = clusterer.labels_
        test_regimes = clusterer.predict(settings_test)

    condition_scores = np.zeros(len(test), dtype=float)
    condition_flags = np.zeros(len(test), dtype=bool)
    regime_rows = []
    for regime_id in sorted(np.unique(train_regimes)):
        train_pos = np.flatnonzero(train_regimes == regime_id)
        test_pos = np.flatnonzero(test_regimes == regime_id)
        if len(test_pos) == 0:
            continue
        local_scaler = RobustScaler().fit(X_train.iloc[train_pos])
        local_train = local_scaler.transform(X_train.iloc[train_pos])
        local_test = local_scaler.transform(X_test.iloc[test_pos])
        if len(train_pos) >= 40:
            local_model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(local_train)
            train_scores = -local_model.score_samples(local_train)
            test_scores = -local_model.score_samples(local_test)
            detector_name = "regime-specific"
        else:
            train_scores = global_train_scores[train_pos]
            test_scores = global_test_scores[test_pos]
            detector_name = "global fallback"
        threshold = float(np.quantile(train_scores, 1 - contamination))
        condition_scores[test_pos] = test_scores
        condition_flags[test_pos] = test_scores >= threshold
        regime_rows.append({
            "operating_regime": f"Regime {int(regime_id) + 1}",
            "train_observations": int(len(train_pos)),
            "test_observations": int(len(test_pos)),
            "flagged_test_observations": int(condition_flags[test_pos].sum()),
            "flagged_test_rate": float(condition_flags[test_pos].mean()),
            "detector": detector_name,
        })

    comparison = test[["engine_id", "cycle"] + SETTING_COLUMNS].copy()
    comparison["operating_regime"] = [f"Regime {int(x) + 1}" for x in test_regimes]
    comparison["global_score"] = global_test_scores
    comparison["global_flag"] = global_flags
    comparison["condition_aware_score"] = condition_scores
    comparison["condition_aware_flag"] = condition_flags

    summary = pd.DataFrame([
        {
            "model": "Global Isolation Forest",
            "test_observations": len(test),
            "flagged_observations": int(global_flags.sum()),
            "flagged_rate": float(global_flags.mean()),
            "score_p95": float(np.quantile(global_test_scores, 0.95)),
            "score_p99": float(np.quantile(global_test_scores, 0.99)),
        },
        {
            "model": "Condition-aware Isolation Forest",
            "test_observations": len(test),
            "flagged_observations": int(condition_flags.sum()),
            "flagged_rate": float(condition_flags.mean()),
            "score_p95": float(np.quantile(condition_scores, 0.95)),
            "score_p99": float(np.quantile(condition_scores, 0.99)),
        },
    ])
    metadata = {
        "train_observations": int(len(train)),
        "test_observations": int(len(test)),
        "train_fraction": float(train_fraction),
        "contamination": float(contamination),
        "n_regimes": int(n_regimes),
        "regimes": regime_rows,
        "split": "Per-engine temporal holdout; earlier cycles train, later cycles test",
    }
    return comparison, summary, metadata
