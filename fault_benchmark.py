"""Controlled synthetic fault-injection benchmark for anomaly detectors.

Labels represent deliberately injected telemetry perturbations, not real failures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from preprocessing import (
    RAW_COLUMNS, SENSOR_COLUMNS, validate_telemetry, engineer_features,
    evaluate_anomaly_models,
)

SEVERITY_LEVELS = {
    "Mild": {"bias": 2.0, "drift": 3.0},
    "Moderate": {"bias": 4.0, "drift": 5.0},
    "Severe": {"bias": 6.0, "drift": 8.0},
}


def _binary_metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    tn = int(np.sum(~truth & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
        "precision": precision, "recall": recall,
        "f1_score": f1, "false_positive_rate": fpr,
    }


def run_fault_injection_benchmark(
    raw: pd.DataFrame,
    contamination: float = 0.03,
    train_fraction: float = 0.70,
    random_state: int = 42,
    severity: str = "Severe",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Inject bias, drift and stuck-sensor faults into per-engine held-out tails."""
    data = validate_telemetry(raw)
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.")
    if severity not in SEVERITY_LEVELS:
        raise ValueError(f"severity must be one of: {', '.join(SEVERITY_LEVELS)}")
    if len(data) < 60 or data.engine_id.nunique() < 2:
        raise ValueError("Upload at least 60 telemetry rows across two or more engines.")

    rng = np.random.default_rng(random_state)
    injected = data.copy()
    for sensor_column in SENSOR_COLUMNS:
        injected[sensor_column] = pd.to_numeric(
            injected[sensor_column], errors="raise"
        ).astype(np.float64)

    injected["ground_truth_fault"] = False
    injected["injected_fault_type"] = "Normal"
    injected["injected_sensor"] = ""
    scales = {}
    for sensor in SENSOR_COLUMNS:
        q1, q3 = data[sensor].quantile([0.25, 0.75])
        scale = float((q3 - q1) / 1.349)
        if not np.isfinite(scale) or scale < 1e-8:
            scale = float(data[sensor].std())
        scales[sensor] = max(scale if np.isfinite(scale) else 0.0, 1e-6)

    multipliers = SEVERITY_LEVELS[severity]
    fault_types = ["Bias", "Drift", "Stuck"]
    injected_engines = 0
    for engine_index, (_, group) in enumerate(injected.groupby("engine_id", sort=True)):
        ordered = group.sort_values("cycle").index
        split = int(np.floor(len(ordered) * train_fraction))
        holdout = ordered[split:]
        if len(holdout) < 6:
            continue
        duration = min(max(3, int(round(len(holdout) * 0.12))), len(holdout))
        start = int(rng.integers(0, len(holdout) - duration + 1))
        fault_idx = holdout[start:start + duration]
        sensor = SENSOR_COLUMNS[int(rng.integers(0, len(SENSOR_COLUMNS)))]
        fault_type = fault_types[engine_index % len(fault_types)]
        scale = scales[sensor]
        original = injected.loc[fault_idx, sensor].to_numpy(dtype=float)

        if fault_type == "Bias":
            changed = original + multipliers["bias"] * scale
        elif fault_type == "Drift":
            changed = original + np.linspace(0.0, multipliers["drift"] * scale, len(fault_idx))
        else:
            stuck_value = float(injected.loc[ordered[split - 1], sensor])
            changed = np.full(len(fault_idx), stuck_value)

        injected.loc[fault_idx, sensor] = changed
        injected.loc[fault_idx, "ground_truth_fault"] = True
        injected.loc[fault_idx, "injected_fault_type"] = fault_type
        injected.loc[fault_idx, "injected_sensor"] = sensor
        injected_engines += 1

    if not injected["ground_truth_fault"].any():
        raise ValueError("No eligible held-out engine histories were available for fault injection.")

    labels = injected[[
        "engine_id", "cycle", "ground_truth_fault", "injected_fault_type", "injected_sensor"
    ]]
    featured = engineer_features(injected[RAW_COLUMNS])
    comparison, _, model_metadata = evaluate_anomaly_models(
        featured, contamination=contamination, train_fraction=train_fraction
    )
    comparison = comparison.merge(
        labels, on=["engine_id", "cycle"], how="left", validate="one_to_one"
    )
    comparison["ground_truth_fault"] = comparison["ground_truth_fault"].fillna(False).astype(bool)

    # Robust sensor-deviation baseline. Fit robust centers/scales only on
    # earlier cycles, then score later cycles using rolling mean/std/diff.
    train_parts = []
    for _, group in featured.groupby("engine_id", sort=True):
        ordered = group.sort_values("cycle")
        split = int(np.floor(len(ordered) * train_fraction))
        train_parts.append(ordered.iloc[:split])
    baseline_train = pd.concat(train_parts, ignore_index=True)
    robust_feature_cols = [
        col for col in featured.columns
        if col.startswith("sensor_") and
        (col.endswith("_roll_mean") or col.endswith("_roll_std") or col.endswith("_diff"))
    ]
    train_matrix = baseline_train[robust_feature_cols].replace([np.inf, -np.inf], np.nan)
    test_matrix = comparison[["engine_id", "cycle"]].merge(
        featured[["engine_id", "cycle"] + robust_feature_cols],
        on=["engine_id", "cycle"], how="left", validate="one_to_one"
    )[robust_feature_cols].replace([np.inf, -np.inf], np.nan)
    centers = train_matrix.median()
    scales = (train_matrix.quantile(0.75) - train_matrix.quantile(0.25)) / 1.349
    fallback_scales = train_matrix.std()
    scales = scales.where(scales > 1e-8, fallback_scales).fillna(1.0).clip(lower=1e-6)
    robust_train_scores = ((train_matrix.fillna(centers) - centers).abs() / scales).max(axis=1)
    robust_test_scores = ((test_matrix.fillna(centers) - centers).abs() / scales).max(axis=1)
    robust_threshold = float(robust_train_scores.quantile(1 - contamination))
    comparison["robust_sensor_score"] = robust_test_scores.to_numpy(dtype=float)
    comparison["robust_sensor_flag"] = comparison["robust_sensor_score"] >= robust_threshold

    detector_columns = [
        ("Global Isolation Forest", "global_flag", "global_score"),
        ("Condition-aware Isolation Forest", "condition_aware_flag", "condition_aware_score"),
        ("Robust Sensor Deviation", "robust_sensor_flag", "robust_sensor_score"),
    ]
    metric_rows = []
    type_metric_rows = []
    threshold_rows = []
    best_thresholds = {}
    truth = comparison["ground_truth_fault"].to_numpy(dtype=bool)

    for detector, prediction_col, score_col in detector_columns:
        pred = comparison[prediction_col].to_numpy(dtype=bool)
        metric_rows.append({"detector": detector, "evaluation": "All injected faults", **_binary_metrics(truth, pred)})

        for fault_type in ("Bias", "Drift", "Stuck"):
            type_truth = comparison["injected_fault_type"].eq(fault_type).to_numpy()
            type_metric_rows.append({
                "detector": detector, "fault_type": fault_type,
                **_binary_metrics(type_truth, pred),
            })

        # This labelled-set threshold sweep is an optimistic diagnostic only:
        # the selected threshold must not be reused as a deployment threshold.
        scores = comparison[score_col].to_numpy(dtype=float)
        precision_curve, recall_curve, thresholds = precision_recall_curve(truth, scores)
        if len(thresholds):
            f1_values = (
                2 * precision_curve[:-1] * recall_curve[:-1]
                / np.maximum(precision_curve[:-1] + recall_curve[:-1], 1e-12)
            )
            best_idx = int(np.argmax(f1_values))
            best_threshold = float(thresholds[best_idx])
            best_thresholds[detector] = {
                "threshold": best_threshold,
                "precision": float(precision_curve[best_idx]),
                "recall": float(recall_curve[best_idx]),
                "f1_score": float(f1_values[best_idx]),
            }
            for idx in np.linspace(0, len(thresholds) - 1, min(30, len(thresholds)), dtype=int):
                threshold_rows.append({
                    "detector": detector, "threshold": float(thresholds[idx]),
                    "precision": float(precision_curve[idx]),
                    "recall": float(recall_curve[idx]),
                    "f1_score": float(f1_values[idx]),
                })

    metadata = {
        **model_metadata,
        "benchmark": "Synthetic held-out sensor fault injection",
        "severity": severity,
        "severity_multipliers": multipliers,
        "injected_engines": int(injected_engines),
        "injected_observations": int(labels["ground_truth_fault"].sum()),
        "fault_type_counts": labels.loc[labels.ground_truth_fault, "injected_fault_type"].value_counts().to_dict(),
        "fault_types": "Bias, linear drift, stuck sensor",
        "label_scope": "Known synthetic perturbations only; not verified real-world failure labels",
        "random_state": int(random_state),
        "fault_type_metrics": type_metric_rows,
        "threshold_sweep": threshold_rows,
        "positive_prevalence": float(truth.mean()),
        "average_precision": {
            detector: float(average_precision_score(truth, comparison[score_col].to_numpy(dtype=float)))
            for detector, _, score_col in detector_columns
        },
        "best_thresholds": best_thresholds,
        "threshold_warning": "Best thresholds are selected using the labelled synthetic evaluation set; they are optimistic diagnostics and must not be deployed without a separate calibration set.",
    }
    return comparison, pd.DataFrame(metric_rows), metadata
