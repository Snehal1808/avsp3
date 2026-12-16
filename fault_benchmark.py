"""Controlled fault-injection benchmark for unsupervised telemetry detectors.

Faults are injected only into each engine's temporally held-out tail. Labels
describe known synthetic perturbations, not real aircraft failures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import RAW_COLUMNS, SENSOR_COLUMNS, validate_telemetry, engineer_features, evaluate_anomaly_models


def run_fault_injection_benchmark(
    raw: pd.DataFrame,
    contamination: float = 0.03,
    train_fraction: float = 0.70,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Inject deterministic bias, drift and stuck-sensor faults into held-out cycles."""
    data = validate_telemetry(raw)
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.")
    if len(data) < 60 or data.engine_id.nunique() < 2:
        raise ValueError("Upload at least 60 telemetry rows across two or more engines.")

    rng = np.random.default_rng(random_state)
    injected = data.copy()
    # Cast each sensor column individually. A multi-column .loc assignment can
    # preserve the original integer block dtypes in some pandas versions, which
    # then rejects fractional bias/drift values during the later cell assignment.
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
            changed = original + 6.0 * scale
        elif fault_type == "Drift":
            changed = original + np.linspace(0.0, 8.0 * scale, len(fault_idx))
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

    labels = injected[["engine_id", "cycle", "ground_truth_fault", "injected_fault_type", "injected_sensor"]]
    featured = engineer_features(injected[RAW_COLUMNS])
    comparison, _, metadata = evaluate_anomaly_models(
        featured, contamination=contamination, train_fraction=train_fraction
    )
    comparison = comparison.merge(labels, on=["engine_id", "cycle"], how="left", validate="one_to_one")
    comparison["ground_truth_fault"] = comparison["ground_truth_fault"].fillna(False).astype(bool)

    truth = comparison["ground_truth_fault"].to_numpy(dtype=bool)
    metric_rows = []
    for detector, prediction_col in [
        ("Global Isolation Forest", "global_flag"),
        ("Condition-aware Isolation Forest", "condition_aware_flag"),
    ]:
        pred = comparison[prediction_col].to_numpy(dtype=bool)
        tp, fp = int(np.sum(truth & pred)), int(np.sum(~truth & pred))
        fn, tn = int(np.sum(truth & ~pred)), int(np.sum(~truth & ~pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        metric_rows.append({
            "detector": detector, "true_positives": tp, "false_positives": fp,
            "false_negatives": fn, "true_negatives": tn, "precision": precision,
            "recall": recall, "f1_score": f1, "false_positive_rate": fpr,
        })

    metadata.update({
        "benchmark": "Synthetic held-out sensor fault injection",
        "injected_engines": int(injected_engines),
        "injected_observations": int(labels["ground_truth_fault"].sum()),
        "fault_type_counts": labels.loc[labels.ground_truth_fault, "injected_fault_type"].value_counts().to_dict(),
        "fault_types": "Bias (+6 robust scales), linear drift (up to +8 robust scales), stuck sensor",
        "label_scope": "Known synthetic perturbations only; not verified real-world failure labels",
        "random_state": int(random_state),
    })
    return comparison, pd.DataFrame(metric_rows), metadata
