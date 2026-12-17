import numpy as np
import pandas as pd

from preprocessing import RAW_COLUMNS
from fault_benchmark import run_fault_injection_benchmark


def synthetic_telemetry():
    rng = np.random.default_rng(7)
    rows = []
    for engine in range(1, 5):
        mode = float(engine % 2)
        for cycle in range(1, 81):
            sensors = (np.linspace(10, 30, 21) + cycle * 0.15 + mode * 2
                       + rng.normal(0, 0.15, 21))
            rows.append([engine, cycle, mode, mode * 0.5, 100.0 + mode] + sensors.tolist())
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def test_fault_injection_benchmark_labels_only_held_out_rows_and_returns_metrics():
    comparison, metrics, metadata = run_fault_injection_benchmark(
        synthetic_telemetry(), contamination=0.05, train_fraction=0.70, random_state=11
    )

    expected_detectors = {
        "Global Isolation Forest",
        "Condition-aware Isolation Forest",
        "Robust Sensor Deviation",
    }
    assert set(metrics["detector"]) == expected_detectors
    assert comparison["ground_truth_fault"].dtype == bool
    assert comparison.loc[comparison.ground_truth_fault, "injected_fault_type"].isin(
        ["Bias", "Drift", "Stuck"]
    ).all()
    assert not comparison.loc[~comparison.ground_truth_fault, "injected_fault_type"].ne("Normal").any()
    assert comparison.loc[comparison.ground_truth_fault, "cycle"].min() > 56
    assert metadata["injected_engines"] == 4
    assert metadata["injected_observations"] > 0
    assert np.isfinite(metrics[["precision", "recall", "f1_score", "false_positive_rate"]].to_numpy()).all()
    assert metrics[["precision", "recall", "f1_score", "false_positive_rate"]].to_numpy().min() >= 0
    assert metrics[["precision", "recall", "f1_score", "false_positive_rate"]].to_numpy().max() <= 1
