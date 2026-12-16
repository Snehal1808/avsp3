import numpy as np
import pandas as pd
import pytest

from preprocessing import RAW_COLUMNS, SENSOR_COLUMNS, engineer_features, make_engine_predictions, validate_telemetry


def sample_rows():
    rows = []
    for engine in (1, 2):
        for cycle in range(1, 7):
            rows.append([engine, cycle, 0.1, 0.2, 100.0] + [float(cycle + i) for i in range(21)])
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def test_validate_sorts_and_preserves_rows():
    clean = validate_telemetry(sample_rows().sample(frac=1, random_state=7))
    assert len(clean) == 12
    assert (clean.iloc[0].engine_id, clean.iloc[0].cycle) == (1, 1)


def test_validate_rejects_duplicate_engine_cycle():
    raw = sample_rows()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_telemetry(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))


def test_validate_rejects_non_positive_cycle():
    raw = sample_rows()
    raw.loc[0, "cycle"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_telemetry(raw)


def test_features_are_finite_and_grouped_by_engine():
    featured = engineer_features(sample_rows())
    cols = [c for c in featured if "_roll_" in c or c.endswith("_diff")]
    assert np.isfinite(featured[cols].to_numpy()).all()
    assert featured.loc[featured.engine_id == 2, "sensor_1_diff"].iloc[0] == 0


def test_predictions_have_one_row_per_engine():
    class DummyModel:
        def predict(self, frame):
            return np.full(len(frame), 42.5)
    cols = SENSOR_COLUMNS + ["setting_1", "setting_2", "setting_3"]
    predictions, _ = make_engine_predictions(
        sample_rows(), {"model": DummyModel(), "feature_cols": cols, "rul_cap": 125}
    )
    assert predictions.engine_id.tolist() == [1, 2]
    assert predictions.predicted_RUL.tolist() == [42.5, 42.5]



def test_condition_aware_anomaly_detection_returns_regimes_and_finite_scores():
    from preprocessing import fit_condition_aware_anomaly_model

    rows = []
    for engine in range(1, 5):
        for cycle in range(1, 31):
            # Two distinct operating-setting groups, with enough observations
            # per regime to fit local detectors.
            mode = 0.0 if engine <= 2 else 1.0
            row = [engine, cycle, mode, mode * 0.5, 100.0 + mode]
            row += [float(cycle + sensor * 0.1 + mode * sensor) for sensor in range(1, 22)]
            rows.append(row)
    raw = pd.DataFrame(rows, columns=RAW_COLUMNS)
    featured = engineer_features(raw)
    anomalies, metadata, feature_cols = fit_condition_aware_anomaly_model(featured)

    assert len(anomalies) == len(raw)
    assert anomalies["operating_regime"].nunique() == 2
    assert anomalies["anomaly"].dtype == bool
    assert np.isfinite(anomalies["anomaly_score"]).all()
    assert feature_cols
    assert metadata["n_regimes"] == 2
    assert all(item["detector"] == "regime-specific" for item in metadata["regimes"])



def test_anomaly_model_comparison_uses_temporal_holdout_and_returns_both_detectors():
    from preprocessing import evaluate_anomaly_models

    rows = []
    for engine in range(1, 5):
        for cycle in range(1, 61):
            mode = 0.0 if engine <= 2 else 1.0
            row = [engine, cycle, mode + cycle * 0.001, mode * 0.5, 100.0 + mode]
            row += [float(cycle + sensor * 0.1 + mode * sensor) for sensor in range(1, 22)]
            rows.append(row)
    featured = engineer_features(pd.DataFrame(rows, columns=RAW_COLUMNS))
    comparison, summary, metadata = evaluate_anomaly_models(featured, contamination=0.03)

    assert len(comparison) > 0
    assert set(summary["model"]) == {"Global Isolation Forest", "Condition-aware Isolation Forest"}
    assert metadata["train_observations"] + metadata["test_observations"] == len(featured)
    assert (comparison["cycle"] > 0).all()
    assert comparison["global_score"].notna().all()
    assert comparison["condition_aware_score"].notna().all()
    assert comparison["global_flag"].dtype == bool
    assert comparison["condition_aware_flag"].dtype == bool


def test_fault_injection_accepts_integer_sensor_columns():
    from fault_benchmark import run_fault_injection_benchmark

    rows = []
    for engine in (1, 2, 3):
        for cycle in range(1, 81):
            # Deliberately keep all sensor values integer-valued, matching CSVs
            # that pandas may infer as int64 and that previously broke injection.
            row = [engine, cycle, 0, 0, 100]
            row += [cycle + sensor for sensor in range(1, 22)]
            rows.append(row)
    raw = pd.DataFrame(rows, columns=RAW_COLUMNS)

    comparison, metrics, metadata = run_fault_injection_benchmark(raw, severity="Moderate")

    assert not comparison.empty
    assert len(metrics) == 3
    assert comparison["ground_truth_fault"].any()
    assert metadata["injected_observations"] > 0
    assert metadata["severity"] == "Moderate"
    assert len(metadata["fault_type_metrics"]) == 9
    assert {row["fault_type"] for row in metadata["fault_type_metrics"]} == {"Bias", "Drift", "Stuck"}
    assert set(metrics["detector"]) == {"Global Isolation Forest", "Condition-aware Isolation Forest", "Robust Sensor Deviation"}
    assert comparison["robust_sensor_score"].notna().all()
    assert comparison["robust_sensor_flag"].dtype == bool
    assert metadata["best_thresholds"]
    assert metadata["threshold_sweep"]
    assert 0.0 < metadata["positive_prevalence"] < 1.0
    assert set(metadata["average_precision"]) == {"Global Isolation Forest", "Condition-aware Isolation Forest", "Robust Sensor Deviation"}
    assert all(0.0 <= value <= 1.0 for value in metadata["average_precision"].values())
    assert all("f1_score" in value and "threshold" in value for value in metadata["best_thresholds"].values())
    assert all(0.0 <= row["f1_score"] <= 1.0 for row in metadata["fault_type_metrics"])
