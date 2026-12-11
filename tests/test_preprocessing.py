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
