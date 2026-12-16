"""Evaluate the bundled AeroSense FD004 RUL model on official held-out test data.

Expected inputs:
  test_FD004.txt  - NASA C-MAPSS FD004 test telemetry (26 whitespace-separated columns)
  RUL_FD004.txt   - one true RUL value per test engine, in engine-ID order

This script does not train or modify the model. It reports both:
  * capped-target metrics, matching the model's piecewise RUL training target;
  * raw-target metrics, comparing predictions with the official uncapped RUL values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import RAW_COLUMNS, make_engine_predictions, validate_telemetry


def load_test_telemetry(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Test telemetry file not found: {path}")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        if frame.shape[1] == 26 and not set(RAW_COLUMNS).issubset(frame.columns):
            frame = pd.read_csv(path, header=None, names=RAW_COLUMNS)
    else:
        frame = pd.read_csv(path, sep=r"\\s+", header=None, names=RAW_COLUMNS, engine="python")
    return validate_telemetry(frame)


def load_true_rul(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"True RUL file not found: {path}")
    values = pd.read_csv(path, sep=r"\\s+", header=None).iloc[:, 0]
    values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("RUL file must contain one finite, non-negative value per engine.")
    return values


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AeroSense on NASA C-MAPSS FD004 test data.")
    parser.add_argument("--test", type=Path, default=Path("data/test_FD004.txt"))
    parser.add_argument("--rul", type=Path, default=Path("data/RUL_FD004.txt"))
    parser.add_argument("--model", type=Path, default=Path("models/fd004_rul_model.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_results"))
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model artifact not found: {args.model}")
    raw = load_test_telemetry(args.test)
    true_rul = load_true_rul(args.rul)
    artifact = joblib.load(args.model)
    predictions, _ = make_engine_predictions(raw, artifact)

    expected_ids = np.arange(1, len(true_rul) + 1)
    actual_ids = np.sort(raw["engine_id"].unique())
    if len(predictions) != len(true_rul):
        raise ValueError(
            f"Engine/target count mismatch: {len(predictions)} predictions vs "
            f"{len(true_rul)} true RUL values. Check that both files are from FD004."
        )
    if not np.array_equal(actual_ids, expected_ids):
        raise ValueError(
            "Test engine IDs must be consecutive starting at 1 and align with RUL_FD004.txt. "
            f"Found IDs from {actual_ids.min()} to {actual_ids.max()} ({len(actual_ids)} unique)."
        )

    results = predictions.merge(
        pd.DataFrame({"engine_id": expected_ids, "true_RUL_raw": true_rul}),
        on="engine_id", how="inner", validate="one_to_one"
    )
    if len(results) != len(true_rul):
        raise ValueError("Could not align every prediction with its official RUL target.")

    cap = float(artifact.get("rul_cap", 125))
    results["true_RUL_capped"] = results["true_RUL_raw"].clip(upper=cap)
    results["absolute_error_raw"] = (results["predicted_RUL"] - results["true_RUL_raw"]).abs()
    results["absolute_error_capped"] = (results["predicted_RUL"] - results["true_RUL_capped"]).abs()

    report = {
        "dataset": "NASA C-MAPSS FD004 official test split",
        "engines_evaluated": int(len(results)),
        "model_rul_cap": cap,
        "prediction_target": "Final-cycle RUL per engine",
        "capped_target_metrics": regression_metrics(
            results["true_RUL_capped"].to_numpy(), results["predicted_RUL"].to_numpy()
        ),
        "raw_official_target_metrics": regression_metrics(
            results["true_RUL_raw"].to_numpy(), results["predicted_RUL"].to_numpy()
        ),
        "interpretation": (
            "Capped metrics align with the model's capped training target. Raw metrics compare "
            "against the uncapped official test targets; they may be worse when true RUL exceeds "
            "the model cap. Neither metric establishes operational aircraft performance."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "fd004_test_evaluation.csv"
    report_path = args.output_dir / "fd004_test_evaluation.json"
    results.to_csv(predictions_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\\nSaved per-engine results: {predictions_path}")
    print(f"Saved metric report:      {report_path}")


if __name__ == "__main__":
    main()
