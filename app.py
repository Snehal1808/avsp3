from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from fault_benchmark import run_fault_injection_benchmark

from preprocessing import (
    SENSOR_COLUMNS,
    load_telemetry,
    make_engine_predictions,
    fit_condition_aware_anomaly_model,
    evaluate_anomaly_models
)

from backend.storage import init_db, save_observation, load_history, load_alerts

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fd004_rul_model.joblib"
REPORT_PATH = ROOT / "training_report.json"
SAMPLE_PREDICTIONS_PATH = ROOT / "fd004_test_predictions.csv"

st.set_page_config(page_title="AeroSense | Engine Health", page_icon="✈️", layout="wide")
init_db()

st.markdown("""
<style>
.stApp {background:#0b1220;color:#e8eef8}
[data-testid="stSidebar"] {background:#101b2d}
[data-testid="stMetric"] {background:#142238;border:1px solid #263b59;padding:14px;border-radius:12px}
.hero {padding:20px 24px;border-radius:15px;background:linear-gradient(115deg,#132b48,#17243b 60%,#23334a);border:1px solid #2a4566;margin-bottom:16px}
.hero h1 {margin:0;color:#f5f8ff}.hero p {color:#b6c8df;margin:6px 0 0}
.note {color:#9fb1c9;font-size:.86rem}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_report():
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {}

def health_label(rul):
    if float(rul) <= 20: return "Critical"
    if float(rul) <= 50: return "Warning"
    return "Healthy"

def add_health(df):
    out = df.copy()
    out["health_status"] = out["predicted_RUL"].apply(health_label)
    return out

def get_artifact():
    try:
        artifact = load_model()
        if not isinstance(artifact, dict) or "model" not in artifact or "feature_cols" not in artifact:
            st.error("The saved model artifact must contain 'model' and 'feature_cols'.")
            st.stop()
        return artifact
    except Exception as exc:
        st.error(f"Unable to load model: {exc}")
        st.info("Check models/fd004_rul_model.joblib and use compatible scikit-learn/XGBoost versions.")
        st.stop()

def predict_raw(raw, artifact):
    predictions, featured = make_engine_predictions(raw, artifact)
    return add_health(predictions), featured

def show_model_explanation(artifact):
    st.subheader("Model explainability")
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    # The saved estimator is a sklearn Pipeline. TreeExplainer must receive
    # the final tree model and the transformed feature matrix, not the Pipeline.
    is_pipeline = hasattr(model, "steps") and len(model.steps) > 0
    tree_model = model.steps[-1][1] if is_pipeline else model
    preprocessor = model[:-1] if is_pipeline and len(model.steps) > 1 else None

    if hasattr(tree_model, "feature_importances_"):
        importances = np.asarray(tree_model.feature_importances_).reshape(-1)
        try:
            names = (list(preprocessor.get_feature_names_out(feature_cols))
                     if preprocessor is not None else list(feature_cols))
        except Exception:
            names = list(feature_cols) if len(feature_cols) == len(importances) else [
                f"transformed_feature_{i}" for i in range(len(importances))
            ]
        if len(names) != len(importances):
            names = [f"transformed_feature_{i}" for i in range(len(importances))]
        imp = pd.DataFrame({"feature": names, "importance": importances})
        imp = imp.sort_values("importance", ascending=False).head(20)
        fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     title="Top XGBoost feature importance")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Global feature importance describes model reliance; it is not a causal explanation.")
    else:
        st.info("Global tree feature importance is unavailable for this estimator.")

    featured = st.session_state.get("featured_data")
    if featured is None:
        st.info("Upload raw telemetry first to enable a local explanation for an individual engine.")
        return

    try:
        import shap
        engine_ids = sorted(featured.engine_id.unique().tolist())
        selected_engine = st.selectbox("Engine for local explanation", engine_ids, key="shap_engine")
        engine_rows = featured[featured.engine_id == selected_engine].sort_values("cycle")
        row = engine_rows.iloc[[-1]][feature_cols]
        if st.button("Calculate SHAP explanation", type="primary"):
            with st.spinner("Calculating SHAP values..."):
                model_input = preprocessor.transform(row) if preprocessor is not None else row
                explainer = shap.TreeExplainer(tree_model)
                shap_result = explainer.shap_values(model_input)
                values = np.asarray(shap_result)
                if values.ndim == 3:
                    values = values[0, :, 0]
                elif values.ndim == 2:
                    values = values[0]
                else:
                    values = values.reshape(-1)

                try:
                    display_names = (list(preprocessor.get_feature_names_out(feature_cols))
                                     if preprocessor is not None else list(feature_cols))
                except Exception:
                    display_names = list(feature_cols) if len(feature_cols) == len(values) else [
                        f"transformed_feature_{i}" for i in range(len(values))
                    ]
                if len(display_names) != len(values):
                    display_names = [f"transformed_feature_{i}" for i in range(len(values))]

                explanation = pd.DataFrame({"feature": display_names, "shap_value": values})
                explanation["magnitude"] = explanation.shap_value.abs()
                explanation = explanation.nlargest(20, "magnitude").sort_values("shap_value")
                fig = px.bar(explanation, x="shap_value", y="feature", orientation="h",
                             color="shap_value", color_continuous_midpoint=0,
                             title=f"SHAP contribution for Engine {selected_engine} · latest cycle")
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Positive/negative SHAP values indicate how features move the model output relative to its expected value. This is model attribution, not a confirmed physical fault cause.")
    except ImportError:
        st.warning("SHAP is not installed. Add 'shap' to requirements.txt and redeploy to enable local explanations.")
    except Exception as exc:
        st.error(f"SHAP explanation could not be calculated: {exc}")

def page_live(artifact):
    st.subheader("Live telemetry replay")
    st.warning("DEMO MODE: this replays recorded NASA C-MAPSS telemetry. It is not a live feed from a real aircraft.")
    raw = st.session_state.get("raw_telemetry")
    if raw is None:
        st.info("First upload a raw FD004 TXT/CSV file under Data Upload & Prediction. Then return here to replay it.")
        return
    engines = sorted(raw.engine_id.unique().tolist())
    engine_id = st.selectbox("Engine to replay", engines, key="live_engine")
    engine_raw = raw[raw.engine_id == engine_id].sort_values("cycle").reset_index(drop=True)
    max_rows = len(engine_raw)
    if max_rows < 6:
        st.warning("This engine has too few cycles for a meaningful rolling-window replay.")
        return
    if "live_cycle_index" not in st.session_state or st.session_state.get("live_engine_active") != engine_id:
        st.session_state.live_cycle_index = min(5, max_rows)
        st.session_state.live_engine_active = engine_id
    c1, c2, c3 = st.columns(3)
    c1.metric("Available cycles", max_rows)
    c2.metric("Current replay cycle", int(st.session_state.live_cycle_index))
    c3.metric("Replay engine", int(engine_id))
    interval = st.slider("Replay speed (seconds per update)", 1, 10, 2)
    auto = st.toggle("Auto-play telemetry", value=False)
    a, b = st.columns(2)
    if a.button("Advance one cycle", type="primary"):
        st.session_state.live_cycle_index = min(max_rows, st.session_state.live_cycle_index + 1)
    if b.button("Reset replay"):
        st.session_state.live_cycle_index = min(5, max_rows)

    @st.fragment(run_every=interval if auto else None)
    def live_panel():
        if auto and st.session_state.live_cycle_index < max_rows:
            st.session_state.live_cycle_index = min(max_rows, st.session_state.live_cycle_index + 1)
        upto = engine_raw.iloc[:int(st.session_state.live_cycle_index)].copy()
        pred, featured = predict_raw(upto, artifact)
        row = pred.iloc[0]
        x, y, z = st.columns(3)
        x.metric("Predicted RUL", f"{row.predicted_RUL:.1f} cycles")
        y.metric("Health band", row.health_status)
        z.metric("Last observed cycle", int(row.last_cycle))
        latest = upto.iloc[-1]
        sensor = st.selectbox("Sensor trend", SENSOR_COLUMNS, key="live_sensor")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=upto.cycle, y=upto[sensor], mode="lines+markers", name=sensor))
        fig.update_layout(template="plotly_dark", title=f"{sensor} · Engine {engine_id}", xaxis_title="Cycle",
                          yaxis_title="Sensor value", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        # Avoid duplicate database writes on timed fragment refreshes: write only when cycle changes.
        key = f"saved_live_cycle_{engine_id}"
        if st.session_state.get(key) != int(row.last_cycle):
            save_observation(int(engine_id), int(row.last_cycle), float(row.predicted_RUL),
                             str(row.health_status), {sensor: float(latest[sensor])})
            st.session_state[key] = int(row.last_cycle)
        if auto and st.session_state.live_cycle_index >= max_rows:
            st.success("Replay reached the final recorded cycle.")
        st.caption("Auto-play advances through recorded NASA telemetry. Each new cycle is saved to local SQLite history.")
    live_panel()

def main():
    # Keep uploaded results separate from the bundled demonstration predictions.
    defaults = {
        "raw_telemetry": None, "predictions": None, "featured_data": None,
        "source_name": "No file uploaded", "dataset_mode": "Preloaded demo"
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.sidebar.markdown("## ✈️ AeroSense")
    st.sidebar.caption("Aircraft Engine Predictive Maintenance")
    pages = ["Fleet Overview", "Engine Diagnostics", "Sensor Monitoring", "Model Performance",
             "Data Upload & Prediction", "Live Telemetry Replay", "Anomaly Detection",
             "Explainability", "Prediction History", "Alerts"]
    page = st.sidebar.radio("Navigation", pages)
    st.sidebar.divider()
    st.sidebar.markdown("**Active dataset**")
    uploaded_available = st.session_state.predictions is not None
    mode_options = ["Preloaded demo"] + (["Uploaded dataset"] if uploaded_available else [])
    if st.session_state.dataset_mode not in mode_options:
        st.session_state.dataset_mode = "Preloaded demo"
    selected_source = st.sidebar.radio("Data source", mode_options, key="dataset_mode",
                                        help="Choose the bundled example predictions or results generated from your uploaded telemetry.")
    if st.sidebar.button("Reset to preloaded demo", use_container_width=True):
        st.session_state.raw_telemetry = None
        st.session_state.predictions = None
        st.session_state.featured_data = None
        st.session_state.source_name = "No file uploaded"
        st.session_state.dataset_mode = "Preloaded demo"
        st.session_state.pop("anomalies", None)
        st.rerun()
    st.sidebar.caption("NASA C-MAPSS · FD004")
    st.sidebar.caption("XGBoost · RUL regression · engineered sensor features")
    st.sidebar.caption("Replay uses recorded telemetry, not a live aircraft feed.")
    st.markdown('<div class="hero"><h1>AeroSense Engine Health Monitoring</h1><p>Predictive maintenance · RUL estimation · Anomaly monitoring · NASA C-MAPSS FD004</p></div>', unsafe_allow_html=True)
    if selected_source == "Uploaded dataset":
        st.info(f"Active source: uploaded file — {st.session_state.source_name}")
        active_featured = st.session_state.featured_data
    else:
        st.info("Active source: preloaded NASA FD004 demonstration predictions.")
        active_featured = None

    # Avoid loading the large model until a prediction-related page needs it.
    artifact = None
    if page not in ["Fleet Overview", "Model Performance", "Prediction History", "Alerts"]:
        artifact = get_artifact()

    if page == "Data Upload & Prediction":
        st.subheader("Upload engine telemetry")
        st.write("Upload the 26-column NASA C-MAPSS raw TXT or CSV telemetry file.")
        uploaded = st.file_uploader("Choose telemetry", type=["txt", "csv"])
        if uploaded and st.button("Run RUL predictions", type="primary"):
            try:
                with st.spinner("Engineering features and predicting RUL..."):
                    raw = load_telemetry(uploaded)
                    predictions, featured = predict_raw(raw, artifact)
                    st.session_state.raw_telemetry = raw
                    st.session_state.predictions = predictions
                    st.session_state.featured_data = featured
                    st.session_state.source_name = uploaded.name
                    st.session_state.dataset_mode = "Uploaded dataset"
                    # Clear all dataset-derived anomaly outputs after each upload.
                    for result_key in (
                        "anomalies", "anomaly_features", "anomaly_regime_metadata",
                        "anomaly_source_name", "anomaly_comparison",
                        "anomaly_comparison_summary", "anomaly_comparison_metadata",
                        "fault_benchmark_rows", "fault_benchmark_metrics",
                        "fault_benchmark_metadata", "fault_benchmark_source_name",
                    ):
                        st.session_state.pop(result_key, None)
                st.success(f"Predictions generated for {len(predictions)} engines. The dashboard is now using this uploaded dataset.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        if st.session_state.predictions is not None:
            st.dataframe(st.session_state.predictions, use_container_width=True, hide_index=True)
            st.download_button("Download predictions CSV", st.session_state.predictions.to_csv(index=False),
                               "aerosense_predictions.csv", "text/csv")
        return

    if page == "Live Telemetry Replay":
        if selected_source != "Uploaded dataset":
            st.info("Select Uploaded dataset in the sidebar and upload raw telemetry to use replay.")
        else:
            page_live(artifact)
        return

    if page == "Anomaly Detection":
        st.subheader("Unsupervised sensor anomaly detection")
        featured = active_featured
        if featured is None:
            st.info("Upload raw telemetry first. The bundled final RUL CSV does not contain cycle-level sensor readings.")
            return

        if st.button("Run Isolation Forest", type="primary"):
            try:
                anomalies, regime_metadata, cols = fit_condition_aware_anomaly_model(featured)
                st.session_state.anomalies = anomalies
                st.session_state.anomaly_features = cols
                st.session_state.anomaly_regime_metadata = regime_metadata
                st.session_state.anomaly_source_name = st.session_state.source_name
            except Exception as exc:
                st.error(str(exc))
                return

        anomalies = st.session_state.get("anomalies")
        if anomalies is None or st.session_state.get("anomaly_source_name") != st.session_state.source_name:
            st.info("Run Isolation Forest for the currently active uploaded dataset to view its anomaly analysis.")
            return

        anomalies = anomalies.copy()
        total_rows = len(anomalies)
        flagged = anomalies[anomalies["anomaly"]].copy()
        count = len(flagged)
        if count == 0:
            st.success("No observations were flagged by Isolation Forest for this dataset. You can still run the held-out detector comparison below.")

        # Percentiles are calculated against every row, not only flagged rows.
        anomalies["score_percentile"] = anomalies["anomaly_score"].rank(pct=True) * 100
        flagged = anomalies[anomalies["anomaly"]].copy()
        flagged["severity"] = np.select(
            [flagged["score_percentile"] >= 99.5, flagged["score_percentile"] >= 98.5],
            ["High", "Medium"], default="Low"
        )
        # Keep severity and percentile on the flagged-observation frame only.
        # Merging these columns back would create score_percentile_x/y duplicates.
        regime_metadata = st.session_state.get("anomaly_regime_metadata", {})
        st.markdown("#### Operating-condition regimes")
        st.caption("Operating regimes are clusters inferred from the three engine operating settings. Each sufficiently large regime gets its own Isolation Forest; small regimes use the global fallback.")
        regime_rows = anomalies.groupby("operating_regime").agg(
            observations=("cycle", "size"),
            flagged_observations=("anomaly", "sum")
        ).reset_index()
        regime_rows["flagged_rate"] = regime_rows["flagged_observations"] / regime_rows["observations"]
        st.dataframe(
            regime_rows.rename(columns={
                "operating_regime": "Operating regime",
                "observations": "Observations",
                "flagged_observations": "Flagged observations",
                "flagged_rate": "Flagged rate"
            }).style.format({"Flagged rate": "{:.1%}"}),
            use_container_width=True, hide_index=True
        )
        if regime_metadata.get("regimes"):
            st.caption("Detector assignment: " + "; ".join(
                f'{r["operating_regime"]}: {r["detector"]} ({r["observations"]:,} rows)'
                for r in regime_metadata["regimes"]
            ))

        st.markdown("#### Global vs condition-aware model evaluation")
        st.caption("A per-engine temporal holdout trains on earlier cycles and evaluates on later cycles. Because this dataset has no verified fault labels, compare score distributions and flag rates only—not accuracy, precision or recall.")
        eval_contamination = st.slider(
            "Evaluation contamination", min_value=0.01, max_value=0.10, value=0.03,
            step=0.01, key="anomaly_eval_contamination",
            help="Sets the training-score threshold for both detectors; it is not a measured fault prevalence."
        )
        if st.button("Run held-out model comparison", key="run_anomaly_comparison"):
            try:
                comparison, comparison_summary, comparison_metadata = evaluate_anomaly_models(
                    featured, contamination=eval_contamination
                )
                st.session_state.anomaly_comparison = comparison
                st.session_state.anomaly_comparison_summary = comparison_summary
                st.session_state.anomaly_comparison_metadata = comparison_metadata
                st.success("Held-out comparison completed.")
            except Exception as exc:
                st.error(f"Comparison could not be completed: {exc}")
        comparison_summary = st.session_state.get("anomaly_comparison_summary")
        if comparison_summary is not None and st.session_state.get("anomaly_source_name") == st.session_state.source_name:
            comparison_metadata = st.session_state.get("anomaly_comparison_metadata", {})
            m1, m2, m3 = st.columns(3)
            m1.metric("Training observations", f'{comparison_metadata.get("train_observations", 0):,}')
            m2.metric("Held-out observations", f'{comparison_metadata.get("test_observations", 0):,}')
            m3.metric("Operating regimes", str(comparison_metadata.get("n_regimes", 0)))
            st.caption(comparison_metadata.get("split", ""))
            st.dataframe(
                comparison_summary.rename(columns={
                    "model": "Detector", "test_observations": "Held-out rows",
                    "flagged_observations": "Flagged rows", "flagged_rate": "Flagged rate",
                    "score_p95": "Score 95th percentile", "score_p99": "Score 99th percentile"
                }).style.format({"Flagged rate": "{:.2%}", "Score 95th percentile": "{:.4f}", "Score 99th percentile": "{:.4f}"}),
                use_container_width=True, hide_index=True
            )
            comparison = st.session_state.anomaly_comparison
            score_long = comparison.melt(
                id_vars=["operating_regime"], value_vars=["global_score", "condition_aware_score"],
                var_name="Detector", value_name="Anomaly score"
            )
            score_long["Detector"] = score_long["Detector"].map({
                "global_score": "Global", "condition_aware_score": "Condition-aware"
            })
            fig_eval = px.box(
                score_long, x="Detector", y="Anomaly score", color="Detector",
                title="Held-out anomaly-score distributions", points=False
            )
            fig_eval.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_eval, use_container_width=True)
            regime_eval = pd.DataFrame(comparison_metadata.get("regimes", []))
            if not regime_eval.empty:
                st.markdown("##### Held-out flagged rate by operating regime")
                fig_regime = px.bar(
                    regime_eval, x="operating_regime", y="flagged_test_rate", color="detector",
                    title="Condition-aware detector · held-out flag rate by regime",
                    hover_data=["train_observations", "test_observations", "flagged_test_observations"]
                )
                fig_regime.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_tickformat=".0%")
                st.plotly_chart(fig_regime, use_container_width=True)
            st.download_button(
                "Download held-out comparison",
                comparison.to_csv(index=False),
                "aerosense_anomaly_model_comparison.csv",
                "text/csv"
            )

        st.markdown("#### Controlled synthetic fault-injection benchmark")
        st.caption("This experiment injects known bias, drift and stuck-sensor faults into held-out cycles only. It compares two Isolation Forest detectors with a robust sensor-deviation baseline. Metrics measure recovery of these simulated perturbations, not real aircraft failures.")
        benchmark_contamination = st.slider(
            "Fault benchmark contamination", min_value=0.01, max_value=0.15,
            value=0.05, step=0.01, key="fault_benchmark_contamination",
            help="Threshold setting for the two Isolation Forest detectors and robust baseline; it is not an assumed real fault prevalence."
        )
        benchmark_severity = st.selectbox(
            "Synthetic fault severity", ["Mild", "Moderate", "Severe"],
            index=2, key="fault_benchmark_severity",
            help="Controls the injected bias and drift magnitude. Stuck-sensor faults remain constant-value perturbations."
        )
        if st.button("Run controlled fault-injection benchmark", key="run_fault_benchmark"):
            try:
                with st.spinner("Injecting held-out sensor faults and evaluating detectors..."):
                    benchmark_rows, benchmark_metrics, benchmark_metadata = run_fault_injection_benchmark(
                        featured, contamination=benchmark_contamination, severity=benchmark_severity
                    )
                st.session_state.fault_benchmark_rows = benchmark_rows
                st.session_state.fault_benchmark_metrics = benchmark_metrics
                st.session_state.fault_benchmark_metadata = benchmark_metadata
                st.session_state.fault_benchmark_source_name = st.session_state.source_name
                st.success("Controlled benchmark completed.")
            except Exception as exc:
                st.error(f"Fault-injection benchmark could not be completed: {exc}")

        benchmark_metrics = st.session_state.get("fault_benchmark_metrics")
        if benchmark_metrics is not None and st.session_state.get("fault_benchmark_source_name") == st.session_state.source_name:
            benchmark_metadata = st.session_state.get("fault_benchmark_metadata", {})
            st.write(
                f"Injected {benchmark_metadata.get('injected_observations', 0):,} labelled observations "
                f"across {benchmark_metadata.get('injected_engines', 0)} engines."
            )
            st.caption(
                f"Severity: {benchmark_metadata.get('severity', 'Unknown')}. "
                f"Fault types: {benchmark_metadata.get('fault_type_counts', {})}. "
                f"Split: {benchmark_metadata.get('split', '')}."
            )
            st.dataframe(
                benchmark_metrics.rename(columns={
                    "detector": "Detector", "precision": "Precision", "recall": "Recall",
                    "f1_score": "F1-score", "false_positive_rate": "False-positive rate",
                    "true_positives": "True positives", "false_positives": "False positives",
                    "false_negatives": "False negatives", "true_negatives": "True negatives"
                }).style.format({
                    "Precision": "{:.1%}", "Recall": "{:.1%}", "F1-score": "{:.1%}",
                    "False-positive rate": "{:.1%}"
                }),
                use_container_width=True, hide_index=True
            )
            st.caption("Ground truth covers only the injected intervals. Rolling features can carry fault effects into nearby cycles. The robust baseline is fitted on earlier cycles only; this remains a controlled synthetic benchmark, not proof of real aircraft fault-detection performance.")

            fault_type_metrics = pd.DataFrame(benchmark_metadata.get("fault_type_metrics", []))
            if not fault_type_metrics.empty:
                st.markdown("##### Detection performance by injected fault type")
                st.dataframe(
                    fault_type_metrics.rename(columns={
                        "detector": "Detector", "fault_type": "Fault type",
                        "precision": "Precision", "recall": "Recall", "f1_score": "F1-score",
                        "false_positive_rate": "False-positive rate"
                    }).style.format({
                        "Precision": "{:.1%}", "Recall": "{:.1%}",
                        "F1-score": "{:.1%}", "False-positive rate": "{:.1%}"
                    }),
                    use_container_width=True, hide_index=True
                )
                fig_fault = px.bar(
                    fault_type_metrics, x="fault_type", y="f1_score", color="detector",
                    barmode="group", title="F1-score by synthetic fault type"
                )
                fig_fault.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", yaxis_tickformat=".0%"
                )
                st.plotly_chart(fig_fault, use_container_width=True)

            threshold_rows = pd.DataFrame(benchmark_metadata.get("threshold_sweep", []))
            if not threshold_rows.empty:
                st.markdown("##### Threshold sensitivity (labelled-set diagnostic)")
                fig_threshold = px.line(
                    threshold_rows, x="recall", y="precision", color="detector",
                    hover_data=["threshold", "f1_score"],
                    title="Precision–recall trade-off across score thresholds"
                )
                prevalence = float(benchmark_metadata.get("positive_prevalence", 0.0))
                fig_threshold.add_hline(
                    y=prevalence, line_dash="dash", line_color="#f59e0b",
                    annotation_text=f"Random-ranking baseline ({prevalence:.1%} prevalence)",
                    annotation_position="bottom right"
                )
                fig_threshold.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", xaxis_tickformat=".0%",
                    yaxis_tickformat=".0%"
                )
                st.plotly_chart(fig_threshold, use_container_width=True)

                best_rows = benchmark_metadata.get("best_thresholds", {})
                if best_rows:
                    best_table = pd.DataFrame([
                        {"Detector": detector, **values,
                         "average_precision": benchmark_metadata.get("average_precision", {}).get(detector)}
                        for detector, values in best_rows.items()
                    ]).rename(columns={
                        "threshold": "Diagnostic threshold", "precision": "Precision",
                        "recall": "Recall", "f1_score": "Best F1-score",
                        "average_precision": "Average precision"
                    })
                    st.markdown("##### Best labelled-set threshold (diagnostic only)")
                    # Keep the diagnostic table robust to missing or non-numeric
                    # values from older cached benchmark results. Styler formatters
                    # can raise when a cached column contains an unexpected value.
                    numeric_columns = [
                        "Diagnostic threshold", "Precision", "Recall",
                        "Best F1-score", "Average precision"
                    ]
                    for column in numeric_columns:
                        if column in best_table.columns:
                            best_table[column] = pd.to_numeric(best_table[column], errors="coerce")
                    st.dataframe(
                        best_table, use_container_width=True, hide_index=True
                    )
                st.caption(benchmark_metadata.get("threshold_warning", ""))

            benchmark_rows = st.session_state.fault_benchmark_rows
            st.download_button(
                "Download labelled fault-benchmark results",
                benchmark_rows.to_csv(index=False),
                "aerosense_fault_injection_benchmark.csv",
                "text/csv"
            )

        # Fleet-level summary and optional RUL context for the final observation of each engine.
        fleet = anomalies.groupby("engine_id").agg(
            observations=("cycle", "size"),
            flagged_observations=("anomaly", "sum"),
            mean_anomaly_score=("anomaly_score", "mean"),
            max_anomaly_score=("anomaly_score", "max")
        ).reset_index()
        fleet["flagged_rate"] = fleet["flagged_observations"] / fleet["observations"]
        first_flags = flagged.groupby("engine_id")["cycle"].min().rename("first_flagged_cycle")
        fleet = fleet.merge(first_flags, on="engine_id", how="left")
        fleet = fleet.sort_values(["flagged_observations", "max_anomaly_score"], ascending=False)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flagged observations", f"{count:,}")
        c2.metric("Flagged proportion", f"{count / max(total_rows, 1):.1%}")
        c3.metric("Engines with flags", f"{flagged.engine_id.nunique():,}")
        c4.metric("Highest anomaly score", f"{anomalies.anomaly_score.max():.3f}")

        st.markdown("#### Severity distribution")
        severity_counts = flagged["severity"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        sev_cols = st.columns(3)
        for col, label in zip(sev_cols, ["High", "Medium", "Low"]):
            col.metric(f"{label} relative severity", f"{int(severity_counts[label]):,}")

        st.caption("Severity is ranked relative to this dataset's anomaly-score distribution (98th/99th percentiles). It is not a calibrated probability or maintenance fault grade.")

        st.markdown("#### Fleet-wide anomaly ranking")
        fleet_columns = ["engine_id", "flagged_observations", "flagged_rate", "first_flagged_cycle", "max_anomaly_score", "mean_anomaly_score"]
        st.dataframe(
            fleet[fleet_columns].rename(columns={
                "engine_id": "Engine", "flagged_observations": "Flagged cycles",
                "flagged_rate": "Flagged rate", "first_flagged_cycle": "First flagged cycle",
                "max_anomaly_score": "Maximum score", "mean_anomaly_score": "Mean score"
            }).style.format({"Flagged rate": "{:.1%}", "Maximum score": "{:.4f}", "Mean score": "{:.4f}"}),
            use_container_width=True, hide_index=True
        )
        st.download_button(
            "Download fleet anomaly ranking",
            fleet.to_csv(index=False),
            "aerosense_fleet_anomaly_ranking.csv",
            "text/csv"
        )

        st.markdown("#### Most anomalous observations")
        display_cols = ["engine_id", "cycle", "operating_regime", "anomaly_score", "severity", "score_percentile"] + SENSOR_COLUMNS
        st.dataframe(
            flagged.sort_values("anomaly_score", ascending=False)[display_cols].head(100),
            use_container_width=True, hide_index=True
        )

        # Robust-deviation profile: diagnostic indicator, not causal feature attribution.
        st.markdown("#### Sensor-level investigation")
        anomaly_feature_cols = st.session_state.get("anomaly_features", [])
        flagged_features = flagged[["engine_id", "cycle"]].merge(
            featured[["engine_id", "cycle"] + anomaly_feature_cols],
            on=["engine_id", "cycle"], how="left"
        )
        sensor_scores = {}
        for sensor in SENSOR_COLUMNS:
            related = [c for c in anomaly_feature_cols if c.startswith(sensor + "_")]
            if not related:
                continue
            deviations = []
            for feature in related:
                values = featured[feature].replace([np.inf, -np.inf], np.nan)
                median = values.median()
                spread = values.quantile(0.75) - values.quantile(0.25)
                scale = spread / 1.349 if pd.notna(spread) and spread > 1e-9 else values.std()
                if pd.isna(scale) or scale <= 1e-9:
                    continue
                # Avoid huge ratios for near-constant engineered features and cap
                # individual contributions so one feature cannot swamp the chart.
                scale_floor = max(abs(float(median)) * 0.01, 1e-6)
                safe_scale = max(float(scale), scale_floor)
                deviations.append(((flagged_features[feature] - median).abs() / safe_scale).clip(upper=10))
            if deviations:
                sensor_scores[sensor] = pd.concat(deviations, axis=1).mean(axis=1).mean()
        if sensor_scores:
            sensor_rank = pd.DataFrame(
                [{"sensor": key, "mean_robust_deviation": value} for key, value in sensor_scores.items()]
            ).sort_values("mean_robust_deviation", ascending=False).head(10)
            fig_sensor = px.bar(
                sensor_rank.sort_values("mean_robust_deviation"),
                x="mean_robust_deviation", y="sensor", orientation="h",
                title="Sensors with largest robust deviations among flagged rows"
            )
            fig_sensor.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sensor, use_container_width=True)
            st.caption("This ranks unusual sensor behaviour using robust deviations in rolling mean, rolling standard deviation and cycle-to-cycle change. It is an investigation aid, not proof that a sensor caused the anomaly.")
        else:
            st.info("No usable sensor feature deviations were available for this dataset.")

        st.markdown("#### Anomaly timeline")
        engine_ids = sorted(anomalies["engine_id"].dropna().unique().tolist())
        if engine_ids:
            selected_engine = st.selectbox(
                "Engine to inspect",
                engine_ids,
                key="anomaly_engine_select",
                help="Choose one engine to inspect its anomaly scores across operating cycles."
            )
            engine_anomalies = anomalies[anomalies["engine_id"] == selected_engine].sort_values("cycle")
            engine_flags = engine_anomalies[engine_anomalies["anomaly"]]
            t1, t2, t3 = st.columns(3)
            t1.metric("Flagged cycles", f"{len(engine_flags):,}")
            t2.metric("First flagged cycle", str(int(engine_flags.cycle.min())) if not engine_flags.empty else "None")
            t3.metric("Latest flagged cycle", str(int(engine_flags.cycle.max())) if not engine_flags.empty else "None")
            fig = px.scatter(
                engine_anomalies, x="cycle", y="anomaly_score", color="anomaly",
                color_discrete_map={True: "#ef4444", False: "#38bdf8"},
                hover_data=["engine_id", "cycle", "anomaly_score"],
                title=f"Anomaly scores · Engine {selected_engine}"
            )
            fig.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Operating cycle",
                yaxis_title="Isolation Forest anomaly score", legend_title="Flagged outlier"
            )
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Condition-aware Isolation Forest compares sensor behaviour within similar operating-setting regimes. Scores and flags are exploratory, not calibrated failure probabilities or maintenance instructions.")
        return

    if page == "Explainability":
        # Global feature importance is available for either source; local SHAP needs uploaded sensor rows.
        if selected_source == "Preloaded demo":
            st.info("The bundled demo contains final-cycle predictions only. Upload raw telemetry for engine-specific SHAP explanations.")
            model = artifact["model"]
            feature_cols = artifact["feature_cols"]
            if hasattr(model, "feature_importances_"):
                imp = pd.DataFrame({"feature": feature_cols, "importance": model.feature_importances_})
                imp = imp.sort_values("importance", ascending=False).head(20)
                fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                             title="Top XGBoost feature importance")
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
        else:
            show_model_explanation(artifact)
        return

    if page == "Prediction History":
        st.subheader("Prediction history")
        history = load_history(500)
        if history.empty: st.info("No live replay or API prediction snapshots have been saved yet.")
        else:
            st.dataframe(history, use_container_width=True, hide_index=True)
            fig = px.line(history, x="created_at", y="predicted_rul", color="engine_id",
                          title="Recorded RUL prediction history")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download history CSV", history.to_csv(index=False), "aerosense_history.csv", "text/csv")
        return

    if page == "Alerts":
        st.subheader("Maintenance alert history")
        alerts = load_alerts(300)
        if alerts.empty: st.success("No warning/critical snapshots recorded yet.")
        else: st.dataframe(alerts, use_container_width=True, hide_index=True)
        st.caption("Alert bands are illustrative thresholds (Critical ≤20 cycles; Warning ≤50 cycles), not approved maintenance limits.")
        return

    report = load_report()
    if page == "Model Performance":
        st.subheader("Model Performance")
        metrics = report.get("validation_metrics", [])
        if metrics:
            df = pd.DataFrame(metrics)
            st.dataframe(df, use_container_width=True, hide_index=True)
            fig = px.bar(df, x="Model", y="MAE", color="Model", title="Validation MAE comparison")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        else: st.warning("training_report.json is missing validation_metrics.")
        st.caption("Validation performance is dataset-specific and does not establish operational aircraft performance.")
        return

    if selected_source == "Uploaded dataset":
        predictions = st.session_state.predictions
        if predictions is None:
            st.warning("No uploaded predictions are available. Upload telemetry or switch to the preloaded demo.")
            return
        active_dataset_name = st.session_state.source_name
    else:
        if not SAMPLE_PREDICTIONS_PATH.exists():
            st.error("The bundled demonstration prediction file is missing: fd004_test_predictions.csv")
            return
        demo = pd.read_csv(SAMPLE_PREDICTIONS_PATH)
        if "last_cycle" not in demo and "cycle" in demo:
            demo = demo.rename(columns={"cycle": "last_cycle"})
        predictions = demo
        active_dataset_name = "Bundled FD004 test predictions"
    predictions = add_health(predictions)
    if page == "Fleet Overview":
        st.subheader("Fleet Overview")
        st.caption(f"Current source: {active_dataset_name}")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Engines monitored", f"{len(predictions):,}")
        c2.metric("Average predicted RUL", f"{predictions.predicted_RUL.mean():.1f} cycles")
        c3.metric("Critical engines", int((predictions.health_status=="Critical").sum()))
        c4.metric("Warning engines", int((predictions.health_status=="Warning").sum()))
        l,r = st.columns(2)
        with l:
            counts = predictions.health_status.value_counts().reindex(["Healthy","Warning","Critical"],fill_value=0).rename_axis("Status").reset_index(name="Engines")
            fig=px.pie(counts,names="Status",values="Engines",hole=.6,color="Status",
                       color_discrete_map={"Healthy":"#20b486","Warning":"#e9a23b","Critical":"#e45b65"})
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig,use_container_width=True)
        with r:
            fig=px.histogram(predictions,x="predicted_RUL",nbins=24,title="Predicted RUL distribution")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig,use_container_width=True)
        st.subheader("Engines requiring attention")
        st.dataframe(predictions[predictions.health_status!="Healthy"].sort_values("predicted_RUL"),
                     use_container_width=True,hide_index=True)
    elif page == "Engine Diagnostics":
        st.subheader("Engine Diagnostics")
        if active_featured is None:
            st.info("Cycle-by-cycle diagnostics require uploaded raw telemetry. The preloaded demo contains final-cycle predictions only.")
        else:
            engine=int(st.selectbox("Engine",sorted(predictions.engine_id.unique())))
            row=predictions[predictions.engine_id==engine].iloc[0]
            a,b,c=st.columns(3); a.metric("Predicted RUL",f"{row.predicted_RUL:.1f}"); b.metric("Last cycle",int(row.last_cycle)); c.metric("Health",row.health_status)
            sensor=st.selectbox("Sensor",SENSOR_COLUMNS)
            data=active_featured.query("engine_id == @engine").sort_values("cycle")
            fig=px.line(data,x="cycle",y=sensor,title=f"{sensor} · Engine {engine}")
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig,use_container_width=True)
    elif page == "Sensor Monitoring":
        st.subheader("Sensor Monitoring")
        if active_featured is None:
            st.info("Sensor trends require uploaded raw telemetry. The preloaded demo contains final-cycle predictions only.")
        else:
            data=active_featured
            engine=int(st.selectbox("Engine",sorted(data.engine_id.unique())))
            sensor=st.selectbox("Sensor",SENSOR_COLUMNS)
            ed=data[data.engine_id==engine].sort_values("cycle")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=ed.cycle,y=ed[sensor],name="Observed"))
            fig.add_trace(go.Scatter(x=ed.cycle,y=ed[f"{sensor}_roll_mean"],name="5-cycle rolling mean"))
            fig.update_layout(template="plotly_dark",title=f"{sensor} · Engine {engine}")
            st.plotly_chart(fig,use_container_width=True)
    st.download_button("Export current fleet predictions", predictions.to_csv(index=False),
                       "fleet_rul_predictions.csv","text/csv")

if __name__ == "__main__":
    main()
