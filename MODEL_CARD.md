# AeroSense FD004 model card

## Intended use
Educational predictive-maintenance research and portfolio demonstration using
the NASA C-MAPSS FD004 simulated turbofan degradation benchmark. This model is
not intended for operational aircraft maintenance or flight-safety decisions.

## Data and target
- Dataset: NASA C-MAPSS FD004.
- Inputs: three operating settings and 21 sensor channels.
- Engineered inputs: rolling mean, rolling standard deviation and cycle delta.
- Output: estimated remaining useful life (RUL) in simulated engine cycles,
  bounded by the cap stored in the model artifact.

## Evaluation
The dashboard reads reported validation metrics from training_report.json.
These values must be interpreted in light of the training split and pipeline.
Reproduce the training process and use engine-wise holdout evaluation before
making comparative claims. Benchmark metrics do not establish aircraft
operational performance.

## Known limitations
- C-MAPSS is simulated turbofan degradation data, not aircraft avionics data.
- A low RUL estimate is a model output, not a maintenance directive.
- Isolation Forest flags unusual feature patterns, not confirmed physical faults.
- Warning (50 cycles) and critical (20 cycles) bands are illustrative only.
- Local SQLite history is not durable on ephemeral hosted filesystems.
- Feature importance and SHAP values describe model behaviour, not causal
  component-failure mechanisms.
- The LSTM autoencoder experiment is not part of deployed inference.

## Responsible presentation
Describe AeroSense as predictive-maintenance research on NASA C-MAPSS FD004.
Do not claim certified fault diagnosis, real aircraft integration, live avionics
monitoring or production readiness.
