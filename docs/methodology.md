# BIHORVA — Methodology

## 1. Data Ingestion and Validation

BIHORVA uses the UCI AI4I 2020 Predictive Maintenance dataset containing 10,000 observations.

The dataset is loaded and processed using Pandas and NumPy. Data validation and preprocessing are performed before feature engineering and model training.

## 2. Exploratory Data Analysis

Exploratory analysis examines machine operating parameters, failure distributions and relationships between sensor measurements.

The platform presents descriptive statistics, sensor distributions, healthy-versus-failure comparisons and correlation analysis.

## 3. Feature Engineering

Five primary sensor features are used:

- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Four additional features are engineered:

- `temp_diff`
- `mechanical_power_kw`
- `torque_wear_interaction`
- `wear_per_torque`

The failure prediction model uses nine features in total.

Failure subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and identifier columns are excluded from model inputs to prevent target leakage.

## 4. Dataset Splitting

The dataset is divided using a stratified 80:20 train-test split with `random_state=42`.

- Training observations: 8,000
- Testing observations: 2,000
- Training failure observations: 271
- Testing failure observations: 68

Stratification preserves the approximate failure-class distribution in both subsets.

## 5. Failure Prediction

Multiple candidate machine learning models are evaluated.

The Random Forest classifier is selected based on the highest 5-fold Stratified Cross-Validation PR-AUC on the training data.

The selected model uses a decision threshold of 0.60, determined through validation threshold analysis.

### Selected model evaluation

- Cross-validation PR-AUC: 0.8693
- Test PR-AUC: 0.8416
- Test ROC-AUC: 0.9721
- Test F1-score at threshold 0.60: 0.8438

XGBoost is also evaluated as a comparative experiment. Its test performance is reported separately; the final model selection follows the training cross-validation criterion rather than selecting a model solely by held-out test performance.

## 6. Anomaly Detection

Isolation Forest is used to identify unusual machine operating patterns.

The model is trained using normal observations from the training dataset.

Experiment B incorporates engineered features.

A higher negative `decision_function` score indicates more anomalous behaviour under the project's scoring convention.

An anomaly flag indicates unusual operating behaviour; it does not independently confirm machine failure.

## 7. Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret model behaviour.

The explainability module provides:

- Global feature importance.
- Feature contribution analysis.
- Individual prediction explanations.

These explanations help users understand which operating parameters influence model predictions.

## 8. Backend API

FastAPI exposes endpoints for dataset summaries, monitoring, model status, anomaly analysis, failure prediction and explainability.

The frontend communicates with the backend through HTTP API requests.

## 9. Frontend and Visualization

The user interface is developed using Next.js, React, TypeScript and Tailwind CSS.

The platform includes dashboard, machine-health, failure-analysis, anomaly-detection and explainable-AI modules.

## 10. Experimental Limitations

The AI4I 2020 dataset is synthetic benchmark data rather than continuous real-world machine telemetry.

The current experiments do not establish production-level predictive reliability. Real industrial deployment would require actual sensor data, external validation, calibration, drift monitoring and human oversight.