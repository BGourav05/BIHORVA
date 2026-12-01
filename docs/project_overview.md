# BIHORVA — Project Overview

## 1. Project Information

- **Project Name:** BIHORVA
- **Full Title:** Intelligent Industrial Operations & Predictive Maintenance Platform
- **Founder / Developer:** Bihar Gourav
- **Domain:** Industrial AI, Machine Learning, Predictive Maintenance and Explainable AI

## 2. Project Overview

BIHORVA is an AI-powered industrial operations and predictive maintenance platform designed to analyse machine operating parameters, identify abnormal behaviour and estimate potential machine failures.

The platform combines machine learning models with an interactive web application to make industrial sensor data easier to understand for engineers and operators.

The current implementation uses the UCI AI4I 2020 Predictive Maintenance dataset as its experimental data source.

## 3. Project Objectives

- Analyse industrial machine operating parameters.
- Identify patterns associated with machine failures.
- Predict potential machine failures using machine learning.
- Detect unusual operating behaviour using anomaly detection.
- Explain model predictions using Explainable AI techniques.
- Present machine condition and analytical results through a web dashboard.

## 4. System Architecture

BIHORVA uses a three-layer architecture:

1. **Frontend:** Next.js, React, TypeScript and Tailwind CSS.
2. **Backend:** FastAPI and Python, providing API endpoints for data, predictions and model explanations.
3. **Machine Learning Layer:** Scikit-learn, XGBoost and SHAP for predictive modelling, anomaly detection and explainability.

## 5. Main Platform Modules

- **Dashboard:** Dataset and machine-health overview.
- **Machine Health:** Sensor statistics, distributions and operating-parameter analysis.
- **Failure Analysis:** Machine failure prediction and model evaluation.
- **Anomaly Detection:** Identification of unusual machine operating patterns.
- **Explainable AI:** Global and individual prediction explanations.

## 6. Dataset

The project uses the AI4I 2020 Predictive Maintenance dataset.

- Total observations: 10,000
- Normal observations: 9,661
- Failure observations: 339
- Failure rate: 3.39%

The dataset is synthetic benchmark data and is used for experimentation and model evaluation.

## 7. Current Implementation

The platform includes data processing, feature engineering, failure prediction, anomaly detection, model evaluation, explainability and API integration.

The selected failure prediction model is a Random Forest classifier, selected using the highest 5-fold Stratified Cross-Validation PR-AUC among the evaluated candidates.

## 8. Research Scope and Limitations

BIHORVA is an experimental engineering project, not a production-certified industrial safety system.

Its current results are based on a synthetic benchmark dataset. Real-world deployment would require validation using actual industrial telemetry, model calibration, drift monitoring and appropriate human oversight.

## 9. Future Direction

Future development may include real-time sensor integration, industrial IoT connectivity, continuous machine monitoring, predictive maintenance alerts and validation using real industrial datasets.