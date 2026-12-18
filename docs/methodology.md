# BIHORVA — Methodology

The implemented workflow uses the UCI AI4I 2020 Predictive Maintenance dataset and separates raw data from generated features and model artifacts.

1. **Load and validate data:** Read `data/raw/ai4i2020.csv` with Pandas and validate required sensor and target columns.
2. **Engineer features:** Keep the five raw sensor values and add `temp_diff`, `mechanical_power_kw`, `torque_wear_interaction`, and `wear_per_torque`. Exclude identifiers, product type, and failure-subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from model inputs.
3. **Predict failures:** Compare Logistic Regression, Random Forest, and XGBoost using a stratified 80/20 train/test split. Select the failure model by 5-fold Stratified CV PR-AUC on the training split only; the selected model is Experiment B Random Forest.
4. **Detect anomalies:** Fit a standardized Isolation Forest on normal training rows. Experiment B is selected a priori; test metrics are reported but are not used for selection.
5. **Explain predictions:** Use SHAP `TreeExplainer` for local feature contributions and expose global Random Forest feature importance.
6. **Serve the application:** A FastAPI backend exposes data, prediction, anomaly, and explanation endpoints to the Next.js frontend. The `app/` Streamlit interface is an earlier UI.

See [model_evaluation.md](model_evaluation.md) for measured evaluation results and [dataset_description.md](dataset_description.md) for dataset notes.
