# BIHORVA — Intelligent Industrial Operations & Predictive Maintenance Platform

**Founder:** Bihar Gourav  
**Domain:** Data Science, Predictive Maintenance, Anomaly Detection & Explainable AI (XAI)

---

## Project Objective

**BIHORVA** is an intelligent industrial predictive maintenance platform designed to:
1. Analyse industrial machine sensor telemetry data.
2. Predict potential machine failures using supervised machine learning (**XGBoost** & **Scikit-learn**).
3. Detect abnormal operating patterns using unsupervised anomaly detection (**Isolation Forest**).
4. Explain model predictions transparently using **SHAP** (SHapley Additive exPlanations).
5. Present machine health, predictions, and anomalies through an interactive **Streamlit** + **Plotly** dashboard backed by **SQLite**.

---

## Technology Stack

* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning & Anomaly Detection:** Scikit-learn, XGBoost
* **Explainable AI:** SHAP
* **Visualization & Web App:** Streamlit, Plotly
* **Database:** SQLite
* **Configuration & Serialization:** PyYAML, Joblib

---

## Project Structure

```text
BIHORVA/
├── .gitignore
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── database/
├── notebooks/
│   ├── 01_eda_sensor_analysis.ipynb
│   ├── 02_feature_engineering_experiments.ipynb
│   └── 03_model_and_shap_prototyping.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   ├── features/
│   ├── models/
│   └── utils/
├── models/
├── app/
│   ├── app.py
│   ├── pages/
│   └── components/
├── scripts/
├── reports/
│   ├── figures/
│   └── evaluation/
├── docs/
└── tests/
```

---

## Important Modeling Guardrails

* **Raw vs. Processed Separation:** Original datasets in `data/raw/` are never modified directly. Transformed datasets are saved separately in `data/processed/`.
* **Data Leakage Prevention:** When predicting `Machine failure`, failure subtype columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are **strictly excluded** from input features, as they directly encode the failure outcome.

---

## Planned Workflow

1. **Setup Environment:** Install dependencies from `requirements.txt` inside a virtual environment.
2. **Download Dataset:** Run `scripts/download_dataset.py` to populate `data/raw/`.
3. **Explore & Prototype:** Analyse sensor patterns in `notebooks/`.
4. **Train Models:** Run `scripts/train_models.py` to build features, train XGBoost + Isolation Forest, and store artifacts in `models/`.
5. **Generate Reports:** Run `scripts/generate_report.py` to save figures and evaluation metrics in `reports/`.
6. **Launch Dashboard:** Run `streamlit run app/app.py` to open the BIHORVA monitoring interface.
