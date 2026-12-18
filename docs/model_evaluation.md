# BIHORVA — Failure Prediction Model Evaluation (Phase 4)

> **Status:** Experimental evaluation on offline historical data (`data/processed/engineered_features.parquet`). Not validated for live production deployment.

---

## 1. Experimental Methodology

### Target & Leakage Guardrails
- **Target Variable:** `Machine failure` (binary: `0` = normal operation, `1` = failure).
- **Strictly Excluded Columns:** Identifiers (`UDI`, `Product ID`, `Type`) and failure-subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are never used as model inputs, preventing target leakage.

### Data Splitting & Imbalance Handling
- **Dataset Size:** `10,000` records (`9,661` non-failure / `339` failures; `3.39%` failure rate, `28.5 : 1` imbalance).
- **Split Strategy:** Stratified `train_test_split` (`test_size = 0.20`, `random_state = 42`), preserving class proportions:
  - **Training Set:** `8,000` records (`271` failures, `3.3875%` failure rate).
  - **Held-Out Test Set:** `2,000` records (`68` failures, `3.40%` failure rate), kept untouched during model selection and threshold analysis.
- **No Pre-Split Oversampling:** No synthetic oversampling (e.g., SMOTE) was applied before splitting. Class imbalance was handled strictly during training via `class_weight="balanced"` (Logistic Regression & Random Forest) and training-derived `scale_pos_weight = 7729 / 271 = 28.5203` (XGBoost).

### Candidate Models & Preprocessing
1. **Logistic Regression:** Scikit-learn `Pipeline` (`StandardScaler` fitted on training data only + `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`).
2. **Random Forest Classifier:** `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)` on unscaled features.
3. **XGBoost Classifier:** Non-scaling `ColumnNameSanitizer` + `XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=28.5203, eval_metric="logloss", random_state=42)` on unscaled features.

### Primary Selection Metric
Because normal operation accounts for `96.61%` of records, overall accuracy is misleading. Model comparison prioritizes **PR-AUC (Average Precision)** alongside minority-class (`Machine failure = 1`) **Precision**, **Recall**, and **F1-score**, using **5-fold Stratified CV on the training split only** for leak-free model selection and threshold analysis.

---

## 2. Feature Comparison (Experiment A vs. Experiment B)

- **Experiment A (`experiment_a_raw_sensors`, 5 features):**
  `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
- **Experiment B (`experiment_b_engineered_features`, 9 features):**
  Experiment A features **plus** `temp_diff`, `mechanical_power_kw`, `torque_wear_interaction`, and `wear_per_torque`.

### Feature Engineering Impact (Test Set at Default Threshold `0.50`)
Adding the four physics-informed features improved **every model** across **PR-AUC**, **ROC-AUC**, and **minority-class F1**:
- **Logistic Regression:** Test PR-AUC rose from `0.4034` to `0.4487` (`+0.0453`), Test ROC-AUC from `0.9080` to `0.9376`, and minority F1 from `0.2415` to `0.2927`.
- **Random Forest:** Test PR-AUC rose from `0.7718` to `0.8416` (`+0.0699`), and minority F1 jumped from `0.7259` to `0.8421` (`+0.1162`).
- **XGBoost:** Test PR-AUC rose from `0.8081` to `0.8805` (`+0.0724`), Test ROC-AUC from `0.9739` to `0.9870`, and minority F1 from `0.6706` to `0.7895` (`+0.1189`).

This confirms Phase 2 EDA findings: industrial failures depend heavily on non-linear interactions (`temp_diff`, mechanical power, and torque-wear overstrain).

---

## 3. Actual Measured Results (All 6 Runs)

### Held-Out Test Set Comparison (Default Threshold = `0.50`, Minority Class = `1`)

| Experiment | Features | Model | Training CV PR-AUC | Test PR-AUC | Test ROC-AUC | Precision (Class 1) | Recall (Class 1) | F1 (Class 1) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Experiment A | 5 | Logistic Regression | 0.4304 | 0.4034 | 0.9080 | 0.1411 | 0.8382 | 0.2415 | `[[1585, 347], [11, 57]]` |
| Experiment A | 5 | Random Forest | 0.7300 | 0.7718 | 0.9678 | 0.7313 | 0.7206 | 0.7259 | `[[1914, 18], [19, 49]]` |
| Experiment A | 5 | XGBoost | 0.7115 | 0.8081 | 0.9739 | 0.5588 | 0.8382 | 0.6706 | `[[1887, 45], [11, 57]]` |
| Experiment B | 9 | Logistic Regression | 0.4438 | 0.4487 | 0.9376 | 0.1754 | 0.8824 | 0.2927 | `[[1650, 282], [8, 60]]` |
| **Experiment B** | **9** | **Random Forest** *(CV-Selected)* | **0.8693** | 0.8416 | 0.9721 | **0.8615** | 0.8235 | **0.8421** | `[[1923, 9], [12, 56]]` |
| Experiment B | 9 | XGBoost | 0.8258 | **0.8805** | **0.9870** | 0.7143 | **0.8824** | 0.7895 | `[[1908, 24], [8, 60]]` |

### Model Selection Summary
- **Selected Model (Strict Training-Only 5-Fold CV PR-AUC Criterion):** **`experiment_b_engineered_features :: random_forest`** (`CV PR-AUC = 0.8693`, `Test PR-AUC = 0.8416`, `Test ROC-AUC = 0.9721`, `Test F1 = 0.8421` at `0.50` and `0.8438` at CV-selected threshold `0.60`). Saved as `models/best_failure_model.joblib`.
- **Strongest Held-Out Ranking & Recall Model:** **`experiment_b_engineered_features :: xgboost`** achieved the highest held-out **Test PR-AUC (`0.8805`)**, **Test ROC-AUC (`0.9870`)**, and **Test Recall (`0.8824`, catching 60/68 failures at `0.50`)**, and reached `Precision = 0.8382, Recall = 0.8382, F1 = 0.8382` (`[[1921, 11], [11, 57]]`) when evaluated at its training-CV threshold `0.70`.
- **Linear Baseline Behavior:** Logistic Regression achieved high recall (`0.8382`–`0.8824`) only at the cost of massive false positives (`347` and `282` false alarms at `0.50`), confirming that decision boundaries in AI4I are strongly non-linear.

---

## 4. Training-Only Threshold Analysis & Operational Trade-Off

Decision thresholds were swept strictly on **5-fold Stratified CV out-of-fold probabilities within the 8,000-row training split** (never on the 2,000-row test set):

### Experiment B — Random Forest (Training 5-Fold CV, `271` total failures)

| Threshold | Precision | Recall | F1-Score | Missed Failures (`FN`) | False Alarms (`FP`) | True Positives (`TP`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.3759 | 0.9225 | 0.5342 | 21 | 415 | 250 |
| 0.30 | 0.6773 | 0.8598 | 0.7577 | 38 | 111 | 233 |
| 0.50 | 0.8450 | 0.8044 | 0.8242 | 53 | 40 | 218 |
| **0.60** | **0.8833** | **0.7823** | **0.8297** | **59** | **28** | **212** |
| 0.70 | 0.9324 | 0.7122 | 0.8075 | 78 | 14 | 193 |
| 0.90 | 0.9744 | 0.4207 | 0.5876 | 157 | 3 | 114 |

### Experiment B — XGBoost (Training 5-Fold CV, `271` total failures)

| Threshold | Precision | Recall | F1-Score | Missed Failures (`FN`) | False Alarms (`FP`) | True Positives (`TP`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.3942 | 0.9077 | 0.5497 | 25 | 378 | 246 |
| 0.30 | 0.6166 | 0.8487 | 0.7143 | 41 | 143 | 230 |
| 0.50 | 0.7353 | 0.8303 | 0.7799 | 46 | 81 | 225 |
| **0.70** | **0.8036** | **0.8155** | **0.8095** | **50** | **54** | **221** |
| 0.90 | 0.8701 | 0.7417 | 0.8008 | 70 | 30 | 201 |

### Trade-Off Between Missed Failures (`FN`) and False Alarms (`FP`)
- **Lower thresholds (`0.10–0.30`):** Minimize missed failures (`FN` drops to `21` for Random Forest and `25` for XGBoost in CV), but trigger hundreds of false alarms (`415` / `378` `FP`), causing technician alert fatigue and unnecessary downtime.
- **Higher thresholds (`0.70–0.90`):** Keep false alarms very low (`3–14` `FP` for Random Forest), but miss many real failures (`78–157` `FN`), risking unexpected catastrophic breakdowns.
- **Balanced CV F1 Thresholds (`0.60` for Random Forest, `0.70` for XGBoost):** Applying these training-CV thresholds to the untouched test set yields:
  - **Random Forest (`thr = 0.60`):** `Precision = 0.9000`, `Recall = 0.7941`, `F1 = 0.8438`, Confusion Matrix `[[1926, 6], [14, 54]]`.
  - **XGBoost (`thr = 0.70`):** `Precision = 0.8382`, `Recall = 0.8382`, `F1 = 0.8382`, Confusion Matrix `[[1921, 11], [11, 57]]`.

---

## 5. Limitations of the Synthetic AI4I 2020 Dataset

1. **Synthetic Generation Rules:** AI4I 2020 is synthetically generated using idealized mathematical thresholds (e.g., heat dissipation, power, overstrain rules). Tree models achieve high PR-AUC partly because they learn clean synthetic decision boundaries; real factory telemetry exhibits sensor drift, calibration bias, missing packets, and unmodeled failure modes.
2. **Lack of True Temporal Ordering:** Although `UDI` indexes rows sequentially, records represent discrete simulated milling cycles rather than continuous high-frequency time series (preventing genuine lag, vibration FFT, or rolling-window degradation modeling).
3. **Small Minority Sample Size:** Only `339` failure instances exist overall (`68` in the test split), meaning a shift of just 2–3 predictions noticeably changes test Recall and Precision.
4. **Excluded Categorical `Type` Variant:** Product quality grade (`L/M/H`) was excluded to keep predictions purely sensor-driven, though tool-wear failure thresholds in AI4I vary slightly by product grade (`L/M/H`).
5. **Not Production-Ready:** Before any industrial deployment, models require real plant telemetry validation, probability calibration checks, drift monitoring, and human-in-the-loop maintenance workflow integration.

---

## 6. Saved Artifacts
- `models/exp_a_logistic_regression_pipeline.joblib`
- `models/exp_a_random_forest.joblib`
- `models/exp_a_xgboost.joblib`
- `models/exp_b_logistic_regression_pipeline.joblib`
- `models/exp_b_random_forest.joblib`
- `models/exp_b_xgboost.joblib`
- `models/best_failure_model.joblib`
- `models/failure_model_metadata.json`
- `reports/evaluation/failure_model_comparison.csv`
- `reports/evaluation/failure_model_experiments.json`
