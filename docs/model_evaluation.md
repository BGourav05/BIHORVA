# BIHORVA — Model Evaluation

Results are from the UCI AI4I 2020 dataset using a stratified 80/20 split (8,000 training records, 2,000 held-out test records; random state 42). The positive class is machine failure.

## Failure prediction

Candidate model selection is based on 5-fold Stratified CV PR-AUC (Average Precision) on the training split only. Experiment B uses the five sensor features plus four engineered features.

| Experiment B model | Training CV PR-AUC | Held-out test PR-AUC | Held-out test ROC-AUC |
|---|---:|---:|---:|
| Random Forest (selected) | **0.8693** | 0.8416 | 0.9721 |
| XGBoost | 0.8258 | **0.8805** | **0.9870** |
| Logistic Regression | 0.4438 | 0.4487 | 0.9376 |

Random Forest is selected because it has the highest training-only CV PR-AUC. XGBoost achieved a higher held-out test PR-AUC, but that test result is not the model-selection criterion. The Random Forest validation threshold is 0.60; its test F1 is 0.8421 at 0.50 and 0.8438 at 0.60.

## Anomaly detection

The selected Isolation Forest is Experiment B and is fitted using normal training observations only. On the held-out test set it achieved a 0.8235 failure-detection rate, 0.2443 false-alarm rate, PR-AUC 0.2630, and ROC-AUC 0.8854. An anomaly flag indicates an unusual sensor pattern and is not a confirmed machine failure.

## Artifacts

Training writes model files and metadata under `models/` and comparison tables and evaluation JSON under `reports/evaluation/`. Plots in `reports/figures/` are separate generated assets. These files are local/generated artifacts and may not be present in a fresh checkout.
