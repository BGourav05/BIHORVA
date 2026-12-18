"""Supervised machine-learning pipeline for Machine failure prediction in BIHORVA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.build_features import (
    MODEL_FEATURE_COLUMNS,
    REQUIRED_SENSOR_COLUMNS,
)

TARGET_COLUMN: str = "Machine failure"

EXPERIMENT_A_NAME: str = "experiment_a_raw_sensors"
EXPERIMENT_B_NAME: str = "experiment_b_engineered_features"

EXPERIMENT_A_FEATURES: tuple[str, ...] = REQUIRED_SENSOR_COLUMNS
EXPERIMENT_B_FEATURES: tuple[str, ...] = MODEL_FEATURE_COLUMNS

FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "UDI",
    "Product ID",
    "Type",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    TARGET_COLUMN,
)

EXPERIMENT_FEATURE_MAP: dict[str, tuple[str, ...]] = {
    EXPERIMENT_A_NAME: EXPERIMENT_A_FEATURES,
    EXPERIMENT_B_NAME: EXPERIMENT_B_FEATURES,
}

DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
)


@dataclass(frozen=True)
class DatasetSplit:
    """Container for stratified train/test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


class ColumnNameSanitizer(BaseEstimator, TransformerMixin):
    """Sanitize feature names for XGBoost without altering or scaling any values."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnNameSanitizer":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            return X
        renamed = X.copy()
        renamed.columns = [
            str(col).replace("[", "(").replace("]", ")").replace("<", "_")
            for col in renamed.columns
        ]
        return renamed


def validate_target_series(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.Series:
    """Validate that the binary target column exists, has no nulls, and has both classes."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Cannot train models on an empty DataFrame.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from DataFrame.")

    y = df[target_col]
    if y.isna().any():
        raise ValueError(
            f"Target column '{target_col}' contains {int(y.isna().sum())} missing value(s)."
        )
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        raise ValueError(
            f"Target column '{target_col}' must be numeric binary (0 and 1)."
        )

    unique_vals = set(y.unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Target column '{target_col}' must contain only 0 and 1. Found: {sorted(unique_vals)}"
        )
    if len(unique_vals) < 2:
        raise ValueError(
            f"Target column '{target_col}' must contain both classes (0 and 1) for training."
        )
    return y.astype(int).copy()


def select_experiment_features(df: pd.DataFrame, experiment_name: str) -> pd.DataFrame:
    """Select strictly allowed feature columns for Experiment A or Experiment B.

    Explicitly prevents identifiers (``UDI``, ``Product ID``, ``Type``), failure
    subtype columns (``TWF``, ``HDF``, ``PWF``, ``OSF``, ``RNF``), and the target
    (``Machine failure``) from entering feature matrices.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")
    if experiment_name not in EXPERIMENT_FEATURE_MAP:
        raise ValueError(
            f"Unknown experiment '{experiment_name}'. Expected one of: {list(EXPERIMENT_FEATURE_MAP)}"
        )

    feature_cols = EXPERIMENT_FEATURE_MAP[experiment_name]
    overlap = set(feature_cols).intersection(FORBIDDEN_COLUMNS)
    if overlap:
        raise RuntimeError(f"Leakage guardrail violation: forbidden columns {sorted(overlap)}")

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required feature(s) for '{experiment_name}': "
            + ", ".join(missing)
        )

    selected = df[list(feature_cols)].copy()
    for col in selected.columns:
        series = selected[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Feature column '{col}' must be numeric (found {series.dtype}).")
        if series.isna().any():
            raise ValueError(f"Feature column '{col}' contains missing values.")
        if np.isinf(series.to_numpy(dtype=float)).any():
            raise ValueError(f"Feature column '{col}' contains infinite values.")

    return selected


def split_dataset_stratified(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> DatasetSplit:
    """Perform a stratified train/test split without modifying class balance."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DatasetSplit(
        X_train=X_train.copy(),
        X_test=X_test.copy(),
        y_train=y_train.copy(),
        y_test=y_test.copy(),
    )


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Compute positive-class imbalance weight strictly from training labels."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    if pos_count == 0 or neg_count == 0:
        raise ValueError("Training target must contain both negative (0) and positive (1) samples.")
    return float(neg_count / pos_count)


def build_model_registry(
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """Build fresh candidate estimators configured for imbalanced failure prediction.

    - Logistic Regression uses a Scikit-learn Pipeline with StandardScaler and
      ``class_weight='balanced'``.
    - Random Forest uses ``class_weight='balanced'`` without feature scaling.
    - XGBoost uses training-derived ``scale_pos_weight`` without feature scaling.
    """
    scale_pos_weight = compute_scale_pos_weight(y_train)

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": Pipeline(
            steps=[
                ("sanitize_names", ColumnNameSanitizer()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_single_model(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Any:
    """Clone and fit an estimator strictly on training data."""
    fitted_model = clone(estimator)
    fitted_model.fit(X_train, y_train)
    return fitted_model


def evaluate_binary_classifier(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute imbalanced binary classification metrics focusing on failure class 1."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_dict = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=["no_failure_0", "failure_1"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=["no_failure_0", "failure_1"],
        zero_division=0,
    )

    precision_minority = float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    recall_minority = float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    f1_minority = float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))

    return {
        "threshold": float(threshold),
        "minority_class": {
            "precision": precision_minority,
            "recall": recall_minority,
            "f1_score": f1_minority,
            "support": int((y_true_arr == 1).sum()),
        },
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def analyze_thresholds_on_training_cv(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate decision thresholds strictly on training data via Stratified K-Fold CV.

    The held-out test set is never touched during threshold evaluation or selection.
    """
    min_class_count = int(y_train.value_counts().min())
    effective_splits = min(n_splits, min_class_count)
    if effective_splits < 2:
        raise ValueError(
            "Need at least 2 samples in the minority training class for CV threshold analysis."
        )

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        clone(estimator),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        metrics = evaluate_binary_classifier(y_train, oof_probs, threshold=float(thr))
        cm = metrics["confusion_matrix"]
        rows.append(
            {
                "threshold": float(thr),
                "precision": metrics["minority_class"]["precision"],
                "recall": metrics["minority_class"]["recall"],
                "f1_score": metrics["minority_class"]["f1_score"],
                "missed_failures_fn": cm["fn"],
                "false_alarms_fp": cm["fp"],
                "true_positives_tp": cm["tp"],
            }
        )

    best_row = max(rows, key=lambda r: (r["f1_score"], r["recall"], r["precision"]))
    return {
        "cv_folds": effective_splits,
        "oof_pr_auc": float(average_precision_score(y_train, oof_probs)),
        "oof_roc_auc": float(roc_auc_score(y_train, oof_probs)),
        "best_f1_threshold": float(best_row["threshold"]),
        "best_f1_validation_metrics": best_row,
        "threshold_table": rows,
    }


def _artifact_filename(experiment_name: str, model_name: str) -> str:
    prefix = "exp_a" if experiment_name == EXPERIMENT_A_NAME else "exp_b"
    suffix = "_pipeline" if model_name == "logistic_regression" else ""
    return f"{prefix}_{model_name}{suffix}.joblib"


def run_failure_experiments(
    df: pd.DataFrame,
    models_dir: Union[str, Path] = "models",
    evaluation_dir: Union[str, Path] = "reports/evaluation",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Experiment A and Experiment B end-to-end, save artifacts and metrics."""
    y = validate_target_series(df)

    # Compute identical stratified train/test row split across both experiments
    base_X = select_experiment_features(df, EXPERIMENT_A_NAME)
    base_split = split_dataset_stratified(
        base_X, y, test_size=test_size, random_state=random_state
    )
    train_idx = base_split.X_train.index
    test_idx = base_split.X_test.index
    y_train = y.loc[train_idx].copy()
    y_test = y.loc[test_idx].copy()

    models_path = Path(models_dir)
    eval_path = Path(evaluation_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    eval_path.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict[str, Any]] = []
    experiments_output: dict[str, Any] = {}
    fitted_artifacts: dict[tuple[str, str], dict[str, Any]] = {}

    for exp_name in (EXPERIMENT_A_NAME, EXPERIMENT_B_NAME):
        X_exp = select_experiment_features(df, exp_name)
        X_train = X_exp.loc[train_idx].copy()
        X_test = X_exp.loc[test_idx].copy()

        registry = build_model_registry(y_train, random_state=random_state)
        exp_results: dict[str, Any] = {
            "features": list(X_exp.columns),
            "num_features": int(X_exp.shape[1]),
            "models": {},
        }

        for model_name, estimator in registry.items():
            threshold_analysis = analyze_thresholds_on_training_cv(
                estimator=estimator,
                X_train=X_train,
                y_train=y_train,
                random_state=random_state,
            )
            fitted_model = train_single_model(estimator, X_train, y_train)
            test_probs = fitted_model.predict_proba(X_test)[:, 1]

            default_test_metrics = evaluate_binary_classifier(
                y_test, test_probs, threshold=0.50
            )
            val_best_thr = threshold_analysis["best_f1_threshold"]
            val_thr_test_metrics = evaluate_binary_classifier(
                y_test, test_probs, threshold=val_best_thr
            )

            artifact_path = models_path / _artifact_filename(exp_name, model_name)
            joblib.dump(fitted_model, artifact_path)

            fitted_artifacts[(exp_name, model_name)] = {
                "model": fitted_model,
                "artifact_path": artifact_path,
                "features": list(X_exp.columns),
                "val_best_threshold": val_best_thr,
            }

            exp_results["models"][model_name] = {
                "artifact_path": str(artifact_path),
                "scale_pos_weight": (
                    compute_scale_pos_weight(y_train)
                    if model_name == "xgboost"
                    else None
                ),
                "test_metrics_default_0_5": default_test_metrics,
                "validation_cv_threshold_analysis": threshold_analysis,
                "test_metrics_at_validation_threshold": val_thr_test_metrics,
            }

            minority = default_test_metrics["minority_class"]
            cm = default_test_metrics["confusion_matrix"]
            comparison_rows.append(
                {
                    "experiment": exp_name,
                    "num_features": int(X_exp.shape[1]),
                    "model": model_name,
                    "pr_auc": default_test_metrics["pr_auc"],
                    "roc_auc": default_test_metrics["roc_auc"],
                    "precision_class_1": minority["precision"],
                    "recall_class_1": minority["recall"],
                    "f1_class_1": minority["f1_score"],
                    "tn": cm["tn"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "tp": cm["tp"],
                    "oof_cv_pr_auc": threshold_analysis["oof_pr_auc"],
                    "val_best_f1_threshold": val_best_thr,
                    "f1_at_val_threshold": val_thr_test_metrics["minority_class"]["f1_score"],
                    "precision_at_val_threshold": val_thr_test_metrics["minority_class"]["precision"],
                    "recall_at_val_threshold": val_thr_test_metrics["minority_class"]["recall"],
                }
            )

        experiments_output[exp_name] = exp_results

    # Select best model strictly from training CV PR-AUC (primary metric), never test metrics!
    best_entry = max(
        comparison_rows,
        key=lambda row: (row["oof_cv_pr_auc"], row["val_best_f1_threshold"]),
    )
    best_key = (best_entry["experiment"], best_entry["model"])
    best_info = fitted_artifacts[best_key]

    best_model_path = models_path / "best_failure_model.joblib"
    joblib.dump(best_info["model"], best_model_path)

    best_model_metadata = {
        "selection_criterion": "Highest 5-fold Stratified CV PR-AUC (Average Precision) on training split only",
        "selected_experiment": best_entry["experiment"],
        "selected_model": best_entry["model"],
        "features": best_info["features"],
        "validation_best_f1_threshold": best_info["val_best_threshold"],
        "oof_cv_pr_auc": best_entry["oof_cv_pr_auc"],
        "test_pr_auc": best_entry["pr_auc"],
        "test_roc_auc": best_entry["roc_auc"],
        "test_f1_default_0_5": best_entry["f1_class_1"],
        "test_f1_at_val_threshold": best_entry["f1_at_val_threshold"],
        "source_artifact_path": str(best_info["artifact_path"]),
        "best_model_path": str(best_model_path),
    }
    metadata_path = models_path / "failure_model_metadata.json"
    metadata_path.write_text(
        json.dumps(best_model_metadata, indent=2) + "\n", encoding="utf-8"
    )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_csv_path = eval_path / "failure_model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    summary_payload: dict[str, Any] = {
        "split_summary": {
            "total_records": int(len(df)),
            "train_records": int(len(y_train)),
            "test_records": int(len(y_test)),
            "train_failure_count": int((y_train == 1).sum()),
            "train_failure_rate": float((y_train == 1).mean()),
            "test_failure_count": int((y_test == 1).sum()),
            "test_failure_rate": float((y_test == 1).mean()),
            "test_size": float(test_size),
            "random_state": int(random_state),
            "excluded_forbidden_columns": list(FORBIDDEN_COLUMNS),
        },
        "best_model": best_model_metadata,
        "experiments": experiments_output,
        "comparison_table_path": str(comparison_csv_path),
    }

    json_report_path = eval_path / "failure_model_experiments.json"
    json_report_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    return summary_payload
