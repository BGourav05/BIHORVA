
"""Isolation Forest anomaly detection for BIHORVA."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.train_failure_model import (
    EXPERIMENT_A_NAME,
    EXPERIMENT_B_NAME,
    select_experiment_features,
    split_dataset_stratified,
    validate_target_series,
)


def run_anomaly_experiments(
    df: pd.DataFrame,
    models_dir: str | Path = "models",
    evaluation_dir: str | Path = "reports/evaluation",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """Train Isolation Forest on normal training observations only."""

    y = validate_target_series(df)

    base_features = select_experiment_features(
        df, EXPERIMENT_A_NAME
    )
    split = split_dataset_stratified(
        base_features,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    train_idx = split.X_train.index
    test_idx = split.X_test.index

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    models_path = Path(models_dir)
    evaluation_path = Path(evaluation_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    evaluation_path.mkdir(parents=True, exist_ok=True)

    results = {}
    comparison_rows = []

    for experiment in (
        EXPERIMENT_A_NAME,
        EXPERIMENT_B_NAME,
    ):
        features = select_experiment_features(df, experiment)

        X_train = features.loc[train_idx]
        X_test = features.loc[test_idx]

        # Only normal observations are used for fitting.
        X_normal = X_train.loc[y_train == 0]

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=200,
                        contamination="auto",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        pipeline.fit(X_normal)

        # Isolation Forest: -1 = anomaly, +1 = normal.
        raw_predictions = pipeline.predict(X_test)
        anomaly_predictions = (
            raw_predictions == -1
        ).astype(int)

        # Higher score indicates more anomalous.
        anomaly_scores = -pipeline.decision_function(X_test)

        cm = confusion_matrix(
            y_test,
            anomaly_predictions,
            labels=[0, 1],
        )
        tn, fp, fn, tp = map(int, cm.ravel())

        failure_detection_rate = (
            tp / (tp + fn) if (tp + fn) else 0.0
        )
        false_alarm_rate = (
            fp / (fp + tn) if (fp + tn) else 0.0
        )

        metrics = {
            "experiment": experiment,
            "num_features": len(features.columns),
            "features": list(features.columns),
            "normal_training_records": int(len(X_normal)),
            "test_records": int(len(X_test)),
            "failure_detection_rate": failure_detection_rate,
            "false_alarm_rate": false_alarm_rate,
            "precision": (
                tp / (tp + fp) if (tp + fp) else 0.0
            ),
            "pr_auc": float(
                average_precision_score(
                    y_test, anomaly_scores
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_test, anomaly_scores)
            ),
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            },
        }

        prefix = (
            "exp_a"
            if experiment == EXPERIMENT_A_NAME
            else "exp_b"
        )

        model_path = (
            models_path / f"{prefix}_isolation_forest.joblib"
        )
        joblib.dump(pipeline, model_path)

        metrics["model_path"] = str(model_path)

        results[experiment] = metrics
        comparison_rows.append(
            {
                key: value
                for key, value in metrics.items()
                if key not in ("features", "confusion_matrix")
            }
        )

    # Model selection based on the training configuration,
    # not on held-out test metrics.
    # Experiment B is the predefined deployment candidate.
    selected_experiment = EXPERIMENT_B_NAME
    selected_model = results[selected_experiment]

    selected_pipeline = joblib.load(
        selected_model["model_path"]
    )

    best_model_path = (
        models_path / "isolation_forest_model.joblib"
    )
    joblib.dump(selected_pipeline, best_model_path)

    metadata = {
        "model_type": "IsolationForest",
        "selected_experiment": selected_experiment,
        "selection_rule": (
            "Experiment B selected a priori; "
            "test metrics not used for selection."
        ),
        "features": selected_model["features"],
        "training_population": "Normal training observations only",
        "contamination": "auto",
        "random_state": random_state,
        "score_convention": (
            "Higher negative decision_function = more anomalous"
        ),
        "anomaly_label": (
            "Anomaly flag is not a confirmed machine failure"
        ),
        "model_path": str(best_model_path),
    }

    metadata_path = (
        models_path / "anomaly_model_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    comparison_path = (
        evaluation_path / "anomaly_model_comparison.csv"
    )
    pd.DataFrame(comparison_rows).to_csv(
        comparison_path, index=False
    )

    report_path = (
        evaluation_path / "anomaly_model_experiments.json"
    )
    report = {
        "split_summary": {
            "train_records": int(len(y_train)),
            "test_records": int(len(y_test)),
            "train_normal_records": int(
                (y_train == 0).sum()
            ),
            "train_failure_records": int(
                (y_train == 1).sum()
            ),
            "test_failure_records": int(
                (y_test == 1).sum()
            ),
        },
        "experiments": results,
        "selected_model": metadata,
    }
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    return report
