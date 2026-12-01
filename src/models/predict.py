
"""Reusable machine-health prediction interface for BIHORVA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.build_features import (
    REQUIRED_SENSOR_COLUMNS,
    build_features,
)


def load_prediction_artifacts(
    models_dir: str | Path = "models",
) -> dict[str, Any]:
    """Load the selected failure and anomaly detection models."""

    models_path = Path(models_dir)

    failure_model_path = models_path / "best_failure_model.joblib"
    anomaly_model_path = models_path / "isolation_forest_model.joblib"

    failure_metadata_path = models_path / "failure_model_metadata.json"
    anomaly_metadata_path = models_path / "anomaly_model_metadata.json"

    required_files = [
        failure_model_path,
        anomaly_model_path,
        failure_metadata_path,
        anomaly_metadata_path,
    ]

    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required prediction artifact(s) missing: "
            + ", ".join(missing)
        )

    failure_metadata = json.loads(
        failure_metadata_path.read_text(encoding="utf-8")
    )
    anomaly_metadata = json.loads(
        anomaly_metadata_path.read_text(encoding="utf-8")
    )

    failure_features = failure_metadata.get("features", [])
    anomaly_features = anomaly_metadata.get("features", [])

    if not failure_features or not anomaly_features:
        raise ValueError("Model metadata does not contain feature lists.")

    if failure_features != anomaly_features:
        raise ValueError(
            "Failure and anomaly models expect different feature lists."
        )

    failure_threshold = float(
        failure_metadata["validation_best_f1_threshold"]
    )

    if not 0.0 <= failure_threshold <= 1.0:
        raise ValueError("Failure prediction threshold must be between 0 and 1.")

    return {
        "failure_model": joblib.load(failure_model_path),
        "anomaly_model": joblib.load(anomaly_model_path),
        "failure_metadata": failure_metadata,
        "anomaly_metadata": anomaly_metadata,
        "features": failure_features,
        "failure_threshold": failure_threshold,
    }


def predict_machine_health(
    sensor_data: pd.DataFrame,
    models_dir: str | Path = "models",
) -> pd.DataFrame:
    """Generate independent failure and anomaly predictions.

    Input:
        DataFrame containing the five raw operational sensor columns.

    Output:
        A DataFrame containing failure probability, failure prediction,
        anomaly score, and anomaly flag.

    An anomaly is an unusual operating pattern, not a confirmed failure.
    """

    if not isinstance(sensor_data, pd.DataFrame):
        raise TypeError("sensor_data must be a pandas DataFrame.")

    if sensor_data.empty:
        raise ValueError("sensor_data cannot be empty.")

    missing = [
        column
        for column in REQUIRED_SENSOR_COLUMNS
        if column not in sensor_data.columns
    ]
    if missing:
        raise ValueError(
            "Missing required sensor column(s): " + ", ".join(missing)
        )

    # Build all four engineered features from raw sensor measurements.
    engineered_data = build_features(sensor_data)

    artifacts = load_prediction_artifacts(models_dir)

    feature_columns = artifacts["features"]
    missing_features = [
        column
        for column in feature_columns
        if column not in engineered_data.columns
    ]
    if missing_features:
        raise ValueError(
            "Required model feature(s) missing: "
            + ", ".join(missing_features)
        )

    X = engineered_data.loc[:, feature_columns].copy()

    # Failure prediction: supervised Random Forest probability.
    failure_probabilities = artifacts["failure_model"].predict_proba(X)[:, 1]

    failure_threshold = artifacts["failure_threshold"]
    failure_predictions = (
        failure_probabilities >= failure_threshold
    ).astype(int)

    # Anomaly detection: higher score means more unusual.
    anomaly_model = artifacts["anomaly_model"]
    anomaly_scores = -anomaly_model.decision_function(X)
    anomaly_predictions = (
        anomaly_model.predict(X) == -1
    ).astype(int)

    results = pd.DataFrame(
        {
            "failure_probability": failure_probabilities,
            "failure_threshold": failure_threshold,
            "failure_prediction": failure_predictions,
            "failure_status": np.where(
                failure_predictions == 1,
                "Failure Risk Detected",
                "No Failure Risk Detected",
            ),
            "anomaly_score": anomaly_scores,
            "anomaly_prediction": anomaly_predictions,
            "anomaly_status": np.where(
                anomaly_predictions == 1,
                "Unusual Operating Pattern",
                "Normal Operating Pattern",
            ),
        },
        index=sensor_data.index,
    )

    return results
