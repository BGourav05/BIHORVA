
"""Tests for BIHORVA Isolation Forest anomaly detection."""

import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    REQUIRED_SENSOR_COLUMNS,
    build_features,
)
from src.models.train_anomaly_model import (
    EXPERIMENT_A_NAME,
    EXPERIMENT_B_NAME,
    run_anomaly_experiments,
)


@pytest.fixture
def sample_dataset():
    """Create a reproducible synthetic industrial sensor dataset."""

    rng = np.random.default_rng(42)
    n = 200

    df = pd.DataFrame(
        {
            "Air temperature [K]": rng.normal(300, 1, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 5, n),
            "Tool wear [min]": rng.uniform(0, 250, n),
            "Machine failure": np.array([0, 1] * (n // 2)),
        }
    )

    return build_features(df)


def test_anomaly_experiments_create_both_models(
    sample_dataset, tmp_path
):
    models_dir = tmp_path / "models"
    evaluation_dir = tmp_path / "evaluation"

    results = run_anomaly_experiments(
        sample_dataset,
        models_dir=models_dir,
        evaluation_dir=evaluation_dir,
        random_state=42,
    )

    assert EXPERIMENT_A_NAME in results["experiments"]
    assert EXPERIMENT_B_NAME in results["experiments"]

    assert (models_dir / "exp_a_isolation_forest.joblib").exists()
    assert (models_dir / "exp_b_isolation_forest.joblib").exists()
    assert (models_dir / "isolation_forest_model.joblib").exists()


def test_anomaly_training_uses_only_normal_training_records(
    sample_dataset, tmp_path
):
    results = run_anomaly_experiments(
        sample_dataset,
        models_dir=tmp_path / "models",
        evaluation_dir=tmp_path / "evaluation",
    )

    split = results["split_summary"]

    assert split["train_records"] == 160
    assert split["test_records"] == 40

    assert split["train_normal_records"] == 80
    assert split["train_failure_records"] == 80

    for metrics in results["experiments"].values():
        assert metrics["normal_training_records"] == 80


def test_anomaly_metrics_are_valid(sample_dataset, tmp_path):
    results = run_anomaly_experiments(
        sample_dataset,
        models_dir=tmp_path / "models",
        evaluation_dir=tmp_path / "evaluation",
    )

    for metrics in results["experiments"].values():
        assert 0 <= metrics["failure_detection_rate"] <= 1
        assert 0 <= metrics["false_alarm_rate"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["pr_auc"] <= 1
        assert 0 <= metrics["roc_auc"] <= 1

        cm = metrics["confusion_matrix"]
        assert sum(cm.values()) == 40


def test_anomaly_metadata_and_reports_are_saved(
    sample_dataset, tmp_path
):
    models_dir = tmp_path / "models"
    evaluation_dir = tmp_path / "evaluation"

    run_anomaly_experiments(
        sample_dataset,
        models_dir=models_dir,
        evaluation_dir=evaluation_dir,
    )

    metadata_path = models_dir / "anomaly_model_metadata.json"
    report_path = evaluation_dir / "anomaly_model_experiments.json"
    comparison_path = evaluation_dir / "anomaly_model_comparison.csv"

    assert metadata_path.exists()
    assert report_path.exists()
    assert comparison_path.exists()

    metadata = json.loads(metadata_path.read_text())

    assert metadata["model_type"] == "IsolationForest"
    assert metadata["training_population"] == (
        "Normal training observations only"
    )
    assert len(metadata["features"]) == 9
