
"""Tests for BIHORVA combined machine-health predictions."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import REQUIRED_SENSOR_COLUMNS
from src.models.predict import (
    load_prediction_artifacts,
    predict_machine_health,
)


@pytest.fixture
def models_dir():
    """Use the trained BIHORVA model artifacts."""
    return "models"


@pytest.fixture
def sample_sensor_data():
    return pd.DataFrame(
        {
            "Air temperature [K]": [300.0, 301.0, 299.5],
            "Process temperature [K]": [310.0, 311.0, 309.5],
            "Rotational speed [rpm]": [1500.0, 1600.0, 1400.0],
            "Torque [Nm]": [40.0, 45.0, 35.0],
            "Tool wear [min]": [100.0, 150.0, 200.0],
        }
    )


def test_load_prediction_artifacts(models_dir):
    artifacts = load_prediction_artifacts(models_dir)

    assert artifacts["failure_model"] is not None
    assert artifacts["anomaly_model"] is not None
    assert len(artifacts["features"]) == 9
    assert artifacts["failure_threshold"] == 0.60


def test_prediction_returns_expected_columns(
    sample_sensor_data, models_dir
):
    results = predict_machine_health(
        sample_sensor_data, models_dir
    )

    expected_columns = {
        "failure_probability",
        "failure_threshold",
        "failure_prediction",
        "failure_status",
        "anomaly_score",
        "anomaly_prediction",
        "anomaly_status",
    }

    assert expected_columns.issubset(results.columns)
    assert len(results) == 3


def test_prediction_values_are_valid(
    sample_sensor_data, models_dir
):
    results = predict_machine_health(
        sample_sensor_data, models_dir
    )

    assert results["failure_probability"].between(0, 1).all()
    assert results["failure_prediction"].isin([0, 1]).all()
    assert results["anomaly_prediction"].isin([0, 1]).all()
    assert np.isfinite(results["anomaly_score"]).all()


def test_missing_sensor_column_raises_error(models_dir):
    invalid_data = pd.DataFrame(
        {
            "Air temperature [K]": [300.0],
            "Process temperature [K]": [310.0],
        }
    )

    with pytest.raises(ValueError, match="Missing required sensor"):
        predict_machine_health(invalid_data, models_dir)


def test_empty_dataframe_raises_error(models_dir):
    empty_data = pd.DataFrame(
        columns=REQUIRED_SENSOR_COLUMNS
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        predict_machine_health(empty_data, models_dir)


def test_prediction_preserves_input_index(
    sample_sensor_data, models_dir
):
    sample_sensor_data.index = [10, 20, 30]

    results = predict_machine_health(
        sample_sensor_data, models_dir
    )

    assert list(results.index) == [10, 20, 30]
