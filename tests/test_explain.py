
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import REQUIRED_SENSOR_COLUMNS
from src.models.explain import (
    load_failure_explainer,
    prepare_sensor_features,
    calculate_shap_values,
    get_global_feature_importance,
    save_shap_summary_plot,
    save_shap_waterfall_plot,
)


@pytest.fixture
def sample_sensor_data():
    return pd.DataFrame({
        "Air temperature [K]": [298.1, 300.0, 297.5],
        "Process temperature [K]": [308.6, 310.0, 307.2],
        "Rotational speed [rpm]": [1500, 1400, 1600],
        "Torque [Nm]": [40.0, 45.0, 35.0],
        "Tool wear [min]": [100, 200, 50],
    })


@pytest.fixture
def model_info():
    return load_failure_explainer("models")


def test_load_failure_explainer(model_info):
    model, explainer, feature_names = model_info

    assert model is not None
    assert explainer is not None
    assert len(feature_names) == 9
    assert hasattr(model, "feature_importances_")


def test_prepare_sensor_features(sample_sensor_data, model_info):
    _, _, feature_names = model_info

    features = prepare_sensor_features(
        sample_sensor_data,
        feature_names,
    )

    assert isinstance(features, pd.DataFrame)
    assert features.shape == (3, 9)
    assert list(features.columns) == feature_names
    assert np.isfinite(features.to_numpy()).all()


def test_calculate_shap_values(sample_sensor_data):
    result = calculate_shap_values(sample_sensor_data)

    assert result["shap_values"].shape == (3, 9)
    assert len(result["feature_names"]) == 9
    assert result["features"].shape == (3, 9)
    assert result["predicted_probabilities"].shape == (3,)
    assert np.isfinite(result["shap_values"]).all()
    assert np.isfinite(result["predicted_probabilities"]).all()
    assert np.all(
        (result["predicted_probabilities"] >= 0)
        & (result["predicted_probabilities"] <= 1)
    )


def test_global_feature_importance():
    importance = get_global_feature_importance()

    assert list(importance.columns) == ["feature", "importance"]
    assert len(importance) == 9
    assert importance["feature"].is_unique
    assert importance["importance"].ge(0).all()
    assert importance["importance"].sum() == pytest.approx(1.0)
    assert importance["importance"].is_monotonic_decreasing


def test_prepare_sensor_features_rejects_missing_column(
    sample_sensor_data,
    model_info,
):
    _, _, feature_names = model_info

    invalid_data = sample_sensor_data.drop(
        columns=[REQUIRED_SENSOR_COLUMNS[0]]
    )

    with pytest.raises(ValueError, match="Missing sensor column"):
        prepare_sensor_features(invalid_data, feature_names)


def test_prepare_sensor_features_rejects_empty_dataframe(model_info):
    _, _, feature_names = model_info

    empty_data = pd.DataFrame(columns=REQUIRED_SENSOR_COLUMNS)

    with pytest.raises(ValueError, match="cannot be empty"):
        prepare_sensor_features(empty_data, feature_names)


def test_save_shap_summary_plot(sample_sensor_data, tmp_path):
    output_path = tmp_path / "figures" / "summary.png"

    saved_path = save_shap_summary_plot(
        sample_sensor_data,
        output_path=output_path,
    )

    assert saved_path.exists()
    assert saved_path.stat().st_size > 0


def test_save_shap_waterfall_plot(sample_sensor_data, tmp_path):
    output_path = tmp_path / "figures" / "waterfall.png"

    saved_path = save_shap_waterfall_plot(
        sample_sensor_data,
        row_position=0,
        output_path=output_path,
    )

    assert saved_path.exists()
    assert saved_path.stat().st_size > 0


def test_waterfall_rejects_invalid_row(sample_sensor_data):
    with pytest.raises(IndexError, match="outside the supplied data"):
        save_shap_waterfall_plot(
            sample_sensor_data,
            row_position=10,
        )
