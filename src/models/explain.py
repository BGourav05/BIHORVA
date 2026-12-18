
"""SHAP explainability utilities for BIHORVA failure predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features.build_features import (
    REQUIRED_SENSOR_COLUMNS,
    build_features,
)


def load_failure_explainer(
    models_dir: str | Path = "models",
) -> tuple[Any, Any, list[str]]:
    """Load the selected failure model and construct a SHAP explainer."""

    models_path = Path(models_dir)
    model_path = models_path / "best_failure_model.joblib"
    metadata_path = models_path / "failure_model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    feature_names = metadata.get("features", [])
    if not feature_names:
        raise ValueError("Failure model metadata has no feature list.")

    model = joblib.load(model_path)

    # The selected model is a RandomForestClassifier.
    if not hasattr(model, "feature_importances_"):
        raise TypeError(
            "The selected failure model does not expose "
            "Random Forest feature importances."
        )

    if len(feature_names) != model.n_features_in_:
        raise ValueError(
            "Metadata feature count does not match the trained model."
        )

    explainer = shap.TreeExplainer(model)

    return model, explainer, feature_names


def prepare_sensor_features(
    sensor_data: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Convert raw sensor readings into the model's nine features."""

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
            "Missing sensor column(s): " + ", ".join(missing)
        )

    engineered = build_features(sensor_data)

    missing_features = [
        column
        for column in feature_names
        if column not in engineered.columns
    ]
    if missing_features:
        raise ValueError(
            "Missing model feature(s): " + ", ".join(missing_features)
        )

    return engineered.loc[:, feature_names].copy()


def calculate_shap_values(
    sensor_data: pd.DataFrame,
    models_dir: str | Path = "models",
) -> dict[str, Any]:
    """Calculate SHAP values for the failure class (class 1)."""

    model, explainer, feature_names = load_failure_explainer(models_dir)

    X = prepare_sensor_features(sensor_data, feature_names)

    shap_output = explainer(X)
    values = np.asarray(shap_output.values)
    base_values = np.asarray(shap_output.base_values)

    # SHAP may return a separate output for each class.
    if values.ndim == 3:
        values = values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

    return {
        "features": X,
        "shap_values": values,
        "base_values": base_values,
        "feature_names": feature_names,
        "predicted_probabilities": model.predict_proba(X)[:, 1],
    }


def get_global_feature_importance(
    models_dir: str | Path = "models",
) -> pd.DataFrame:
    """Return Random Forest impurity-based feature importance."""

    model, _, feature_names = load_failure_explainer(models_dir)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    )

    return importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)


def save_shap_summary_plot(
    sensor_data: pd.DataFrame,
    output_path: str | Path = "reports/figures/shap_summary.png",
    models_dir: str | Path = "models",
) -> Path:
    """Generate and save a SHAP beeswarm summary plot."""

    result = calculate_shap_values(sensor_data, models_dir)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    shap.summary_plot(
        result["shap_values"],
        result["features"],
        feature_names=result["feature_names"],
        show=False,
        max_display=12,
    )

    plt.tight_layout()
    plt.savefig(target, dpi=160, bbox_inches="tight")
    plt.close()

    return target


def save_shap_waterfall_plot(
    sensor_data: pd.DataFrame,
    row_position: int = 0,
    output_path: str | Path = "reports/figures/shap_waterfall.png",
    models_dir: str | Path = "models",
) -> Path:
    """Generate a SHAP waterfall plot for one sensor record."""

    result = calculate_shap_values(sensor_data, models_dir)

    if not 0 <= row_position < len(result["features"]):
        raise IndexError("row_position is outside the supplied data.")

    explanation = shap.Explanation(
        values=result["shap_values"][row_position],
        base_values=float(
            np.asarray(result["base_values"]).reshape(-1)[row_position]
        ),
        data=result["features"].iloc[row_position].to_numpy(),
        feature_names=result["feature_names"],
    )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    shap.plots.waterfall(explanation, show=False)

    plt.tight_layout()
    plt.savefig(target, dpi=160, bbox_inches="tight")
    plt.close()

    return target
