"""Unit tests for src.features.build_features."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    ENGINEERED_FEATURES,
    MODEL_FEATURE_COLUMNS,
    build_features,
    save_engineered_features,
    select_model_features,
)


def _create_sample_df() -> pd.DataFrame:
    """Create a sample AI4I-like DataFrame for feature engineering tests."""
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3],
            "Product ID": ["M14860", "L47181", "H29414"],
            "Type": ["M", "L", "H"],
            "Air temperature [K]": [298.1, 300.0, 302.5],
            "Process temperature [K]": [308.6, 310.5, 311.0],
            "Rotational speed [rpm]": [1500, 1800, 1200],
            "Torque [Nm]": [40.0, 50.0, 25.0],
            "Tool wear [min]": [10, 100, 200],
            "Machine failure": [0, 1, 0],
            "TWF": [0, 0, 0],
            "HDF": [0, 1, 0],
            "PWF": [0, 0, 0],
            "OSF": [0, 0, 0],
            "RNF": [0, 0, 0],
        }
    )


def test_temp_diff_calculation() -> None:
    """temp_diff equals Process temperature [K] - Air temperature [K]."""
    df = _create_sample_df()
    engineered = build_features(df)

    expected = pd.Series([10.5, 10.5, 8.5], name="temp_diff")
    pd.testing.assert_series_equal(engineered["temp_diff"], expected)


def test_mechanical_power_kw_calculation() -> None:
    """mechanical_power_kw equals Torque * RPM * 2 * pi / 60000."""
    df = _create_sample_df()
    engineered = build_features(df)

    expected = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
        * (2.0 * math.pi / 60000.0)
    ).rename("mechanical_power_kw")
    pd.testing.assert_series_equal(engineered["mechanical_power_kw"], expected)


def test_torque_wear_interaction_and_wear_per_torque() -> None:
    """torque_wear_interaction and wear_per_torque match expected formulas."""
    df = _create_sample_df()
    engineered = build_features(df)

    expected_interaction = pd.Series(
        [400.0, 5000.0, 5000.0], name="torque_wear_interaction"
    )
    expected_ratio = pd.Series([0.25, 2.0, 8.0], name="wear_per_torque")

    pd.testing.assert_series_equal(
        engineered["torque_wear_interaction"], expected_interaction
    )
    pd.testing.assert_series_equal(engineered["wear_per_torque"], expected_ratio)


def test_zero_torque_handling_no_infinity() -> None:
    """Zero or near-zero torque produces 0.0 for wear_per_torque with no inf/NaN."""
    df = _create_sample_df()
    df.loc[1, "Torque [Nm]"] = 0.0
    df.loc[2, "Torque [Nm]"] = 1e-15

    engineered = build_features(df)

    assert engineered.loc[1, "wear_per_torque"] == 0.0
    assert engineered.loc[2, "wear_per_torque"] == 0.0
    numeric_cols = engineered.select_dtypes(include=[np.number]).columns
    assert np.isfinite(engineered[numeric_cols].to_numpy()).all()
    assert not engineered[list(ENGINEERED_FEATURES)].isna().any().any()


def test_missing_input_columns_raises_value_error() -> None:
    """build_features raises ValueError listing any missing sensor columns."""
    df = _create_sample_df().drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError, match=r"Torque \[Nm\]"):
        build_features(df)


def test_missing_and_non_numeric_values_raise_value_error() -> None:
    """build_features explicitly rejects missing and non-numeric sensor inputs."""
    df_null = _create_sample_df()
    df_null.loc[0, "Air temperature [K]"] = np.nan
    with pytest.raises(ValueError, match="contain missing values"):
        build_features(df_null)

    df_str = _create_sample_df()
    df_str["Torque [Nm]"] = ["40.0", "50.0", "invalid"]
    with pytest.raises(ValueError, match="must be numeric"):
        build_features(df_str)


def test_original_dataframe_unchanged_and_target_preserved() -> None:
    """Input DataFrame is not mutated and original columns + target are preserved."""
    df = _create_sample_df()
    snapshot = df.copy(deep=True)

    engineered = build_features(df)

    # Original input must remain identical
    pd.testing.assert_frame_equal(df, snapshot)
    assert engineered is not df

    # Original columns and Machine failure target are preserved
    for col in df.columns:
        assert col in engineered.columns
    pd.testing.assert_series_equal(
        engineered["Machine failure"], df["Machine failure"]
    )


def test_build_features_works_without_target_column() -> None:
    """build_features also supports inference DataFrames without Machine failure."""
    df = _create_sample_df().drop(columns=["Machine failure"])
    engineered = build_features(df)

    for col in ENGINEERED_FEATURES:
        assert col in engineered.columns
    assert "Machine failure" not in engineered.columns


def test_select_model_features_excludes_identifiers_and_leakage() -> None:
    """select_model_features excludes IDs, target, and failure subtype flags."""
    df = _create_sample_df()
    engineered = build_features(df)
    model_X = select_model_features(engineered)

    assert list(model_X.columns) == list(MODEL_FEATURE_COLUMNS)
    for forbidden in ("UDI", "Product ID", "Type", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"):
        assert forbidden not in model_X.columns


def test_save_and_read_parquet_roundtrip(tmp_path: Path) -> None:
    """Engineered features save to Parquet via PyArrow and read back accurately."""
    df = _create_sample_df()
    engineered = build_features(df)
    out_file = tmp_path / "engineered_features.parquet"

    saved_path = save_engineered_features(engineered, out_file)
    loaded = pd.read_parquet(saved_path, engine="pyarrow")

    assert saved_path.exists()
    pd.testing.assert_frame_equal(loaded, engineered)
