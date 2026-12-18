"""Reusable domain feature engineering module for BIHORVA."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

TARGET_COLUMN: str = "Machine failure"

REQUIRED_SENSOR_COLUMNS: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

ENGINEERED_FEATURES: tuple[str, ...] = (
    "temp_diff",
    "mechanical_power_kw",
    "torque_wear_interaction",
    "wear_per_torque",
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *REQUIRED_SENSOR_COLUMNS,
    *ENGINEERED_FEATURES,
)

EXCLUDED_IDENTIFIER_COLUMNS: tuple[str, ...] = ("UDI", "Product ID")
EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")

_ZERO_TORQUE_ATOL: float = 1e-12


def _validate_sensor_inputs(df: pd.DataFrame) -> None:
    """Validate DataFrame structure, required sensor columns, dtypes, and values."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot engineer features on an empty DataFrame.")

    missing_columns = [col for col in REQUIRED_SENSOR_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "DataFrame is missing required sensor column(s): "
            + ", ".join(missing_columns)
        )

    non_numeric_columns: list[str] = []
    missing_value_details: list[str] = []
    infinite_value_columns: list[str] = []

    for col in REQUIRED_SENSOR_COLUMNS:
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            non_numeric_columns.append(f"{col} (dtype={series.dtype})")
            continue

        null_count = int(series.isna().sum())
        if null_count > 0:
            missing_value_details.append(f"{col} ({null_count} missing)")

        if np.isinf(series.to_numpy(dtype=float)).any():
            infinite_value_columns.append(col)

    if non_numeric_columns:
        raise ValueError(
            "Required sensor column(s) must be numeric: "
            + ", ".join(non_numeric_columns)
        )

    if missing_value_details:
        raise ValueError(
            "Required sensor column(s) contain missing values: "
            + ", ".join(missing_value_details)
        )

    if infinite_value_columns:
        raise ValueError(
            "Required sensor column(s) contain infinite values: "
            + ", ".join(infinite_value_columns)
        )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate physics-informed industrial maintenance features from sensor data.

    Engineered features computed strictly from the five operational sensor columns:
        1. ``temp_diff`` [K]: ``Process temperature [K] - Air temperature [K]``.
           Measures the thermal gradient available for heat dissipation.
        2. ``mechanical_power_kw`` [kW]:
           ``Torque [Nm] * Rotational speed [rpm] * 2 * pi / 60000``.
           Represents instantaneous shaft mechanical power in kilowatts.
        3. ``torque_wear_interaction`` [Nm*min]:
           ``Torque [Nm] * Tool wear [min]``.
           Captures combined mechanical load and cumulative tool degradation.
        4. ``wear_per_torque`` [min/Nm]:
           ``Tool wear [min] / Torque [Nm]``.
           Indicates accumulated wear relative to applied cutting torque; rows
           where ``|Torque [Nm]| <= 1e-12`` safely default to ``0.0``.

    Original columns (including ``Machine failure`` if present) are preserved in
    a new DataFrame without modifying ``df`` in place. Identifiers and failure
    subtype columns are never used to compute features.

    Args:
        df: Input DataFrame containing the five operational sensor columns.

    Returns:
        A new pandas DataFrame containing all original columns plus the four
        engineered features.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If ``df`` is empty, missing required sensor columns, or
            contains non-numeric, missing, or infinite values in required columns.
    """
    _validate_sensor_inputs(df)

    result = df.copy(deep=True)

    air_temp = result["Air temperature [K]"].astype(float)
    process_temp = result["Process temperature [K]"].astype(float)
    rotational_speed = result["Rotational speed [rpm]"].astype(float)
    torque = result["Torque [Nm]"].astype(float)
    tool_wear = result["Tool wear [min]"].astype(float)

    # 1. Thermal differential between process and ambient air [K]
    result["temp_diff"] = process_temp - air_temp

    # 2. Shaft mechanical power in kilowatts: P = tau * (2 * pi * RPM / 60) / 1000
    result["mechanical_power_kw"] = (
        torque * rotational_speed * (2.0 * math.pi / 60000.0)
    )

    # 3. Overstrain / load-wear interaction [Nm * min]
    result["torque_wear_interaction"] = torque * tool_wear

    # 4. Wear-to-torque ratio [min / Nm], guarded against zero or near-zero torque
    torque_arr = torque.to_numpy(dtype=float)
    wear_arr = tool_wear.to_numpy(dtype=float)
    safe_ratio = np.zeros(len(result), dtype=float)
    non_zero_mask = ~np.isclose(torque_arr, 0.0, atol=_ZERO_TORQUE_ATOL)
    np.divide(wear_arr, torque_arr, out=safe_ratio, where=non_zero_mask)
    result["wear_per_torque"] = safe_ratio

    return result


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract only the nine model-safe operational and engineered features.

    Explicitly excludes identifiers (``UDI``, ``Product ID``), categorical metadata,
    the target column (``Machine failure``), and failure subtype leakage columns
    (``TWF``, ``HDF``, ``PWF``, ``OSF``, ``RNF``).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")

    missing = [col for col in MODEL_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "DataFrame is missing required model feature column(s): "
            + ", ".join(missing)
        )

    return df[list(MODEL_FEATURE_COLUMNS)].copy()


def save_engineered_features(
    df: pd.DataFrame,
    output_path: Union[str, Path] = "data/processed/engineered_features.parquet",
) -> Path:
    """Persist an engineered DataFrame to Parquet using Pandas and PyArrow."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target_path, engine="pyarrow", index=False)
    return target_path
