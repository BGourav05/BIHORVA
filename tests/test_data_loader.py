"""Unit tests for src.data.loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import (
    REQUIRED_COLUMNS,
    get_dataset_report,
    load_dataset,
)


def _create_valid_ai4i_df() -> pd.DataFrame:
    """Create a minimal valid AI4I-style DataFrame for testing."""
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3],
            "Product ID": ["M14860", "L47181", "L47182"],
            "Type": ["M", "L", "L"],
            "Air temperature [K]": [298.1, 298.2, 298.3],
            "Process temperature [K]": [308.6, 308.7, 308.8],
            "Rotational speed [rpm]": [1551, 1408, 1498],
            "Torque [Nm]": [42.8, 46.3, 49.4],
            "Tool wear [min]": [0, 3, 5],
            "Machine failure": [0, 0, 1],
            "TWF": [0, 0, 1],
        }
    )


def test_load_dataset_success(tmp_path: Path) -> None:
    """load_dataset loads a valid CSV and preserves all original columns untouched."""
    expected_df = _create_valid_ai4i_df()
    csv_path = tmp_path / "valid_ai4i.csv"
    expected_df.to_csv(csv_path, index=False)
    original_bytes = csv_path.read_bytes()

    loaded_df = load_dataset(csv_path)

    pd.testing.assert_frame_equal(loaded_df, expected_df)
    assert list(loaded_df.columns) == list(expected_df.columns)
    assert all(col in loaded_df.columns for col in REQUIRED_COLUMNS)
    # Confirm raw file on disk was not modified
    assert csv_path.read_bytes() == original_bytes


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    """load_dataset raises FileNotFoundError when the CSV file does not exist."""
    missing_path = tmp_path / "non_existent.csv"

    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_dataset(missing_path)


def test_load_dataset_missing_required_column(tmp_path: Path) -> None:
    """load_dataset raises ValueError naming any missing required column."""
    df = _create_valid_ai4i_df().drop(columns=["Torque [Nm]"])
    csv_path = tmp_path / "missing_col.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match=r"Torque \[Nm\]"):
        load_dataset(csv_path)


def test_load_dataset_missing_values_in_required_column(tmp_path: Path) -> None:
    """load_dataset raises ValueError when a required column contains NaN values."""
    df = _create_valid_ai4i_df()
    df.loc[1, "Air temperature [K]"] = None
    csv_path = tmp_path / "missing_values.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="contain missing values"):
        load_dataset(csv_path)


@pytest.mark.parametrize(
    "invalid_values",
    [
        [0, 1, 2],
        [0, -1, 1],
        [0.0, 0.5, 1.0],
        ["0", "1", "yes"],
        [True, False, True],
    ],
)
def test_load_dataset_invalid_machine_failure_values(
    tmp_path: Path,
    invalid_values: list[object],
) -> None:
    """load_dataset rejects Machine failure values other than numeric 0 and 1."""
    df = _create_valid_ai4i_df()
    df["Machine failure"] = invalid_values
    csv_path = tmp_path / "invalid_target.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Machine failure"):
        load_dataset(csv_path)


def test_get_dataset_report_output() -> None:
    """get_dataset_report returns accurate row, column, missing, duplicate, and dtype metrics."""
    df = pd.DataFrame(
        {
            "Air temperature [K]": [298.1, 298.1, 300.0],
            "Process temperature [K]": [308.6, 308.6, None],
            "Rotational speed [rpm]": [1551, 1551, 1400],
            "Torque [Nm]": [42.8, 42.8, 50.0],
            "Tool wear [min]": [0, 0, 10],
            "Machine failure": [0, 0, 1],
        }
    )

    report = get_dataset_report(df)

    assert report["num_rows"] == 3
    assert report["num_columns"] == 6
    assert report["duplicate_records"] == 1
    assert report["total_missing_values"] == 1
    assert report["missing_values"]["Process temperature [K]"] == 1
    assert report["missing_values"]["Air temperature [K]"] == 0
    assert set(report["dtypes"].keys()) == set(df.columns)
    assert "float" in report["dtypes"]["Air temperature [K]"]
    assert "int" in report["dtypes"]["Machine failure"]
