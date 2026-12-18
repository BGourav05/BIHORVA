"""Dataset loading and validation utilities for BIHORVA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import pandas as pd

TARGET_COLUMN: str = "Machine failure"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    TARGET_COLUMN,
)

VALID_TARGET_VALUES: set[int] = {0, 1}


def _validate_required_columns(df: pd.DataFrame) -> None:
    """Validate that all required AI4I columns are present in the DataFrame."""
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(missing_columns)
        )


def _validate_no_missing_values(df: pd.DataFrame) -> None:
    """Validate that required columns contain no missing values."""
    missing_counts = df[list(REQUIRED_COLUMNS)].isna().sum()
    columns_with_nulls = {
        col: int(count)
        for col, count in missing_counts.items()
        if count > 0
    }
    if columns_with_nulls:
        details = ", ".join(
            f"{col} ({count} missing)" for col, count in columns_with_nulls.items()
        )
        raise ValueError(
            f"Required column(s) contain missing values: {details}"
        )


def _validate_target_values(df: pd.DataFrame) -> None:
    """Validate that the Machine failure column contains only binary 0 and 1 values."""
    target_series = df[TARGET_COLUMN]

    if (
        pd.api.types.is_bool_dtype(target_series)
        or not pd.api.types.is_numeric_dtype(target_series)
    ):
        raise ValueError(
            f"Column '{TARGET_COLUMN}' must be numeric and contain only 0 and 1."
        )

    unique_values = set(target_series.unique().tolist())
    invalid_values = sorted(
        val for val in unique_values if val not in VALID_TARGET_VALUES
    )
    if invalid_values:
        raise ValueError(
            f"Column '{TARGET_COLUMN}' must contain only 0 and 1. "
            f"Found invalid value(s): {invalid_values}"
        )


def load_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """Load an industrial sensor CSV dataset and validate its schema and target values.

    This function reads the raw CSV file without modifying the source file or
    dropping/transforming any columns.

    Args:
        path: File path to the CSV dataset.

    Returns:
        A pandas DataFrame containing the unmodified loaded dataset.

    Raises:
        TypeError: If ``path`` is empty or not a valid string/Path.
        FileNotFoundError: If the file does not exist at ``path``.
        ValueError: If ``path`` is not a file, the CSV is empty/malformed,
            required columns are missing, required columns contain missing values,
            or ``Machine failure`` contains values other than 0 and 1.
        OSError: If the file cannot be read due to OS or encoding errors.
    """
    if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path.strip()):
        raise TypeError("Dataset path must be a non-empty string or pathlib.Path.")

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: '{file_path}'")

    if not file_path.is_file():
        raise ValueError(
            f"Expected a CSV file path, but got a non-file path: '{file_path}'"
        )

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: '{file_path}'") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"Unable to parse CSV file '{file_path}': {exc}"
        ) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise OSError(
            f"Unable to read dataset file '{file_path}': {exc}"
        ) from exc

    _validate_required_columns(df)

    if df.empty:
        raise ValueError(f"Dataset file '{file_path}' contains headers but no rows.")

    _validate_no_missing_values(df)
    _validate_target_values(df)

    return df


def get_dataset_report(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a structural summary report for a loaded DataFrame.

    Args:
        df: Loaded dataset as a pandas DataFrame.

    Returns:
        A dictionary containing:
            - ``num_rows``: Total number of rows.
            - ``num_columns``: Total number of columns.
            - ``missing_values``: Mapping of column name to missing value count.
            - ``total_missing_values``: Total missing cells across the DataFrame.
            - ``duplicate_records``: Number of duplicate rows.
            - ``dtypes``: Mapping of column name to stringified data type.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")

    missing_by_col = {
        str(col): int(count) for col, count in df.isna().sum().items()
    }

    return {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "missing_values": missing_by_col,
        "total_missing_values": int(sum(missing_by_col.values())),
        "duplicate_records": int(df.duplicated().sum()),
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
    }
