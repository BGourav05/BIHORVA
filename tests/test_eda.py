"""Unit tests for src.analysis.eda."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.analysis.eda import (
    SENSOR_COLUMNS,
    TARGET_COLUMN,
    compute_failure_distribution,
    compute_failure_vs_non_failure_stats,
    compute_sensor_correlation,
    compute_sensor_statistics,
    create_plotly_correlation_heatmap,
    create_plotly_failure_distribution,
    create_plotly_sensor_comparison,
    create_plotly_sensor_distributions,
    generate_all_static_figures,
    run_eda_summary,
    select_sensor_analysis_columns,
)


def _create_sample_ai4i_df() -> pd.DataFrame:
    """Create a small sample AI4I DataFrame including identifier and subtype columns."""
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3, 4, 5, 6],
            "Product ID": ["M1", "L2", "L3", "H4", "M5", "L6"],
            "Type": ["M", "L", "L", "H", "M", "L"],
            "Air temperature [K]": [298.1, 298.5, 299.0, 301.2, 302.5, 303.0],
            "Process temperature [K]": [308.6, 308.9, 309.2, 310.1, 310.8, 311.2],
            "Rotational speed [rpm]": [1550, 1520, 1480, 1320, 1280, 1250],
            "Torque [Nm]": [40.0, 42.0, 45.0, 58.0, 62.0, 65.0],
            "Tool wear [min]": [10, 25, 40, 190, 210, 225],
            "Machine failure": [0, 0, 0, 1, 1, 0],
            "TWF": [0, 0, 0, 1, 0, 0],
            "HDF": [0, 0, 0, 0, 1, 0],
            "PWF": [0, 0, 0, 0, 0, 0],
            "OSF": [0, 0, 0, 0, 0, 0],
            "RNF": [0, 0, 0, 0, 0, 0],
        }
    )


def test_select_sensor_analysis_columns_excludes_ids_and_subtypes() -> None:
    """Only the five operational sensors and Machine failure are retained."""
    df = _create_sample_ai4i_df()
    selected = select_sensor_analysis_columns(df)

    expected_cols = [*SENSOR_COLUMNS, TARGET_COLUMN]
    assert list(selected.columns) == expected_cols
    for excluded in ("UDI", "Product ID", "Type", "TWF", "HDF", "PWF", "OSF", "RNF"):
        assert excluded not in selected.columns


def test_compute_failure_distribution() -> None:
    """Failure counts, percentage, and imbalance ratio are calculated accurately."""
    df = _create_sample_ai4i_df()
    dist = compute_failure_distribution(df)

    assert dist["total_records"] == 6
    assert dist["non_failure_count"] == 4
    assert dist["failure_count"] == 2
    assert dist["failure_percentage"] == pytest.approx(33.3333, rel=1e-3)
    assert dist["non_failure_percentage"] == pytest.approx(66.6667, rel=1e-3)
    assert dist["imbalance_ratio"] == 2.0


def test_compute_sensor_statistics_and_correlation() -> None:
    """Sensor statistics and correlation matrix cover only the expected columns."""
    df = _create_sample_ai4i_df()
    stats = compute_sensor_statistics(df)
    corr = compute_sensor_correlation(df)

    assert list(stats.index) == list(SENSOR_COLUMNS)
    for stat_col in ("count", "mean", "std", "min", "25%", "50%", "75%", "max", "iqr", "skew"):
        assert stat_col in stats.columns

    expected_corr_cols = [*SENSOR_COLUMNS, TARGET_COLUMN]
    assert list(corr.columns) == expected_corr_cols
    assert list(corr.index) == expected_corr_cols


def test_compute_failure_vs_non_failure_stats() -> None:
    """Failure vs non-failure sensor comparison returns group means and differences."""
    df = _create_sample_ai4i_df()
    comparison = compute_failure_vs_non_failure_stats(df)

    assert list(comparison.index) == list(SENSOR_COLUMNS)
    assert comparison.loc["Torque [Nm]", "failure_mean"] > comparison.loc["Torque [Nm]", "normal_mean"]
    assert comparison.loc["Torque [Nm]", "mean_difference"] > 0


def test_run_eda_summary() -> None:
    """run_eda_summary combines dataset report, failure distribution, and excluded columns."""
    df = _create_sample_ai4i_df()
    summary = run_eda_summary(df)

    assert summary["dataset_report"]["num_rows"] == 6
    assert summary["dataset_report"]["num_columns"] == 14
    assert summary["failure_distribution"]["failure_count"] == 2
    assert set(summary["excluded_columns"]) == {
        "UDI",
        "Product ID",
        "Type",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }


def test_generate_all_static_figures(tmp_path: Path) -> None:
    """All eight static PNG figures are generated and non-empty."""
    df = _create_sample_ai4i_df()
    outputs = generate_all_static_figures(df, output_dir=tmp_path)

    assert len(outputs) == 8
    for path in outputs.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0


def test_plotly_figures_return_valid_figures() -> None:
    """Interactive Plotly builders return Figure objects with traces."""
    df = _create_sample_ai4i_df()
    figs = [
        create_plotly_failure_distribution(df),
        create_plotly_sensor_distributions(df),
        create_plotly_correlation_heatmap(df),
        create_plotly_sensor_comparison(df),
    ]

    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0
