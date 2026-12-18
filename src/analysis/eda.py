"""Exploratory Data Analysis (EDA) module for BIHORVA industrial sensor data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from src.data.loader import get_dataset_report

TARGET_COLUMN: str = "Machine failure"

SENSOR_COLUMNS: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

EXCLUDED_IDENTIFIER_COLUMNS: tuple[str, ...] = ("UDI", "Product ID", "Type")
EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")

SENSOR_PLOT_SPECS: tuple[dict[str, str], ...] = (
    {
        "column": "Air temperature [K]",
        "filename": "02_air_temperature_distribution.png",
        "title": "Air Temperature Distribution",
        "color": "#1f77b4",
    },
    {
        "column": "Process temperature [K]",
        "filename": "03_process_temperature_distribution.png",
        "title": "Process Temperature Distribution",
        "color": "#ff7f0e",
    },
    {
        "column": "Rotational speed [rpm]",
        "filename": "04_rotational_speed_distribution.png",
        "title": "Rotational Speed Distribution",
        "color": "#2ca02c",
    },
    {
        "column": "Torque [Nm]",
        "filename": "05_torque_distribution.png",
        "title": "Torque Distribution",
        "color": "#d62728",
    },
    {
        "column": "Tool wear [min]",
        "filename": "06_tool_wear_distribution.png",
        "title": "Tool Wear Distribution",
        "color": "#9467bd",
    },
)

FAILURE_PALETTE: dict[int, str] = {0: "#2b8cbe", 1: "#e34a33"}
FAILURE_LABELS: dict[int, str] = {0: "No Failure (0)", 1: "Failure (1)"}


def _validate_analysis_dataframe(df: pd.DataFrame) -> None:
    """Validate that input is a non-empty DataFrame containing required EDA columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Cannot run EDA on an empty DataFrame.")

    required = [*SENSOR_COLUMNS, TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            "DataFrame is missing required EDA column(s): " + ", ".join(missing)
        )


def select_sensor_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy containing only the five operational sensors and Machine failure.

    Identifiers (``UDI``, ``Product ID``, ``Type``) and failure subtype columns
    (``TWF``, ``HDF``, ``PWF``, ``OSF``, ``RNF``) are excluded to avoid target
    leakage and non-sensor comparisons.
    """
    _validate_analysis_dataframe(df)
    selected_cols = [*SENSOR_COLUMNS, TARGET_COLUMN]
    return df[selected_cols].copy()


def compute_failure_distribution(df: pd.DataFrame) -> dict[str, Any]:
    """Compute counts, percentages, and class imbalance for Machine failure."""
    _validate_analysis_dataframe(df)
    counts = df[TARGET_COLUMN].value_counts().to_dict()
    non_failure_count = int(counts.get(0, 0))
    failure_count = int(counts.get(1, 0))
    total_records = int(len(df))

    failure_pct = (failure_count / total_records) * 100.0
    non_failure_pct = (non_failure_count / total_records) * 100.0
    imbalance_ratio = (
        round(non_failure_count / failure_count, 2)
        if failure_count > 0
        else float("inf")
    )

    return {
        "total_records": total_records,
        "non_failure_count": non_failure_count,
        "failure_count": failure_count,
        "non_failure_percentage": round(non_failure_pct, 4),
        "failure_percentage": round(failure_pct, 4),
        "imbalance_ratio": imbalance_ratio,
    }


def compute_sensor_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for the five operational sensor columns."""
    analysis_df = select_sensor_analysis_columns(df)
    sensor_df = analysis_df[list(SENSOR_COLUMNS)]

    stats = sensor_df.describe().T
    stats["iqr"] = stats["75%"] - stats["25%"]
    stats["skew"] = sensor_df.skew()
    return stats[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "iqr", "skew"]
    ]


def compute_sensor_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation across the five sensors and Machine failure."""
    analysis_df = select_sensor_analysis_columns(df)
    return analysis_df.corr(method="pearson")


def compute_failure_vs_non_failure_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compare sensor summary statistics between non-failure (0) and failure (1) records."""
    analysis_df = select_sensor_analysis_columns(df)
    rows: list[dict[str, Any]] = []

    for sensor in SENSOR_COLUMNS:
        normal_vals = analysis_df.loc[analysis_df[TARGET_COLUMN] == 0, sensor]
        failure_vals = analysis_df.loc[analysis_df[TARGET_COLUMN] == 1, sensor]

        normal_mean = float(normal_vals.mean()) if not normal_vals.empty else float("nan")
        failure_mean = float(failure_vals.mean()) if not failure_vals.empty else float("nan")
        normal_median = float(normal_vals.median()) if not normal_vals.empty else float("nan")
        failure_median = float(failure_vals.median()) if not failure_vals.empty else float("nan")
        normal_std = float(normal_vals.std()) if len(normal_vals) > 1 else 0.0
        failure_std = float(failure_vals.std()) if len(failure_vals) > 1 else 0.0

        mean_diff = failure_mean - normal_mean
        pct_diff = (
            (mean_diff / normal_mean) * 100.0
            if normal_mean not in (0.0,) and pd.notna(normal_mean)
            else float("nan")
        )

        rows.append(
            {
                "sensor": sensor,
                "normal_mean": normal_mean,
                "failure_mean": failure_mean,
                "mean_difference": mean_diff,
                "pct_difference": pct_diff,
                "normal_median": normal_median,
                "failure_median": failure_median,
                "normal_std": normal_std,
                "failure_std": failure_std,
            }
        )

    return pd.DataFrame(rows).set_index("sensor")


def run_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Run complete non-visual EDA summary combining dataset report and sensor stats."""
    _validate_analysis_dataframe(df)
    dataset_report = get_dataset_report(df)
    failure_dist = compute_failure_distribution(df)
    sensor_stats = compute_sensor_statistics(df)
    correlation_matrix = compute_sensor_correlation(df)
    group_comparison = compute_failure_vs_non_failure_stats(df)

    return {
        "dataset_report": dataset_report,
        "failure_distribution": failure_dist,
        "sensor_statistics": sensor_stats,
        "correlation_matrix": correlation_matrix,
        "failure_vs_non_failure": group_comparison,
        "analyzed_columns": [*SENSOR_COLUMNS, TARGET_COLUMN],
        "excluded_columns": [
            col
            for col in df.columns
            if col not in SENSOR_COLUMNS and col != TARGET_COLUMN
        ],
    }


def _prepare_output_path(output_path: Union[str, Path]) -> Path:
    """Ensure parent directory exists and return resolved Path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_machine_failure_distribution(
    df: pd.DataFrame,
    output_path: Union[str, Path],
) -> Path:
    """Save a static Seaborn/Matplotlib count plot for Machine failure."""
    analysis_df = select_sensor_analysis_columns(df)
    save_path = _prepare_output_path(output_path)
    dist = compute_failure_distribution(analysis_df)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 5))

    order = [0, 1]
    counts = [dist["non_failure_count"], dist["failure_count"]]
    labels = [FAILURE_LABELS[val] for val in order]
    colors = [FAILURE_PALETTE[val] for val in order]

    bars = ax.bar(labels, counts, color=colors, edgecolor="#222222", width=0.55)
    total = dist["total_records"]
    for bar, count in zip(bars, counts):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{count:,} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Machine Failure Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Record Count")
    ax.set_xlabel("Operating Outcome")
    ax.set_ylim(0, max(counts) * 1.15 if max(counts) > 0 else 1)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_sensor_distribution(
    df: pd.DataFrame,
    column: str,
    output_path: Union[str, Path],
    title: str | None = None,
    color: str = "#1f77b4",
) -> Path:
    """Save a histogram + KDE and boxplot summary for one operational sensor."""
    if column not in SENSOR_COLUMNS:
        raise ValueError(
            f"Unsupported sensor column '{column}'. Must be one of: {SENSOR_COLUMNS}"
        )

    analysis_df = select_sensor_analysis_columns(df)
    save_path = _prepare_output_path(output_path)
    series = analysis_df[column]

    sns.set_theme(style="whitegrid")
    fig, (ax_box, ax_hist) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(8, 5.5),
        sharex=True,
        gridspec_kw={"height_ratios": (0.22, 0.78)},
    )

    sns.boxplot(x=series, ax=ax_box, color=color, fliersize=3)
    ax_box.set(xlabel="")
    ax_box.set_title(title or f"{column} Distribution", fontsize=13, fontweight="bold")

    sns.histplot(series, kde=True, bins=35, ax=ax_hist, color=color, alpha=0.65)
    mean_val = float(series.mean())
    median_val = float(series.median())
    ax_hist.axvline(mean_val, color="#111111", linestyle="--", linewidth=1.4, label=f"Mean: {mean_val:.2f}")
    ax_hist.axvline(median_val, color="#d62728", linestyle=":", linewidth=1.6, label=f"Median: {median_val:.2f}")
    ax_hist.set_xlabel(column)
    ax_hist.set_ylabel("Frequency")
    ax_hist.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_all_sensor_distributions(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
) -> dict[str, Path]:
    """Generate and save individual distribution charts for all five sensors."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    for spec in SENSOR_PLOT_SPECS:
        path = plot_sensor_distribution(
            df=df,
            column=spec["column"],
            output_path=out_dir / spec["filename"],
            title=spec["title"],
            color=spec["color"],
        )
        generated[spec["column"]] = path

    return generated


def plot_correlation_heatmap(
    df: pd.DataFrame,
    output_path: Union[str, Path],
) -> Path:
    """Save a Seaborn correlation heatmap for the five sensors and Machine failure."""
    corr = compute_sensor_correlation(df)
    save_path = _prepare_output_path(output_path)

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap: Operational Sensors & Machine Failure",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_sensor_comparison_by_failure(
    df: pd.DataFrame,
    output_path: Union[str, Path],
) -> Path:
    """Save a multi-panel boxplot comparing sensors between non-failure and failure rows."""
    analysis_df = select_sensor_analysis_columns(df).copy()
    save_path = _prepare_output_path(output_path)
    analysis_df["Status"] = analysis_df[TARGET_COLUMN].map(FAILURE_LABELS)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(15, 9))
    flat_axes = axes.flatten()

    palette = {
        FAILURE_LABELS[0]: FAILURE_PALETTE[0],
        FAILURE_LABELS[1]: FAILURE_PALETTE[1],
    }

    for idx, sensor in enumerate(SENSOR_COLUMNS):
        ax = flat_axes[idx]
        sns.boxplot(
            data=analysis_df,
            x="Status",
            y=sensor,
            hue="Status",
            palette=palette,
            legend=False,
            ax=ax,
            fliersize=2.5,
        )
        ax.set_title(sensor, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(sensor)

    flat_axes[-1].axis("off")
    fig.suptitle(
        "Operational Sensor Comparison: Non-Failure vs. Failure Records",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_all_static_figures(
    df: pd.DataFrame,
    output_dir: Union[str, Path] = "reports/figures",
) -> dict[str, Path]:
    """Generate and save all static EDA figures into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {
        "machine_failure_distribution": plot_machine_failure_distribution(
            df, out_dir / "01_machine_failure_distribution.png"
        )
    }
    sensor_paths = plot_all_sensor_distributions(df, out_dir)
    outputs.update(sensor_paths)
    outputs["correlation_heatmap"] = plot_correlation_heatmap(
        df, out_dir / "07_sensor_correlation_heatmap.png"
    )
    outputs["sensor_comparison_by_failure"] = plot_sensor_comparison_by_failure(
        df, out_dir / "08_sensor_comparison_by_failure.png"
    )
    return outputs


def create_plotly_failure_distribution(df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly bar chart for Machine failure distribution."""
    dist = compute_failure_distribution(df)
    labels = [FAILURE_LABELS[0], FAILURE_LABELS[1]]
    counts = [dist["non_failure_count"], dist["failure_count"]]
    percentages = [dist["non_failure_percentage"], dist["failure_percentage"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker_color=[FAILURE_PALETTE[0], FAILURE_PALETTE[1]],
                text=[f"{c:,} ({p:.2f}%)" for c, p in zip(counts, percentages)],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Machine Failure Class Distribution (Interactive)",
        xaxis_title="Operating Outcome",
        yaxis_title="Record Count",
        template="plotly_white",
    )
    return fig


def create_plotly_sensor_distributions(df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly histograms for all five operational sensors."""
    analysis_df = select_sensor_analysis_columns(df)
    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=[spec["title"] for spec in SENSOR_PLOT_SPECS],
    )

    for idx, spec in enumerate(SENSOR_PLOT_SPECS):
        row = (idx // 3) + 1
        col = (idx % 3) + 1
        fig.add_trace(
            go.Histogram(
                x=analysis_df[spec["column"]],
                nbinsx=35,
                name=spec["column"],
                marker_color=spec["color"],
                opacity=0.8,
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        title="Operational Sensor Distributions (Interactive)",
        height=650,
        showlegend=False,
        template="plotly_white",
    )
    return fig


def create_plotly_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly heatmap of sensor and Machine failure correlations."""
    corr = compute_sensor_correlation(df)
    labels = list(corr.columns)
    values = corr.values.round(3)

    fig = go.Figure(
        data=go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=-1.0,
            zmax=1.0,
            text=values,
            texttemplate="%{text:.3f}",
        )
    )
    fig.update_layout(
        title="Operational Sensors & Machine Failure Correlation (Interactive)",
        height=550,
        template="plotly_white",
    )
    return fig


def create_plotly_sensor_comparison(df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly box plots comparing failure vs. non-failure sensors."""
    analysis_df = select_sensor_analysis_columns(df)
    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=list(SENSOR_COLUMNS),
    )

    for idx, sensor in enumerate(SENSOR_COLUMNS):
        row = (idx // 3) + 1
        col = (idx % 3) + 1
        for status_val in (0, 1):
            subset = analysis_df.loc[analysis_df[TARGET_COLUMN] == status_val, sensor]
            fig.add_trace(
                go.Box(
                    y=subset,
                    name=FAILURE_LABELS[status_val],
                    marker_color=FAILURE_PALETTE[status_val],
                    legendgroup=FAILURE_LABELS[status_val],
                    showlegend=(idx == 0),
                ),
                row=row,
                col=col,
            )

    fig.update_layout(
        title="Sensor Comparison: Non-Failure vs. Failure Records (Interactive)",
        height=680,
        template="plotly_white",
    )
    return fig
