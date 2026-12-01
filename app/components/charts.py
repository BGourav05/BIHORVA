
"""Reusable Plotly chart components for the BIHORVA dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st


def render_histogram(
    data: pd.DataFrame,
    column: str,
    title: str | None = None,
    color: str | None = None,
) -> None:
    """Render a sensor-value distribution histogram."""

    fig = px.histogram(
        data,
        x=column,
        color=color,
        title=title or f"Distribution of {column}",
        marginal="box",
        opacity=0.85,
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title=column,
        yaxis_title="Record Count",
        legend_title_text="",
    )

    st.plotly_chart(fig, use_container_width=True)


def render_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "Sensor Relationship",
) -> None:
    """Render a scatter plot for two sensor variables."""

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        title=title,
        opacity=0.7,
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title=x,
        yaxis_title=y,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_bar_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
) -> None:
    """Render a bar chart."""

    fig = px.bar(
        data,
        x=x,
        y=y,
        color=color,
        title=title,
        text_auto=".2s",
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title=x,
        yaxis_title=y,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_correlation_heatmap(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    title: str = "Sensor Correlation Matrix",
) -> None:
    """Render a correlation heatmap for numeric columns."""

    numeric_data = data.select_dtypes(include="number")

    if columns:
        numeric_data = numeric_data[columns]

    correlation = numeric_data.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title,
        aspect="auto",
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)


def render_box_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
) -> None:
    """Render a box plot for comparing sensor measurements."""

    fig = px.box(
        data,
        x=x,
        y=y,
        title=title,
        points="outliers",
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title=x,
        yaxis_title=y,
    )

    st.plotly_chart(fig, use_container_width=True)
