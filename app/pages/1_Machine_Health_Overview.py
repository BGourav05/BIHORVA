
"""BIHORVA Machine Health Overview dashboard."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the BIHORVA project root available for imports.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_dataset
from src.analysis.eda import (
    SENSOR_COLUMNS,
    compute_failure_distribution,
    compute_sensor_statistics,
    compute_sensor_correlation,
    compute_failure_vs_non_failure_stats,
)
from app.components.charts import (
    render_histogram,
    render_scatter,
    render_correlation_heatmap,
    render_box_plot,
)

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
