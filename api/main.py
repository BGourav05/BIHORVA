"""BIHORVA REST API connecting Next.js to the ML, EDA, and SHAP engine."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from src.analysis.eda import (
    SENSOR_COLUMNS,
    compute_failure_distribution,
    compute_failure_vs_non_failure_stats,
    compute_sensor_correlation,
    compute_sensor_statistics,
)
from src.data.loader import load_dataset
from src.features.build_features import REQUIRED_SENSOR_COLUMNS
from src.models.explain import (
    calculate_shap_values,
    get_global_feature_importance,
)
from src.models.predict import (
    load_prediction_artifacts,
    predict_machine_health,
)

# -------------------- PROJECT CONFIGURATION --------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
MODELS_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

ALLOWED_FIGURES: frozenset[str] = frozenset(
    {
        "01_machine_failure_distribution.png",
        "02_air_temperature_distribution.png",
        "03_process_temperature_distribution.png",
        "04_rotational_speed_distribution.png",
        "05_torque_distribution.png",
        "06_tool_wear_distribution.png",
        "07_sensor_correlation_heatmap.png",
        "08_sensor_comparison_by_failure.png",
        "shap_summary.png",
        "shap_waterfall.png",
    }
)

_default_origins = "http://localhost:3000,http://127.0.0.1:3000"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("BIHORVA_CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

# -------------------- FASTAPI APPLICATION --------------------

app = FastAPI(
    title="BIHORVA API",
    description=(
        "Intelligent Industrial Operations and "
        "Predictive Maintenance Platform"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- REQUEST SCHEMA --------------------

class SensorInput(BaseModel):
    """Five raw industrial sensor measurements."""

    model_config = ConfigDict(extra="forbid")

    air_temperature: float = Field(
        gt=0.0,
        le=1000.0,
        allow_inf_nan=False,
        description="Air temperature in Kelvin (> 0 K)",
    )
    process_temperature: float = Field(
        gt=0.0,
        le=1500.0,
        allow_inf_nan=False,
        description="Process temperature in Kelvin (> 0 K)",
    )
    rotational_speed: float = Field(
        ge=0.0,
        le=20000.0,
        allow_inf_nan=False,
        description="Rotational speed in RPM (>= 0)",
    )
    torque: float = Field(
        ge=0.0,
        le=500.0,
        allow_inf_nan=False,
        description="Torque in Nm (>= 0)",
    )
    tool_wear: float = Field(
        ge=0.0,
        le=2000.0,
        allow_inf_nan=False,
        description="Tool wear in minutes (>= 0)",
    )


def _sensor_input_to_df(input_data: SensorInput) -> pd.DataFrame:
    """Convert validated Pydantic SensorInput into the 5-column AI4I DataFrame."""
    return pd.DataFrame(
        [
            {
                "Air temperature [K]": input_data.air_temperature,
                "Process temperature [K]": input_data.process_temperature,
                "Rotational speed [rpm]": input_data.rotational_speed,
                "Torque [Nm]": input_data.torque,
                "Tool wear [min]": input_data.tool_wear,
            }
        ]
    )


def _read_json_file(path: Path) -> dict[str, Any]:
    """Read a JSON artifact file or raise 503 if missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# -------------------- CACHED DATA & ANALYTICS --------------------

@lru_cache(maxsize=1)
def get_dataset() -> pd.DataFrame:
    """Load and cache the validated benchmark dataset."""
    return load_dataset(DATA_PATH)


@lru_cache(maxsize=1)
def _compute_cached_monitoring() -> dict[str, Any]:
    """Compute and cache real EDA statistics, distributions, and correlations."""
    df = get_dataset()
    distribution = compute_failure_distribution(df)
    sensor_stats_df = compute_sensor_statistics(df)
    corr_df = compute_sensor_correlation(df)
    comparison_df = compute_failure_vs_non_failure_stats(df)

    sensor_statistics = [
        {
            "sensor": str(sensor),
            "count": int(row["count"]),
            "mean": float(row["mean"]),
            "std": float(row["std"]),
            "min": float(row["min"]),
            "q25": float(row["25%"]),
            "median": float(row["50%"]),
            "q75": float(row["75%"]),
            "max": float(row["max"]),
            "iqr": float(row["iqr"]),
            "skew": float(row["skew"]),
        }
        for sensor, row in sensor_stats_df.iterrows()
    ]

    failure_comparison = [
        {
            "sensor": str(sensor),
            "normal_mean": float(row["normal_mean"]),
            "failure_mean": float(row["failure_mean"]),
            "mean_difference": float(row["mean_difference"]),
            "pct_difference": float(row["pct_difference"]),
            "normal_median": float(row["normal_median"]),
            "failure_median": float(row["failure_median"]),
            "normal_std": float(row["normal_std"]),
            "failure_std": float(row["failure_std"]),
        }
        for sensor, row in comparison_df.iterrows()
    ]

    histograms: dict[str, list[dict[str, Any]]] = {}
    healthy_mask = df["Machine failure"] == 0
    failure_mask = df["Machine failure"] == 1

    for sensor in SENSOR_COLUMNS:
        values = df[sensor].to_numpy(dtype=float)
        _, bin_edges = np.histogram(values, bins=18)
        healthy_counts, _ = np.histogram(
            df.loc[healthy_mask, sensor].to_numpy(dtype=float),
            bins=bin_edges,
        )
        failure_counts, _ = np.histogram(
            df.loc[failure_mask, sensor].to_numpy(dtype=float),
            bins=bin_edges,
        )
        histograms[sensor] = [
            {
                "bin_start": float(bin_edges[i]),
                "bin_end": float(bin_edges[i + 1]),
                "label": f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}",
                "healthy_count": int(healthy_counts[i]),
                "failure_count": int(failure_counts[i]),
                "total_count": int(healthy_counts[i] + failure_counts[i]),
            }
            for i in range(len(bin_edges) - 1)
        ]

    corr_labels = [str(col) for col in corr_df.columns]
    corr_matrix = [
        [round(float(val), 4) for val in row]
        for row in corr_df.to_numpy(dtype=float)
    ]

    return {
        "dataset": "UCI AI4I 2020 Predictive Maintenance",
        "failure_distribution": distribution,
        "sensor_statistics": sensor_statistics,
        "failure_comparison": failure_comparison,
        "histograms": histograms,
        "correlation": {
            "labels": corr_labels,
            "matrix": corr_matrix,
        },
    }


@lru_cache(maxsize=1)
def _compute_cached_anomaly_overview() -> dict[str, Any]:
    """Run Isolation Forest inference over the benchmark dataset for overview analytics."""
    df = get_dataset()
    metadata = _read_json_file(MODELS_DIR / "anomaly_model_metadata.json")
    experiments = _read_json_file(EVALUATION_DIR / "anomaly_model_experiments.json")

    scored = predict_machine_health(
        df.loc[:, list(REQUIRED_SENSOR_COLUMNS)],
        models_dir=MODELS_DIR,
    )

    combined = df.copy()
    combined["failure_probability"] = scored["failure_probability"].to_numpy()
    combined["failure_prediction"] = scored["failure_prediction"].to_numpy()
    combined["anomaly_score"] = scored["anomaly_score"].to_numpy()
    combined["anomaly_prediction"] = scored["anomaly_prediction"].to_numpy()

    scores = combined["anomaly_score"].to_numpy(dtype=float)
    anomaly_mask = combined["anomaly_prediction"] == 1
    failure_mask = combined["Machine failure"] == 1

    _, bin_edges = np.histogram(scores, bins=18)
    normal_hist, _ = np.histogram(
        scores[~failure_mask],
        bins=bin_edges,
    )
    failure_hist, _ = np.histogram(
        scores[failure_mask],
        bins=bin_edges,
    )

    score_histogram = [
        {
            "bin_start": float(bin_edges[i]),
            "bin_end": float(bin_edges[i + 1]),
            "label": f"{bin_edges[i]:.3f}",
            "non_failure_count": int(normal_hist[i]),
            "failure_count": int(failure_hist[i]),
        }
        for i in range(len(bin_edges) - 1)
    ]

    top_rows = combined.sort_values("anomaly_score", ascending=False).head(12)
    top_anomalous_records = [
        {
            "udi": int(row["UDI"]),
            "product_id": str(row["Product ID"]),
            "air_temperature": float(row["Air temperature [K]"]),
            "process_temperature": float(row["Process temperature [K]"]),
            "rotational_speed": float(row["Rotational speed [rpm]"]),
            "torque": float(row["Torque [Nm]"]),
            "tool_wear": float(row["Tool wear [min]"]),
            "anomaly_score": float(row["anomaly_score"]),
            "anomaly_prediction": int(row["anomaly_prediction"]),
            "failure_probability": float(row["failure_probability"]),
            "actual_machine_failure": int(row["Machine failure"]),
        }
        for _, row in top_rows.iterrows()
    ]

    flagged_count = int(anomaly_mask.sum())
    total_records = int(len(combined))

    return {
        "metadata": metadata,
        "evaluation": experiments,
        "dataset_anomaly_summary": {
            "total_records": total_records,
            "flagged_anomalies": flagged_count,
            "normal_operating_records": total_records - flagged_count,
            "flagged_percentage": round((flagged_count / total_records) * 100.0, 2),
            "score_min": float(np.min(scores)),
            "score_median": float(np.median(scores)),
            "score_mean": float(np.mean(scores)),
            "score_p95": float(np.percentile(scores, 95)),
            "score_max": float(np.max(scores)),
            "overlap_with_failures": {
                "anomalous_and_failure": int((anomaly_mask & failure_mask).sum()),
                "anomalous_without_failure": int((anomaly_mask & ~failure_mask).sum()),
                "failure_not_flagged": int((~anomaly_mask & failure_mask).sum()),
            },
        },
        "score_histogram": score_histogram,
        "top_anomalous_records": top_anomalous_records,
    }


# -------------------- BASIC ROUTES --------------------

@app.get("/")
def root() -> dict[str, Any]:
    return {
        "application": "BIHORVA",
        "description": "Industrial Intelligence API",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    dataset_ready = DATA_PATH.exists()
    models_ready = (
        (MODELS_DIR / "best_failure_model.joblib").exists()
        and (MODELS_DIR / "isolation_forest_model.joblib").exists()
        and (MODELS_DIR / "failure_model_metadata.json").exists()
        and (MODELS_DIR / "anomaly_model_metadata.json").exists()
    )
    return {
        "status": "healthy" if (dataset_ready and models_ready) else "degraded",
        "service": "BIHORVA API",
        "dataset_ready": dataset_ready,
        "models_ready": models_ready,
    }


# -------------------- DATASET & EDA ROUTES --------------------

@app.get("/api/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    try:
        df = get_dataset()
        distribution = compute_failure_distribution(df)

        return {
            "dataset": "UCI AI4I 2020 Predictive Maintenance",
            "records": distribution["total_records"],
            "columns": len(df.columns),
            "healthy_records": distribution["non_failure_count"],
            "failure_records": distribution["failure_count"],
            "healthy_percentage": distribution["non_failure_percentage"],
            "failure_percentage": distribution["failure_percentage"],
            "sensor_columns": list(REQUIRED_SENSOR_COLUMNS),
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Dataset file is unavailable.",
        ) from exc


@app.get("/api/eda/monitoring")
def eda_monitoring() -> dict[str, Any]:
    try:
        return _compute_cached_monitoring()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Dataset file is unavailable.",
        ) from exc


# -------------------- MODEL STATUS & ANOMALY OVERVIEW --------------------

@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    try:
        artifacts = load_prediction_artifacts(MODELS_DIR)
        failure_experiments = _read_json_file(
            EVALUATION_DIR / "failure_model_experiments.json"
        )
        anomaly_experiments = _read_json_file(
            EVALUATION_DIR / "anomaly_model_experiments.json"
        )
        return {
            "failure_model": {
                "status": "loaded",
                "metadata": artifacts["failure_metadata"],
                "validation_threshold": artifacts["failure_threshold"],
                "experiments": failure_experiments.get("experiments", {}),
                "split_summary": failure_experiments.get("split_summary", {}),
            },
            "anomaly_model": {
                "status": "loaded",
                "metadata": artifacts["anomaly_metadata"],
                "experiments": anomaly_experiments.get("experiments", {}),
                "split_summary": anomaly_experiments.get("split_summary", {}),
            },
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required model metadata or evaluation files are unavailable.",
        ) from exc


@app.get("/api/anomaly/overview")
def anomaly_overview() -> dict[str, Any]:
    try:
        return _compute_cached_anomaly_overview()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required anomaly model artifacts or dataset are unavailable.",
        ) from exc


# -------------------- MACHINE HEALTH PREDICTION --------------------

@app.post("/api/predict")
def predict_machine(input_data: SensorInput) -> dict[str, Any]:
    sensor_data = _sensor_input_to_df(input_data)

    try:
        result = predict_machine_health(
            sensor_data,
            models_dir=MODELS_DIR,
        )

        prediction = result.iloc[0]

        return {
            "failure_probability": float(prediction["failure_probability"]),
            "failure_threshold": float(prediction["failure_threshold"]),
            "failure_prediction": int(prediction["failure_prediction"]),
            "failure_status": str(prediction["failure_status"]),
            "anomaly_score": float(prediction["anomaly_score"]),
            "anomaly_prediction": int(prediction["anomaly_prediction"]),
            "anomaly_status": str(prediction["anomaly_status"]),
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required ML model artifacts are unavailable.",
        ) from exc


# -------------------- EXPLAINABLE AI (SHAP) --------------------

@app.get("/api/explain/global")
def explain_global() -> dict[str, Any]:
    try:
        importance_df = get_global_feature_importance(MODELS_DIR)
        metadata = _read_json_file(MODELS_DIR / "failure_model_metadata.json")
        return {
            "model_type": "RandomForestClassifier",
            "selected_experiment": metadata.get("selected_experiment"),
            "validation_threshold": float(
                metadata.get("validation_best_f1_threshold", 0.60)
            ),
            "feature_importance": [
                {
                    "feature": str(row["feature"]),
                    "importance": float(row["importance"]),
                    "importance_pct": round(float(row["importance"]) * 100.0, 2),
                }
                for _, row in importance_df.iterrows()
            ],
            "figures": {
                "shap_summary_url": (
                    "/api/figures/shap_summary.png"
                    if (FIGURES_DIR / "shap_summary.png").exists()
                    else None
                ),
                "shap_waterfall_url": (
                    "/api/figures/shap_waterfall.png"
                    if (FIGURES_DIR / "shap_waterfall.png").exists()
                    else None
                ),
            },
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required explainability artifacts are unavailable.",
        ) from exc


@app.post("/api/explain/predict")
def explain_prediction(input_data: SensorInput) -> dict[str, Any]:
    sensor_data = _sensor_input_to_df(input_data)

    try:
        pred_df = predict_machine_health(sensor_data, models_dir=MODELS_DIR)
        shap_result = calculate_shap_values(sensor_data, models_dir=MODELS_DIR)

        pred_row = pred_df.iloc[0]
        feature_names = shap_result["feature_names"]
        feature_values = shap_result["features"].iloc[0]
        shap_vals = shap_result["shap_values"][0]
        base_value = float(np.asarray(shap_result["base_values"]).reshape(-1)[0])

        contributions = [
            {
                "feature": str(name),
                "value": float(feature_values[name]),
                "shap_value": float(shap_val),
                "abs_shap_value": float(abs(shap_val)),
                "direction": (
                    "increases_risk" if float(shap_val) >= 0.0 else "reduces_risk"
                ),
            }
            for name, shap_val in zip(feature_names, shap_vals)
        ]
        contributions.sort(key=lambda item: item["abs_shap_value"], reverse=True)

        return {
            "failure_probability": float(pred_row["failure_probability"]),
            "failure_threshold": float(pred_row["failure_threshold"]),
            "failure_prediction": int(pred_row["failure_prediction"]),
            "failure_status": str(pred_row["failure_status"]),
            "anomaly_score": float(pred_row["anomaly_score"]),
            "anomaly_prediction": int(pred_row["anomaly_prediction"]),
            "anomaly_status": str(pred_row["anomaly_status"]),
            "base_value": base_value,
            "contributions": contributions,
        }
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Required explainability artifacts are unavailable.",
        ) from exc


@app.get("/api/figures/{figure_name}")
def get_figure(figure_name: str) -> FileResponse:
    """Serve allowlisted PNG visualization figures from reports/figures/."""
    if figure_name not in ALLOWED_FIGURES:
        raise HTTPException(
            status_code=404,
            detail="Requested figure is not available.",
        )

    target = (FIGURES_DIR / figure_name).resolve()
    if not target.exists() or target.parent != FIGURES_DIR.resolve():
        raise HTTPException(
            status_code=404,
            detail="Figure file not found on disk.",
        )

    return FileResponse(target, media_type="image/png")
