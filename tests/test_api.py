"""Automated tests for FastAPI routes and schemas in api.main."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError

from api.main import (
    SensorInput,
    anomaly_overview,
    dataset_summary,
    eda_monitoring,
    explain_global,
    explain_prediction,
    get_figure,
    health_check,
    models_status,
    predict_machine,
    root,
)


def test_root_and_health_routes() -> None:
    root_res = root()
    assert root_res["application"] == "BIHORVA"
    assert root_res["status"] == "running"

    health_res = health_check()
    assert health_res["status"] == "healthy"
    assert health_res["dataset_ready"] is True
    assert health_res["models_ready"] is True


def test_dataset_summary_and_eda_monitoring() -> None:
    summary = dataset_summary()
    assert summary["records"] == 10000
    assert summary["healthy_records"] == 9661
    assert summary["failure_records"] == 339
    assert summary["failure_percentage"] == pytest.approx(3.39)

    monitoring = eda_monitoring()
    assert len(monitoring["sensor_statistics"]) == 5
    assert len(monitoring["failure_comparison"]) == 5
    assert len(monitoring["correlation"]["labels"]) == 6
    assert len(monitoring["histograms"]) == 5


def test_models_status_and_anomaly_overview() -> None:
    status = models_status()
    assert status["failure_model"]["validation_threshold"] == pytest.approx(0.60)
    assert status["failure_model"]["metadata"]["selected_model"] == "random_forest"
    assert status["anomaly_model"]["metadata"]["model_type"] == "IsolationForest"

    anomaly = anomaly_overview()
    assert anomaly["dataset_anomaly_summary"]["total_records"] == 10000
    assert len(anomaly["top_anomalous_records"]) == 12
    assert len(anomaly["score_histogram"]) == 18


def test_predict_and_explain_valid_sensor_input() -> None:
    payload = SensorInput(
        air_temperature=302.5,
        process_temperature=310.8,
        rotational_speed=1280.0,
        torque=64.0,
        tool_wear=210.0,
    )

    pred = predict_machine(payload)
    assert 0.0 <= pred["failure_probability"] <= 1.0
    assert pred["failure_threshold"] == pytest.approx(0.60)
    assert pred["failure_prediction"] in (0, 1)
    assert pred["anomaly_prediction"] in (0, 1)

    explained = explain_prediction(payload)
    assert explained["failure_probability"] == pytest.approx(pred["failure_probability"])
    assert len(explained["contributions"]) == 9
    assert sum(abs(c["shap_value"]) for c in explained["contributions"]) >= 0.0


def test_sensor_input_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        SensorInput(
            air_temperature=-10.0,
            process_temperature=310.0,
            rotational_speed=1500.0,
            torque=40.0,
            tool_wear=100.0,
        )

    with pytest.raises(ValidationError):
        SensorInput(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=-50.0,
            torque=40.0,
            tool_wear=100.0,
        )


def test_explain_global_and_figure_allowlist() -> None:
    global_res = explain_global()
    assert len(global_res["feature_importance"]) == 9
    assert global_res["figures"]["shap_summary_url"] == "/api/figures/shap_summary.png"
    assert global_res["figures"]["shap_waterfall_url"] == "/api/figures/shap_waterfall.png"

    fig_resp = get_figure("shap_summary.png")
    assert isinstance(fig_resp, FileResponse)

    with pytest.raises(HTTPException) as exc_info:
        get_figure("../models/best_failure_model.joblib")
    assert exc_info.value.status_code == 404
