"""Unit tests for src.models.train_failure_model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import build_features
from src.models.train_failure_model import (
    EXPERIMENT_A_FEATURES,
    EXPERIMENT_A_NAME,
    EXPERIMENT_B_FEATURES,
    EXPERIMENT_B_NAME,
    FORBIDDEN_COLUMNS,
    analyze_thresholds_on_training_cv,
    build_model_registry,
    compute_scale_pos_weight,
    evaluate_binary_classifier,
    run_failure_experiments,
    select_experiment_features,
    split_dataset_stratified,
    train_single_model,
    validate_target_series,
)


def _make_synthetic_engineered_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic dataset with realistic sensor & failure patterns."""
    rng = np.random.default_rng(seed)
    air_temp = rng.normal(300.0, 2.0, size=n_rows)
    process_temp = air_temp + rng.normal(10.0, 1.0, size=n_rows)
    rpm = rng.normal(1500.0, 150.0, size=n_rows).clip(1100.0, 2500.0)
    torque = rng.normal(40.0, 10.0, size=n_rows).clip(10.0, 75.0)
    tool_wear = rng.uniform(0.0, 240.0, size=n_rows)

    # Inject minority failure cases (~15% for clean small-sample CV testing)
    n_failures = max(12, int(n_rows * 0.15))
    target = np.zeros(n_rows, dtype=int)
    failure_idx = rng.choice(n_rows, size=n_failures, replace=False)
    target[failure_idx] = 1
    torque[failure_idx] += 15.0
    tool_wear[failure_idx] += 40.0
    process_temp[failure_idx] -= 1.2

    raw_df = pd.DataFrame(
        {
            "UDI": np.arange(1, n_rows + 1),
            "Product ID": [f"M{10000 + i}" for i in range(n_rows)],
            "Type": rng.choice(["L", "M", "H"], size=n_rows),
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Machine failure": target,
            "TWF": target,
            "HDF": np.zeros(n_rows, dtype=int),
            "PWF": np.zeros(n_rows, dtype=int),
            "OSF": np.zeros(n_rows, dtype=int),
            "RNF": np.zeros(n_rows, dtype=int),
        }
    )
    return build_features(raw_df)


def test_split_dataset_stratified_and_reproducible() -> None:
    """Stratified split maintains class ratios, test_size=0.20, and disjoint indices."""
    df = _make_synthetic_engineered_df(100)
    X = select_experiment_features(df, EXPERIMENT_B_NAME)
    y = validate_target_series(df)

    split1 = split_dataset_stratified(X, y, test_size=0.20, random_state=42)
    split2 = split_dataset_stratified(X, y, test_size=0.20, random_state=42)

    assert len(split1.X_train) == 80
    assert len(split1.X_test) == 20
    assert set(split1.X_train.index).isdisjoint(set(split1.X_test.index))
    assert split1.y_train.mean() == pytest.approx(y.mean(), abs=0.02)
    assert split1.y_test.mean() == pytest.approx(y.mean(), abs=0.02)
    pd.testing.assert_frame_equal(split1.X_train, split2.X_train)
    pd.testing.assert_frame_equal(split1.X_test, split2.X_test)


def test_select_experiment_features_excludes_forbidden_columns() -> None:
    """Experiment A uses 5 sensors; Experiment B uses 9 features; no IDs or subtypes."""
    df = _make_synthetic_engineered_df(60)

    X_a = select_experiment_features(df, EXPERIMENT_A_NAME)
    X_b = select_experiment_features(df, EXPERIMENT_B_NAME)

    assert list(X_a.columns) == list(EXPERIMENT_A_FEATURES)
    assert len(X_a.columns) == 5
    assert list(X_b.columns) == list(EXPERIMENT_B_FEATURES)
    assert len(X_b.columns) == 9

    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in X_a.columns
        assert forbidden not in X_b.columns


def test_validate_target_series_rejects_invalid_targets() -> None:
    """Target validation rejects missing column, NaNs, non-binary, and single-class targets."""
    df = _make_synthetic_engineered_df(40)

    with pytest.raises(ValueError, match="missing"):
        validate_target_series(df.drop(columns=["Machine failure"]))

    df_nan = df.copy()
    df_nan.loc[0, "Machine failure"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        validate_target_series(df_nan)

    df_bad = df.copy()
    df_bad.loc[0, "Machine failure"] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_target_series(df_bad)

    df_single = df.copy()
    df_single["Machine failure"] = 0
    with pytest.raises(ValueError, match="both classes"):
        validate_target_series(df_single)


def test_model_registry_and_no_test_leakage_in_scaler_or_weights() -> None:
    """Logistic Regression uses StandardScaler fit only on X_train; trees are unscaled."""
    df = _make_synthetic_engineered_df(100)
    X = select_experiment_features(df, EXPERIMENT_B_NAME)
    y = validate_target_series(df)
    split = split_dataset_stratified(X, y, test_size=0.20, random_state=42)

    # Shift X_test dramatically to prove StandardScaler does NOT observe X_test
    X_test_shifted = split.X_test + 10000.0

    registry = build_model_registry(split.y_train, random_state=42)
    lr_pipeline = registry["logistic_regression"]
    assert isinstance(lr_pipeline, Pipeline)
    assert isinstance(lr_pipeline.named_steps["scaler"], StandardScaler)
    assert not isinstance(registry["random_forest"], Pipeline)
    xgb_pipeline = registry["xgboost"]
    assert "scaler" not in xgb_pipeline.named_steps

    expected_spw = compute_scale_pos_weight(split.y_train)
    assert xgb_pipeline.named_steps["classifier"].get_params()["scale_pos_weight"] == pytest.approx(expected_spw)

    fitted_lr = train_single_model(lr_pipeline, split.X_train, split.y_train)
    scaler_mean = fitted_lr.named_steps["scaler"].mean_
    np.testing.assert_allclose(scaler_mean, split.X_train.mean().to_numpy())

    # Prediction shapes and ranges remain valid on shifted test set
    probs = fitted_lr.predict_proba(X_test_shifted)[:, 1]
    preds = fitted_lr.predict(X_test_shifted)
    assert probs.shape == (len(X_test_shifted),)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert set(np.unique(preds)).issubset({0, 1})


def test_evaluate_binary_classifier_metrics() -> None:
    """Evaluation metrics compute exact confusion matrix, precision, recall, F1, and AUCs."""
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.3])

    metrics = evaluate_binary_classifier(y_true, y_prob, threshold=0.50)

    # Predictions at 0.50 -> [0, 0, 1, 0, 1, 0] => TN=3, FP=1, FN=1, TP=1
    cm = metrics["confusion_matrix"]
    assert cm["tn"] == 3
    assert cm["fp"] == 1
    assert cm["fn"] == 1
    assert cm["tp"] == 1
    assert metrics["minority_class"]["precision"] == pytest.approx(0.5)
    assert metrics["minority_class"]["recall"] == pytest.approx(0.5)
    assert metrics["minority_class"]["f1_score"] == pytest.approx(0.5)
    assert metrics["minority_class"]["support"] == 2
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_threshold_analysis_uses_training_cv_only() -> None:
    """Threshold analysis runs Stratified K-Fold CV strictly on X_train/y_train."""
    df = _make_synthetic_engineered_df(100)
    X = select_experiment_features(df, EXPERIMENT_A_NAME)
    y = validate_target_series(df)
    split = split_dataset_stratified(X, y, test_size=0.20, random_state=42)
    registry = build_model_registry(split.y_train, random_state=42)

    result = analyze_thresholds_on_training_cv(
        registry["logistic_regression"],
        split.X_train,
        split.y_train,
        thresholds=(0.3, 0.5, 0.7),
        n_splits=3,
    )

    assert result["cv_folds"] == 3
    assert result["best_f1_threshold"] in (0.3, 0.5, 0.7)
    assert len(result["threshold_table"]) == 3


def test_run_failure_experiments_saves_artifacts_and_reports(tmp_path: Path) -> None:
    """End-to-end experiment runner trains all 6 models and saves artifacts & reports."""
    df = _make_synthetic_engineered_df(120)
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "evaluation"

    summary = run_failure_experiments(
        df=df,
        models_dir=models_dir,
        evaluation_dir=eval_dir,
        test_size=0.20,
        random_state=42,
    )

    assert summary["split_summary"]["train_records"] == 96
    assert summary["split_summary"]["test_records"] == 24
    assert (models_dir / "best_failure_model.joblib").exists()
    assert (models_dir / "failure_model_metadata.json").exists()
    assert (models_dir / "exp_a_logistic_regression_pipeline.joblib").exists()
    assert (models_dir / "exp_a_random_forest.joblib").exists()
    assert (models_dir / "exp_a_xgboost.joblib").exists()
    assert (models_dir / "exp_b_logistic_regression_pipeline.joblib").exists()
    assert (models_dir / "exp_b_random_forest.joblib").exists()
    assert (models_dir / "exp_b_xgboost.joblib").exists()
    assert (eval_dir / "failure_model_comparison.csv").exists()
    assert (eval_dir / "failure_model_experiments.json").exists()

    comp_df = pd.read_csv(eval_dir / "failure_model_comparison.csv")
    assert len(comp_df) == 6
