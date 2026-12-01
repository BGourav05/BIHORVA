export interface HealthResponse {
  status: "healthy" | "degraded";
  service: string;
  dataset_ready: boolean;
  models_ready: boolean;
}

export interface DatasetSummary {
  dataset: string;
  records: number;
  columns: number;
  healthy_records: number;
  failure_records: number;
  healthy_percentage: number;
  failure_percentage: number;
  sensor_columns: string[];
}

export interface SensorInputPayload {
  air_temperature: number;
  process_temperature: number;
  rotational_speed: number;
  torque: number;
  tool_wear: number;
}

export interface PredictionResponse {
  failure_probability: number;
  failure_threshold: number;
  failure_prediction: number;
  failure_status: string;
  anomaly_score: number;
  anomaly_prediction: number;
  anomaly_status: string;
}

export interface SensorStatRow {
  sensor: string;
  count: number;
  mean: number;
  std: number;
  min: number;
  q25: number;
  median: number;
  q75: number;
  max: number;
  iqr: number;
  skew: number;
}

export interface FailureComparisonRow {
  sensor: string;
  normal_mean: number;
  failure_mean: number;
  mean_difference: number;
  pct_difference: number;
  normal_median: number;
  failure_median: number;
  normal_std: number;
  failure_std: number;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  label: string;
  healthy_count: number;
  failure_count: number;
  total_count: number;
}

export interface EdaMonitoringResponse {
  dataset: string;
  failure_distribution: {
    total_records: number;
    non_failure_count: number;
    failure_count: number;
    non_failure_percentage: number;
    failure_percentage: number;
    imbalance_ratio: number;
  };
  sensor_statistics: SensorStatRow[];
  failure_comparison: FailureComparisonRow[];
  histograms: Record<string, HistogramBin[]>;
  correlation: {
    labels: string[];
    matrix: number[][];
  };
}

export interface ModelsStatusResponse {
  failure_model: {
    status: string;
    validation_threshold: number;
    metadata: {
      selection_criterion: string;
      selected_experiment: string;
      selected_model: string;
      features: string[];
      validation_best_f1_threshold: number;
      oof_cv_pr_auc: number;
      test_pr_auc: number;
      test_roc_auc: number;
      test_f1_default_0_5: number;
      test_f1_at_val_threshold: number;
    };
    split_summary: {
      total_records: number;
      train_records: number;
      test_records: number;
      train_failure_count: number;
      test_failure_count: number;
    };
  };
  anomaly_model: {
    status: string;
    metadata: {
      model_type: string;
      selected_experiment: string;
      features: string[];
      training_population: string;
      contamination: string;
      score_convention: string;
      anomaly_label: string;
    };
    experiments: Record<
      string,
      {
        experiment: string;
        num_features: number;
        normal_training_records: number;
        test_records: number;
        failure_detection_rate: number;
        false_alarm_rate: number;
        precision: number;
        pr_auc: number;
        roc_auc: number;
        confusion_matrix: {
          tn: number;
          fp: number;
          fn: number;
          tp: number;
        };
      }
    >;
  };
}

export interface AnomalyRecord {
  udi: number;
  product_id: string;
  air_temperature: number;
  process_temperature: number;
  rotational_speed: number;
  torque: number;
  tool_wear: number;
  anomaly_score: number;
  anomaly_prediction: number;
  failure_probability: number;
  actual_machine_failure: number;
}

export interface AnomalyOverviewResponse {
  metadata: ModelsStatusResponse["anomaly_model"]["metadata"];
  evaluation: {
    split_summary: {
      train_records: number;
      test_records: number;
      train_normal_records: number;
      train_failure_records: number;
      test_failure_records: number;
    };
    experiments: ModelsStatusResponse["anomaly_model"]["experiments"];
  };
  dataset_anomaly_summary: {
    total_records: number;
    flagged_anomalies: number;
    normal_operating_records: number;
    flagged_percentage: number;
    score_min: number;
    score_median: number;
    score_mean: number;
    score_p95: number;
    score_max: number;
    overlap_with_failures: {
      anomalous_and_failure: number;
      anomalous_without_failure: number;
      failure_not_flagged: number;
    };
  };
  score_histogram: {
    bin_start: number;
    bin_end: number;
    label: string;
    non_failure_count: number;
    failure_count: number;
  }[];
  top_anomalous_records: AnomalyRecord[];
}

export interface GlobalFeatureImportanceItem {
  feature: string;
  importance: number;
  importance_pct: number;
}

export interface GlobalExplainResponse {
  model_type: string;
  selected_experiment: string;
  validation_threshold: number;
  feature_importance: GlobalFeatureImportanceItem[];
  figures: {
    shap_summary_url: string | null;
    shap_waterfall_url: string | null;
  };
}

export interface ShapContributionItem {
  feature: string;
  value: number;
  shap_value: number;
  abs_shap_value: number;
  direction: "increases_risk" | "reduces_risk";
}

export interface ExplainPredictionResponse extends PredictionResponse {
  base_value: number;
  contributions: ShapContributionItem[];
}
