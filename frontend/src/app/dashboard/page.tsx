"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { FailureSplitChart } from "@/components/DataCharts";
import { ErrorPanel, LoadingPanel, MetricCard } from "@/components/MetricCard";
import {
  fetchDatasetSummary,
  fetchEdaMonitoring,
  fetchModelsStatus,
} from "@/lib/api";
import type {
  DatasetSummary,
  EdaMonitoringResponse,
  ModelsStatusResponse,
} from "@/lib/types";

const MODULE_LINKS = [
  {
    href: "/machine-health",
    tag: "01 · MONITORING",
    title: "Machine Health Monitoring",
    desc: "Inspect sensor statistics, distribution histograms, failure vs. non-failure comparisons, and Pearson correlations.",
  },
  {
    href: "/failure-analysis",
    tag: "02 · PREDICTION",
    title: "Predictive Failure Analysis",
    desc: "Submit sensor inputs to the trained Random Forest model and evaluate risk against the 0.60 validation threshold.",
  },
  {
    href: "/anomaly-detection",
    tag: "03 · ANOMALIES",
    title: "Intelligent Anomaly Detection",
    desc: "Inspect Isolation Forest scores, normal vs. unusual operating patterns, and high-anomaly dataset observations.",
  },
  {
    href: "/explainable-ai",
    tag: "04 · SHAP XAI",
    title: "Explainable AI",
    desc: "Explore global feature importance, SHAP summary/waterfall plots, and per-prediction feature contributions.",
  },
];

export default function DashboardPage() {
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [monitoring, setMonitoring] = useState<EdaMonitoringResponse | null>(
    null
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const requestVersion = useRef(0);

  const loadDashboardData = () => {
    requestVersion.current += 1;
    setLoading(true);
    setError(null);
    setReloadKey((key) => key + 1);
  };

  useEffect(() => {
    const requestId = ++requestVersion.current;
    let cancelled = false;

    const load = async () => {
      try {
        const [summaryRes, modelsRes, monitoringRes] = await Promise.all([
          fetchDatasetSummary(),
          fetchModelsStatus(),
          fetchEdaMonitoring(),
        ]);
        if (cancelled || requestId !== requestVersion.current) return;
        setSummary(summaryRes);
        setModels(modelsRes);
        setMonitoring(monitoringRes);
      } catch (err) {
        if (cancelled || requestId !== requestVersion.current) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load dashboard metrics from FastAPI."
        );
      } finally {
        if (!cancelled && requestId === requestVersion.current) {
          setLoading(false);
        }
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  return (
    <AppShell
      badge="OPERATIONS OVERVIEW · UCI AI4I 2020 BENCHMARK"
      title="Industrial Operations Dashboard"
      subtitle="Live dataset telemetry summary, class balance overview, trained ML model health, and module navigation backed by the FastAPI engine."
    >
      {loading && (
        <LoadingPanel message="Loading dataset summary, sensor statistics, and model metadata from FastAPI..." />
      )}

      {error && (
        <ErrorPanel
          title="Unable to Load Operations Dashboard"
          message={error}
          onRetry={() => void loadDashboardData()}
        />
      )}

      {!loading && !error && summary && models && monitoring && (
        <>
          {/* KPI Row */}
          <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Total Dataset Records"
              value={summary.records.toLocaleString()}
              hint={`${summary.columns} total columns (${summary.sensor_columns.length} raw sensors)`}
              accent="cyan"
            />
            <MetricCard
              label="Healthy Machine Records"
              value={summary.healthy_records.toLocaleString()}
              hint={`${summary.healthy_percentage.toFixed(2)}% normal operation`}
              accent="emerald"
            />
            <MetricCard
              label="Failure Records"
              value={summary.failure_records.toLocaleString()}
              hint={`Imbalance ratio ${monitoring.failure_distribution.imbalance_ratio}:1`}
              accent="rose"
            />
            <MetricCard
              label="Failure Percentage"
              value={`${summary.failure_percentage.toFixed(2)}%`}
              hint="Minority failure class rate"
              accent="amber"
            />
          </section>

          {/* Failure Distribution + Model Status */}
          <section className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-lg font-bold text-white">
                    Machine Health & Failure Distribution
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Measured class distribution across {summary.dataset}
                  </p>
                </div>
                <span className="rounded-md border border-cyan-400/25 bg-cyan-400/10 px-2.5 py-1 font-mono text-[11px] text-cyan-300">
                  REAL DATASET
                </span>
              </div>

              <div className="mt-6">
                <FailureSplitChart
                  healthyCount={summary.healthy_records}
                  failureCount={summary.failure_records}
                  healthyPct={summary.healthy_percentage}
                  failurePct={summary.failure_percentage}
                />
              </div>

              <p className="mt-4 text-xs leading-6 text-slate-400">
                Because failures represent only {summary.failure_percentage.toFixed(2)}%
                of observations, BIHORVA uses PR-AUC, F1, and a validation-tuned
                classification threshold ({models.failure_model.validation_threshold.toFixed(2)})
                rather than plain accuracy.
              </p>
            </div>

            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-lg font-bold text-white">
                    Active ML Model Status
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Loaded artifacts from models/ and reports/evaluation/
                  </p>
                </div>
                <span className="rounded-md border border-emerald-400/30 bg-emerald-400/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
                  MODELS READY
                </span>
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                  <div className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                    Failure Classifie
                  </div>
                  <div className="mt-1.5 text-base font-bold text-white">
                    Random Forest (Exp B)
                  </div>
                  <dl className="mt-3 space-y-1 text-xs text-slate-400">
                    <div className="flex justify-between">
                      <dt>Validation Threshold</dt>
                      <dd className="font-mono text-amber-300">
                        {models.failure_model.validation_threshold.toFixed(2)}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>5-Fold CV PR-AUC</dt>
                      <dd className="font-mono text-cyan-200">
                        {models.failure_model.metadata.oof_cv_pr_auc.toFixed(4)}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>Test PR-AUC / ROC-AUC</dt>
                      <dd className="font-mono text-slate-200">
                        {models.failure_model.metadata.test_pr_auc.toFixed(3)} /{" "}
                        {models.failure_model.metadata.test_roc_auc.toFixed(3)}
                      </dd>
                    </div>
                  </dl>
                </div>

                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                  <div className="text-[11px] font-semibold tracking-wider text-blue-300 uppercase">
                    Anomaly Detecto
                  </div>
                  <div className="mt-1.5 text-base font-bold text-white">
                    {models.anomaly_model.metadata.model_type} (Exp B)
                  </div>
                  <dl className="mt-3 space-y-1 text-xs text-slate-400">
                    <div className="flex justify-between">
                      <dt>Training Split</dt>
                      <dd className="font-mono text-slate-200">
                        7,729 normal rows
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>Test Detection Rate</dt>
                      <dd className="font-mono text-cyan-200">
                        {(
                          (models.anomaly_model.experiments
                            .experiment_b_engineered_features
                            ?.failure_detection_rate ?? 0) * 100
                        ).toFixed(2)}
                        %
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>Test ROC-AUC</dt>
                      <dd className="font-mono text-slate-200">
                        {(
                          models.anomaly_model.experiments
                            .experiment_b_engineered_features?.roc_auc ?? 0
                        ).toFixed(4)}
                      </dd>
                    </div>
                  </dl>
                </div>
              </div>
            </div>
          </section>

          {/* Sensor Statistics Table */}
          <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-lg font-bold text-white">
                  Operational Sensor Summary Statistics
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Computed from the five raw operational sensors (identifiers and
                  failure subtype flags excluded)
                </p>
              </div>
              <Link
                href="/machine-health"
                className="text-xs font-semibold text-cyan-300 hover:text-cyan-200"
              >
                Open Machine Health Details ↗
              </Link>
            </div>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[680px] text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-3 pr-4 font-semibold">Sensor</th>
                    <th className="px-3 py-3 font-semibold">Mean</th>
                    <th className="px-3 py-3 font-semibold">Std Dev</th>
                    <th className="px-3 py-3 font-semibold">Min</th>
                    <th className="px-3 py-3 font-semibold">Median</th>
                    <th className="px-3 py-3 font-semibold">Max</th>
                    <th className="px-3 py-3 font-semibold">IQR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 font-mono">
                  {monitoring.sensor_statistics.map((row) => (
                    <tr key={row.sensor} className="hover:bg-white/[0.02]">
                      <td className="py-3 pr-4 font-sans font-medium text-slate-100">
                        {row.sensor}
                      </td>
                      <td className="px-3 py-3 text-cyan-200">
                        {row.mean.toFixed(2)}
                      </td>
                      <td className="px-3 py-3 text-slate-300">
                        {row.std.toFixed(2)}
                      </td>
                      <td className="px-3 py-3 text-slate-400">
                        {row.min.toFixed(1)}
                      </td>
                      <td className="px-3 py-3 text-slate-200">
                        {row.median.toFixed(1)}
                      </td>
                      <td className="px-3 py-3 text-slate-400">
                        {row.max.toFixed(1)}
                      </td>
                      <td className="px-3 py-3 text-slate-300">
                        {row.iqr.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Module Navigation */}
          <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {MODULE_LINKS.map((mod) => (
              <Link
                key={mod.href}
                href={mod.href}
                className="group flex flex-col justify-between rounded-2xl border border-white/10 bg-[#0d1624]/90 p-5 transition hover:-translate-y-0.5 hover:border-cyan-400/45 hover:bg-[#111e30]"
              >
                <div>
                  <div className="font-mono text-[11px] font-bold tracking-wider text-cyan-400">
                    {mod.tag}
                  </div>
                  <h3 className="mt-2.5 text-base font-bold text-white">
                    {mod.title}
                  </h3>
                  <p className="mt-2 text-xs leading-6 text-slate-400">
                    {mod.desc}
                  </p>
                </div>
                <div className="mt-4 text-xs font-semibold text-cyan-300 group-hover:translate-x-0.5 transition">
                  Launch module ↗
                </div>
              </Link>
            ))}
          </section>
        </>
      )}
    </AppShell>
  );
}
