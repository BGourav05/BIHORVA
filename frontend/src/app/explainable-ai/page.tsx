"use client";

import { useEffect, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import {
  FeatureImportanceChart,
  ProbabilityGauge,
  ShapContributionChart,
} from "@/components/DataCharts";
import { ErrorPanel, LoadingPanel } from "@/components/MetricCard";
import {
  explainMachinePrediction,
  fetchGlobalExplanation,
  getFigureUrl,
} from "@/lib/api";
import type {
  ExplainPredictionResponse,
  GlobalExplainResponse,
  SensorInputPayload,
} from "@/lib/types";

export default function ExplainableAiPage() {
  const [globalData, setGlobalData] = useState<GlobalExplainResponse | null>(
    null
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const requestVersion = useRef(0);

  const [sensorValues, setSensorValues] = useState<
    Record<keyof SensorInputPayload, string>
  >({
    air_temperature: "302.4",
    process_temperature: "310.7",
    rotational_speed: "1285",
    torque: "63.5",
    tool_wear: "212",
  });
  const [localExplain, setLocalExplain] =
    useState<ExplainPredictionResponse | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  const loadGlobal = () => {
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
        const res = await fetchGlobalExplanation();
        if (cancelled || requestId !== requestVersion.current) return;
        setGlobalData(res);
      } catch (err) {
        if (cancelled || requestId !== requestVersion.current) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load global SHAP and feature importance data."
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

  const handleRunLocalShap = async (e: React.FormEvent) => {
    e.preventDefault();
    setExplainError(null);

    const payload: SensorInputPayload = {
      air_temperature: Number(sensorValues.air_temperature),
      process_temperature: Number(sensorValues.process_temperature),
      rotational_speed: Number(sensorValues.rotational_speed),
      torque: Number(sensorValues.torque),
      tool_wear: Number(sensorValues.tool_wear),
    };

    for (const [key, val] of Object.entries(payload)) {
      if (!Number.isFinite(val)) {
        setExplainError(`Please enter a valid number for ${key.replaceAll("_", " ")}.`);
        return;
      }
    }

    setExplaining(true);
    try {
      const res = await explainMachinePrediction(payload);
      setLocalExplain(res);
    } catch (err) {
      setExplainError(
        err instanceof Error
          ? err.message
          : "SHAP explanation request failed."
      );
    } finally {
      setExplaining(false);
    }
  };

  const summaryImgUrl = getFigureUrl(
    globalData?.figures.shap_summary_url ?? null
  );
  const waterfallImgUrl = getFigureUrl(
    globalData?.figures.shap_waterfall_url ?? null
  );

  return (
    <AppShell
      badge="MODULE 04 · SHAP TREEEXPLAINER"
      title="Explainable AI (SHAP)"
      subtitle="Transparent interpretation of Random Forest failure predictions using global feature importance, precomputed SHAP plots, and live per-prediction SHAP contributions."
    >
      {loading && (
        <LoadingPanel message="Loading global Random Forest feature importances and SHAP figures..." />
      )}

      {error && (
        <ErrorPanel
          title="Unable to Load Explainable AI Data"
          message={error}
          onRetry={() => void loadGlobal()}
        />
      )}

      {!loading && !error && globalData && (
        <>
          {/* Global Importance + Live Individual SHAP */}
          <section className="grid gap-6 xl:grid-cols-[0.9fr_1.1fr]">
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-lg font-bold text-white">
                    Global Feature Importance
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Impurity-based importance across the 9 Experiment B features
                    from {globalData.model_type}
                  </p>
                </div>
                <span className="rounded-md border border-cyan-400/25 bg-cyan-400/10 px-2.5 py-1 font-mono text-[11px] text-cyan-300">
                  9 FEATURES
                </span>
              </div>

              <div className="mt-6">
                <FeatureImportanceChart items={globalData.feature_importance} />
              </div>

              <div className="mt-6 rounded-xl border border-white/10 bg-white/[0.03] p-4 text-xs leading-6 text-slate-400">
                <strong className="text-slate-200">Model Interpretation:</strong>{" "}
                Engineered domain variables (<code>torque_wear_interaction</code>,{" "}
                <code>mechanical_power_kw</code>, <code>temp_diff</code>, and{" "}
                <code>wear_per_torque</code>) rank alongside raw torque and RPM,
                confirming that failure risk depends on coupled thermo-mechanical
                stress rather than isolated readings.
              </div>
            </div>

            {/* Interactive Live SHAP TreeExplainer */}
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6 space-y-5">
              <div>
                <h2 className="text-lg font-bold text-white">
                  Individual Prediction SHAP Explanation (Live)
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Computes exact <code>shap.TreeExplainer</code> feature
                  contributions via FastAPI <code>POST /api/explain/predict</code>.
                </p>
              </div>

              <form onSubmit={handleRunLocalShap} className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-3">
                  {(
                    [
                      ["air_temperature", "Air Temp (K)"],
                      ["process_temperature", "Process Temp (K)"],
                      ["rotational_speed", "Speed (RPM)"],
                      ["torque", "Torque (Nm)"],
                      ["tool_wear", "Tool Wear (min)"],
                    ] as const
                  ).map(([field, label]) => (
                    <div key={field}>
                      <label className="block text-[11px] font-semibold text-slate-300">
                        {label}
                      </label>
                      <input
                        type="number"
                        step="any"
                        required
                        value={sensorValues[field]}
                        onChange={(e) =>
                          setSensorValues((prev) => ({
                            ...prev,
                            [field]: e.target.value,
                          }))
                        }
                        className="mt-1 w-full rounded-lg border border-white/15 bg-[#070d17] px-3 py-2 font-mono text-xs text-white outline-none focus:border-cyan-400"
                      />
                    </div>
                  ))}
                </div>

                {explainError && (
                  <ErrorPanel title="SHAP Calculation Error" message={explainError} />
                )}

                <button
                  type="submit"
                  disabled={explaining}
                  className="w-full rounded-xl bg-cyan-400 px-5 py-3 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60"
                >
                  {explaining
                    ? "Computing SHAP TreeExplainer Values..."
                    : "Compute Live SHAP Explanation"}
                </button>
              </form>

              {localExplain && (
                <div className="space-y-4 border-t border-white/10 pt-5">
                  <ProbabilityGauge
                    probability={localExplain.failure_probability}
                    threshold={localExplain.failure_threshold}
                  />

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                    <span>
                      Expected Base Value:{" "}
                      <strong className="font-mono text-slate-200">
                        {localExplain.base_value.toFixed(4)}
                      </strong>
                    </span>
                    <span>
                      Status:{" "}
                      <strong
                        className={
                          localExplain.failure_prediction === 1
                            ? "text-rose-300"
                            : "text-emerald-300"
                        }
                      >
                        {localExplain.failure_status}
                      </strong>
                    </span>
                  </div>

                  <ShapContributionChart
                    contributions={localExplain.contributions}
                  />
                </div>
              )}
            </div>
          </section>

          {/* Static Generated SHAP Plots */}
          <section className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <h2 className="text-lg font-bold text-white">
                SHAP Summary Plot (Global Beeswarm)
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Generated by <code>src/models/explain.py</code> (
                <code>reports/figures/shap_summary.png</code>). High feature
                values in pink/red pushing right increase failure probability.
              </p>
              {summaryImgUrl ? (
                <div className="mt-4 overflow-hidden rounded-xl border border-white/10 bg-white p-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={summaryImgUrl}
                    alt="SHAP global summary plot for Random Forest failure model"
                    className="h-auto w-full rounded-lg"
                  />
                </div>
              ) : (
                <p className="mt-4 text-xs text-slate-500">
                  SHAP summary image not found on server.
                </p>
              )}
            </div>

            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <h2 className="text-lg font-bold text-white">
                SHAP Waterfall Plot (Representative Failure Case)
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Generated by <code>src/models/explain.py</code> (
                <code>reports/figures/shap_waterfall.png</code>). Shows how each
                feature shifts the prediction from base value E[f(x)] to f(x).
              </p>
              {waterfallImgUrl ? (
                <div className="mt-4 overflow-hidden rounded-xl border border-white/10 bg-white p-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={waterfallImgUrl}
                    alt="SHAP waterfall explanation plot"
                    className="h-auto w-full rounded-lg"
                  />
                </div>
              ) : (
                <p className="mt-4 text-xs text-slate-500">
                  SHAP waterfall image not found on server.
                </p>
              )}
            </div>
          </section>
        </>
      )}
    </AppShell>
  );
}
