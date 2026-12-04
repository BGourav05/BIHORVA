"use client";

import Link from "next/link";
import { useState } from "react";
import { AppShell } from "@/components/AppShell";
import {
  ProbabilityGauge,
  ShapContributionChart,
} from "@/components/DataCharts";
import { ErrorPanel, MetricCard } from "@/components/MetricCard";
import { MaintenanceReport } from "@/components/MaintenanceReport";
import {
  explainMachinePrediction,
  predictMachineHealth,
} from "@/lib/api";
import { createReportId } from "@/lib/maintenance-report";
import type {
  ExplainPredictionResponse,
  PredictionResponse,
  SensorInputPayload,
} from "@/lib/types";

interface SamplePreset {
  label: string;
  description: string;
  values: Record<keyof SensorInputPayload, string>;
}

const SAMPLE_PRESETS: SamplePreset[] = [
  {
    label: "Nominal Operating State",
    description: "Standard milling parameters within normal bounds",
    values: {
      air_temperature: "298.5",
      process_temperature: "308.9",
      rotational_speed: "1520",
      torque: "40.2",
      tool_wear: "45",
    },
  },
  {
    label: "High Torque & Tool Wear",
    description: "Elevated cutting torque and worn tool near limit",
    values: {
      air_temperature: "302.4",
      process_temperature: "310.7",
      rotational_speed: "1285",
      torque: "63.5",
      tool_wear: "212",
    },
  },
  {
    label: "Thermal Dissipation Stress",
    description: "Elevated ambient temperature with narrow thermal delta",
    values: {
      air_temperature: "303.6",
      process_temperature: "311.1",
      rotational_speed: "1335",
      torque: "54.0",
      tool_wear: "130",
    },
  },
];

export default function FailureAnalysisPage() {
  const [formValues, setFormValues] = useState<
    Record<keyof SensorInputPayload, string>
  >(SAMPLE_PRESETS[0].values);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] =
    useState<ExplainPredictionResponse | null>(null);
  const [reportContext, setReportContext] = useState<{
    inputs: SensorInputPayload;
    reportId: string;
    generatedAt: string;
  } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFieldChange = (
    field: keyof SensorInputPayload,
    value: string
  ) => {
    setFormValues((prev) => ({ ...prev, [field]: value }));
  };

  const validateAndParse = (): SensorInputPayload => {
    const parsed = {
      air_temperature: Number(formValues.air_temperature),
      process_temperature: Number(formValues.process_temperature),
      rotational_speed: Number(formValues.rotational_speed),
      torque: Number(formValues.torque),
      tool_wear: Number(formValues.tool_wear),
    };

    for (const [key, val] of Object.entries(parsed)) {
      if (formValues[key as keyof SensorInputPayload].trim() === "" || !Number.isFinite(val)) {
        throw new Error(`Please enter a valid finite number for ${key.replaceAll("_", " ")}.`);
      }
    }

    if (parsed.air_temperature <= 0 || parsed.air_temperature > 1000) {
      throw new Error("Air temperature must be between 0.01 K and 1000 K.");
    }
    if (parsed.process_temperature <= 0 || parsed.process_temperature > 1500) {
      throw new Error("Process temperature must be between 0.01 K and 1500 K.");
    }
    if (parsed.rotational_speed < 0 || parsed.rotational_speed > 20000) {
      throw new Error("Rotational speed must be between 0 and 20,000 RPM.");
    }
    if (parsed.torque < 0 || parsed.torque > 500) {
      throw new Error("Torque must be between 0 and 500 Nm.");
    }
    if (parsed.tool_wear < 0 || parsed.tool_wear > 2000) {
      throw new Error("Tool wear must be between 0 and 2,000 minutes.");
    }

    return parsed;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    let payload: SensorInputPayload;
    try {
      payload = validateAndParse();
    } catch (validationErr) {
      setError(
        validationErr instanceof Error
          ? validationErr.message
          : "Invalid sensor input."
      );
      return;
    }

    setSubmitting(true);
    try {
      const [predRes, explainRes] = await Promise.all([
        predictMachineHealth(payload),
        explainMachinePrediction(payload),
      ]);
      setPrediction(predRes);
      setExplanation(explainRes);
      setReportContext({
        inputs: payload,
        reportId: createReportId(),
        generatedAt: new Date().toISOString(),
      });
    } catch (apiErr) {
      setError(
        apiErr instanceof Error
          ? apiErr.message
          : "Prediction request to FastAPI failed."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const applyPreset = (preset: SamplePreset) => {
    setFormValues(preset.values);
    setError(null);
  };

  return (
    <AppShell
      badge="MODULE 02 · RANDOM FOREST CLASSIFIER (THRESHOLD 0.60)"
      title="Predictive Failure Analysis"
      subtitle="Submit machine sensor readings to FastAPI /api/predict to evaluate failure probability using the trained Experiment B Random Forest model."
    >
      {/* Preset Sample Buttons */}
      <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-5">
        <div className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
          Quick Benchmark Sensor Test Cases
        </div>
        <div className="mt-3 grid gap-3 md:grid-cols-3">
          {SAMPLE_PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => applyPreset(preset)}
              className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5 text-left transition hover:border-cyan-400/45 hover:bg-cyan-400/[0.06]"
            >
              <div className="text-xs font-bold text-cyan-300">
                {preset.label}
              </div>
              <div className="mt-1 text-[11px] text-slate-400">
                {preset.description}
              </div>
            </button>
          ))}
        </div>
      </section>

      <div className="grid gap-6 xl:grid-cols-[0.95fr_1.05fr]">
        {/* Sensor Input Form */}
        <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
          <h2 className="text-lg font-bold text-white">
            Machine Sensor Inputs
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Enter all five operational parameters. Engineered features
            (thermal delta, mechanical power, torque-wear interaction, wear pe
            torque) are computed automatically on the Python backend.
          </p>

          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="air_temperature"
                  className="block text-xs font-semibold text-slate-300"
                >
                  Air Temperature (K)
                </label>
                <input
                  id="air_temperature"
                  type="number"
                  step="0.1"
                  required
                  value={formValues.air_temperature}
                  onChange={(e) =>
                    handleFieldChange("air_temperature", e.target.value)
                  }
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#070d17] px-3.5 py-2.5 font-mono text-sm text-white outline-none transition focus:border-cyan-400"
                />
                <span className="mt-1 block text-[11px] text-slate-500">
                  Typical AI4I range: 295.3 – 304.5 K
                </span>
              </div>

              <div>
                <label
                  htmlFor="process_temperature"
                  className="block text-xs font-semibold text-slate-300"
                >
                  Process Temperature (K)
                </label>
                <input
                  id="process_temperature"
                  type="number"
                  step="0.1"
                  required
                  value={formValues.process_temperature}
                  onChange={(e) =>
                    handleFieldChange("process_temperature", e.target.value)
                  }
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#070d17] px-3.5 py-2.5 font-mono text-sm text-white outline-none transition focus:border-cyan-400"
                />
                <span className="mt-1 block text-[11px] text-slate-500">
                  Typical AI4I range: 305.7 – 313.8 K
                </span>
              </div>

              <div>
                <label
                  htmlFor="rotational_speed"
                  className="block text-xs font-semibold text-slate-300"
                >
                  Rotational Speed (RPM)
                </label>
                <input
                  id="rotational_speed"
                  type="number"
                  step="1"
                  required
                  value={formValues.rotational_speed}
                  onChange={(e) =>
                    handleFieldChange("rotational_speed", e.target.value)
                  }
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#070d17] px-3.5 py-2.5 font-mono text-sm text-white outline-none transition focus:border-cyan-400"
                />
                <span className="mt-1 block text-[11px] text-slate-500">
                  Typical AI4I range: 1168 – 2886 RPM
                </span>
              </div>

              <div>
                <label
                  htmlFor="torque"
                  className="block text-xs font-semibold text-slate-300"
                >
                  Torque (Nm)
                </label>
                <input
                  id="torque"
                  type="number"
                  step="0.1"
                  required
                  value={formValues.torque}
                  onChange={(e) => handleFieldChange("torque", e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#070d17] px-3.5 py-2.5 font-mono text-sm text-white outline-none transition focus:border-cyan-400"
                />
                <span className="mt-1 block text-[11px] text-slate-500">
                  Typical AI4I range: 3.8 – 76.6 Nm
                </span>
              </div>
            </div>

            <div>
              <label
                htmlFor="tool_wear"
                className="block text-xs font-semibold text-slate-300"
              >
                Tool Wear (minutes)
              </label>
              <input
                id="tool_wear"
                type="number"
                step="1"
                required
                value={formValues.tool_wear}
                onChange={(e) => handleFieldChange("tool_wear", e.target.value)}
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#070d17] px-3.5 py-2.5 font-mono text-sm text-white outline-none transition focus:border-cyan-400"
              />
              <span className="mt-1 block text-[11px] text-slate-500">
                Typical AI4I range: 0 – 253 min
              </span>
            </div>

            {error && (
              <ErrorPanel
                title="Input / API Error"
                message={error}
              />
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-xl bg-cyan-400 px-6 py-3.5 text-sm font-bold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting
                ? "Running Random Forest + Isolation Forest..."
                : "Predict Machine Health"}
            </button>
          </form>
        </section>

        {/* Prediction Results */}
        <section className="space-y-6">
          {!prediction && (
            <div className="flex h-full min-h-[340px] flex-col items-center justify-center rounded-2xl border border-dashed border-white/15 bg-[#0d1624]/60 p-8 text-center">
              <div className="text-3xl text-cyan-300">⌁</div>
              <h3 className="mt-4 text-lg font-bold text-white">
                Ready for Live ML Evaluation
              </h3>
              <p className="mt-2 max-w-md text-xs leading-6 text-slate-400">
                Choose a benchmark preset or enter custom sensor measurements and
                click <strong>Predict Machine Health</strong> to run real-time
                inference against FastAPI.
              </p>
            </div>
          )}

          {prediction && (
            <>
              <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6 space-y-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-bold text-white">
                      Failure Prediction Output
                    </h2>
                    <p className="mt-1 text-xs text-slate-400">
                      Evaluated using Random Forest at saved validation threshold{" "}
                      {prediction.failure_threshold.toFixed(2)}
                    </p>
                  </div>
                  <span
                    className={`rounded-full border px-3.5 py-1.5 text-xs font-bold ${
                      prediction.failure_prediction === 1
                        ? "border-rose-400/50 bg-rose-500/15 text-rose-200"
                        : "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
                    }`}
                  >
                    {prediction.failure_status}
                  </span>
                </div>

                <ProbabilityGauge
                  probability={prediction.failure_probability}
                  threshold={prediction.failure_threshold}
                />

                <div className="grid gap-4 sm:grid-cols-2">
                  <MetricCard
                    label="Predicted Class"
                    value={
                      prediction.failure_prediction === 1
                        ? "1 (Risk)"
                        : "0 (Healthy)"
                    }
                    hint={`Threshold rule: prob >= ${prediction.failure_threshold.toFixed(2)}`}
                    accent={prediction.failure_prediction === 1 ? "rose" : "emerald"}
                  />
                  <MetricCard
                    label="Isolation Forest Anomaly"
                    value={prediction.anomaly_status}
                    hint={`Anomaly score: ${prediction.anomaly_score.toFixed(4)} (not confirmed failure)`}
                    accent={prediction.anomaly_prediction === 1 ? "amber" : "blue"}
                  />
                </div>

                <div className="rounded-xl border border-cyan-400/20 bg-cyan-400/[0.05] p-4 text-xs leading-6 text-slate-300">
                  <strong className="text-cyan-200">Interpretation:</strong>{" "}
                  {prediction.failure_prediction === 1
                    ? `The Random Forest classifier estimates a ${(prediction.failure_probability * 100).toFixed(1)}% failure probability, exceeding the ${prediction.failure_threshold.toFixed(2)} validation threshold. Maintenance inspection is recommended.`
                    : `The Random Forest classifier estimates a ${(prediction.failure_probability * 100).toFixed(1)}% failure probability, below the ${prediction.failure_threshold.toFixed(2)} validation threshold.`}
                  {prediction.anomaly_prediction === 1 &&
                    " Note: Isolation Forest also flagged these conditions as statistically unusual compared to normal operation."}
                </div>
              </div>

              {explanation && (
                <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-base font-bold text-white">
                        Top SHAP Feature Contributions (This Prediction)
                      </h3>
                      <p className="mt-1 text-xs text-slate-400">
                        Base value: {explanation.base_value.toFixed(4)} · Red
                        increases failure risk, cyan reduces risk
                      </p>
                    </div>
                    <Link
                      href="/explainable-ai"
                      className="text-xs font-semibold text-cyan-300 hover:text-cyan-200"
                    >
                      Full Explainable AI View ↗
                    </Link>
                  </div>
                  <div className="mt-4">
                    <ShapContributionChart
                      contributions={explanation.contributions.slice(0, 5)}
                    />
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      {prediction && reportContext && (
        <MaintenanceReport
          inputs={reportContext.inputs}
          prediction={prediction}
          explanation={explanation}
          reportId={reportContext.reportId}
          generatedAt={reportContext.generatedAt}
        />
      )}
    </AppShell>
  );
}
