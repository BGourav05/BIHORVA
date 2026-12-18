"use client";

import { useEffect, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ErrorPanel, LoadingPanel, MetricCard } from "@/components/MetricCard";
import { fetchAnomalyOverview, predictMachineHealth } from "@/lib/api";
import type {
  AnomalyOverviewResponse,
  AnomalyRecord,
  PredictionResponse,
  SensorInputPayload,
} from "@/lib/types";

export default function AnomalyDetectionPage() {
  const [overview, setOverview] = useState<AnomalyOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const requestVersion = useRef(0);

  const [testValues, setTestValues] = useState<
    Record<keyof SensorInputPayload, string>
  >({
    air_temperature: "300.0",
    process_temperature: "310.0",
    rotational_speed: "2650",
    torque: "12.5",
    tool_wear: "215",
  });
  const [liveResult, setLiveResult] = useState<PredictionResponse | null>(null);
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);

  const loadOverview = () => {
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
        const res = await fetchAnomalyOverview();
        if (cancelled || requestId !== requestVersion.current) return;
        setOverview(res);
      } catch (err) {
        if (cancelled || requestId !== requestVersion.current) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load Isolation Forest anomaly overview."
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

  const handleEvaluateAnomaly = async (e: React.FormEvent) => {
    e.preventDefault();
    setTestError(null);
    const payload: SensorInputPayload = {
      air_temperature: Number(testValues.air_temperature),
      process_temperature: Number(testValues.process_temperature),
      rotational_speed: Number(testValues.rotational_speed),
      torque: Number(testValues.torque),
      tool_wear: Number(testValues.tool_wear),
    };

    for (const [key, val] of Object.entries(payload)) {
      if (!Number.isFinite(val)) {
        setTestError(`Invalid numeric input for ${key.replaceAll("_", " ")}.`);
        return;
      }
    }

    setTesting(true);
    try {
      const res = await predictMachineHealth(payload);
      setLiveResult(res);
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : "Anomaly evaluation failed."
      );
    } finally {
      setTesting(false);
    }
  };

  const inspectRecord = async (record: AnomalyRecord) => {
    const nextValues = {
      air_temperature: String(record.air_temperature),
      process_temperature: String(record.process_temperature),
      rotational_speed: String(record.rotational_speed),
      torque: String(record.torque),
      tool_wear: String(record.tool_wear),
    };
    setTestValues(nextValues);
    setTestError(null);
    setTesting(true);
    try {
      const res = await predictMachineHealth({
        air_temperature: record.air_temperature,
        process_temperature: record.process_temperature,
        rotational_speed: record.rotational_speed,
        torque: record.torque,
        tool_wear: record.tool_wear,
      });
      setLiveResult(res);
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : "Anomaly evaluation failed."
      );
    } finally {
      setTesting(false);
    }
  };

  const expB = overview?.evaluation.experiments.experiment_b_engineered_features;

  return (
    <AppShell
      badge="MODULE 03 · UNSUPERVISED ISOLATION FOREST"
      title="Intelligent Anomaly Detection"
      subtitle="Unsupervised Isolation Forest scoring trained strictly on 7,729 normal operating observations to flag unusual sensor combinations."
    >
      {/* Important Clarification Banner */}
      <section className="rounded-2xl border border-amber-400/35 bg-amber-400/10 p-5 text-sm text-amber-100">
        <div className="font-bold text-amber-300">
          Important Engineering Distinction: Anomaly ≠ Confirmed Failure
        </div>
        <p className="mt-1.5 text-xs leading-6 text-amber-100/90">
          Isolation Forest detects <strong>unusual operating observations</strong>{" "}
          that lie far from typical normal-operation clusters (for example,
          extreme RPM or unusual load combinations). An anomaly flag signals that
          an operating state warrants review—it is{" "}
          <strong>not a confirmed machine failure</strong> unless corroborated by
          supervised risk assessment or physical inspection.
        </p>
      </section>

      {loading && (
        <LoadingPanel message="Loading Isolation Forest evaluation metrics and dataset anomaly scores..." />
      )}

      {error && (
        <ErrorPanel
          title="Unable to Load Anomaly Overview"
          message={error}
          onRetry={() => void loadOverview()}
        />
      )}

      {!loading && !error && overview && (
        <>
          {/* KPI Summary */}
          <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Flagged Anomalies (Dataset)"
              value={overview.dataset_anomaly_summary.flagged_anomalies.toLocaleString()}
              hint={`${overview.dataset_anomaly_summary.flagged_percentage.toFixed(2)}% of ${overview.dataset_anomaly_summary.total_records.toLocaleString()} records`}
              accent="amber"
            />
            <MetricCard
              label="Normal Operating Patterns"
              value={overview.dataset_anomaly_summary.normal_operating_records.toLocaleString()}
              hint="Within normal Isolation Forest boundary"
              accent="cyan"
            />
            <MetricCard
              label="Test Failure Detection Rate"
              value={`${((expB?.failure_detection_rate ?? 0) * 100).toFixed(2)}%`}
              hint={`ROC-AUC ${(expB?.roc_auc ?? 0).toFixed(4)} | PR-AUC ${(expB?.pr_auc ?? 0).toFixed(4)}`}
              accent="blue"
            />
            <MetricCard
              label="95th Percentile Score"
              value={overview.dataset_anomaly_summary.score_p95.toFixed(4)}
              hint={`Max score: ${overview.dataset_anomaly_summary.score_max.toFixed(4)}`}
              accent="rose"
            />
          </section>

          {/* Anomaly Score Distribution & Live Tester */}
          <section className="grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6 space-y-5">
              <div>
                <h2 className="text-lg font-bold text-white">
                  Isolation Forest Score Distribution & Failure Overlap
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Convention: {overview.metadata.score_convention}. Values above
                  0 indicate unusual points isolated near tree roots.
                </p>
              </div>

              <div className="flex h-48 items-end gap-1 rounded-xl border border-white/10 bg-[#070d17] px-3 pt-4 pb-2">
                {(() => {
                  const maxBin = Math.max(
                    1,
                    ...overview.score_histogram.map(
                      (b) => b.non_failure_count + b.failure_count
                    )
                  );
                  return overview.score_histogram.map((bin) => {
                    const total = bin.non_failure_count + bin.failure_count;
                    const hPct = Math.max(total > 0 ? 3 : 0, (total / maxBin) * 100);
                    const failPct = total > 0 ? (bin.failure_count / total) * 100 : 0;
                    return (
                      <div
                        key={bin.label}
                        title={`Score >= ${bin.label}: ${bin.non_failure_count} non-failure, ${bin.failure_count} actual failure`}
                        className="flex h-full flex-1 flex-col justify-end"
                      >
                        <div
                          style={{ height: `${hPct}%` }}
                          className="relative w-full overflow-hidden rounded-t bg-blue-500/75"
                        >
                          {failPct > 0 && (
                            <div
                              style={{ height: `${Math.max(failPct, 10)}%` }}
                              className="absolute inset-x-0 top-0 bg-amber-400"
                            />
                          )}
                        </div>
                      </div>
                    );
                  });
                })()}
              </div>

              <div className="grid gap-3 sm:grid-cols-3 text-xs">
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5">
                  <div className="text-slate-400">Anomalous & Failure</div>
                  <div className="mt-1 font-mono text-lg font-bold text-rose-300">
                    {overview.dataset_anomaly_summary.overlap_with_failures.anomalous_and_failure.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5">
                  <div className="text-slate-400">Unusual Without Failure</div>
                  <div className="mt-1 font-mono text-lg font-bold text-amber-300">
                    {overview.dataset_anomaly_summary.overlap_with_failures.anomalous_without_failure.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5">
                  <div className="text-slate-400">Failure Not Flagged</div>
                  <div className="mt-1 font-mono text-lg font-bold text-slate-200">
                    {overview.dataset_anomaly_summary.overlap_with_failures.failure_not_flagged.toLocaleString()}
                  </div>
                </div>
              </div>
            </div>

            {/* Live Anomaly Scorer */}
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <h2 className="text-lg font-bold text-white">
                Evaluate Operating Pattern (Live API)
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Test custom operating conditions or click any row in the table
                below to score it with Isolation Forest.
              </p>

              <form onSubmit={handleEvaluateAnomaly} className="mt-4 space-y-3">
                <div className="grid gap-3 sm:grid-cols-2">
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
                        value={testValues[field]}
                        onChange={(e) =>
                          setTestValues((prev) => ({
                            ...prev,
                            [field]: e.target.value,
                          }))
                        }
                        className="mt-1 w-full rounded-lg border border-white/15 bg-[#070d17] px-3 py-2 font-mono text-xs text-white outline-none focus:border-cyan-400"
                      />
                    </div>
                  ))}
                </div>

                {testError && (
                  <ErrorPanel title="Evaluation Error" message={testError} />
                )}

                <button
                  type="submit"
                  disabled={testing}
                  className="w-full rounded-xl bg-cyan-400 px-5 py-3 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60"
                >
                  {testing ? "Scoring Operating Pattern..." : "Score Operating Pattern"}
                </button>
              </form>

              {liveResult && (
                <div className="mt-5 rounded-xl border border-white/10 bg-white/[0.03] p-4 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Anomaly Status</span>
                    <span
                      className={`rounded-full px-2.5 py-0.5 font-bold ${
                        liveResult.anomaly_prediction === 1
                          ? "bg-amber-400/20 text-amber-200"
                          : "bg-emerald-400/20 text-emerald-200"
                      }`}
                    >
                      {liveResult.anomaly_status}
                    </span>
                  </div>
                  <div className="flex justify-between font-mono">
                    <span className="text-slate-400">Anomaly Score</span>
                    <span className="text-cyan-200">
                      {liveResult.anomaly_score.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex justify-between font-mono">
                    <span className="text-slate-400">Supervised Failure Prob</span>
                    <span className="text-slate-200">
                      {(liveResult.failure_probability * 100).toFixed(1)}% (
                      {liveResult.failure_status})
                    </span>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Top Anomalous Dataset Records */}
          <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
            <h2 className="text-lg font-bold text-white">
              Highest-Scoring Unusual Observations in AI4I 2020
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Real records ranked by Isolation Forest anomaly score. Click{" "}
              <strong>Inspect</strong> on any row to run live evaluation above.
            </p>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[820px] text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-3 pr-3">UDI / Product</th>
                    <th className="px-2 py-3">Air [K]</th>
                    <th className="px-2 py-3">Proc [K]</th>
                    <th className="px-2 py-3">RPM</th>
                    <th className="px-2 py-3">Torque</th>
                    <th className="px-2 py-3">Wear</th>
                    <th className="px-2 py-3">Anomaly Score</th>
                    <th className="px-2 py-3">RF Prob</th>
                    <th className="px-2 py-3">Actual Label</th>
                    <th className="pl-2 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 font-mono">
                  {overview.top_anomalous_records.map((rec) => (
                    <tr key={rec.udi} className="hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-3 text-slate-200">
                        #{rec.udi} ({rec.product_id})
                      </td>
                      <td className="px-2 py-2.5">{rec.air_temperature.toFixed(1)}</td>
                      <td className="px-2 py-2.5">{rec.process_temperature.toFixed(1)}</td>
                      <td className="px-2 py-2.5">{rec.rotational_speed.toFixed(0)}</td>
                      <td className="px-2 py-2.5">{rec.torque.toFixed(1)}</td>
                      <td className="px-2 py-2.5">{rec.tool_wear.toFixed(0)}</td>
                      <td className="px-2 py-2.5 font-bold text-amber-300">
                        {rec.anomaly_score.toFixed(4)}
                      </td>
                      <td className="px-2 py-2.5 text-cyan-200">
                        {(rec.failure_probability * 100).toFixed(1)}%
                      </td>
                      <td className="px-2 py-2.5">
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] font-sans font-semibold ${
                            rec.actual_machine_failure === 1
                              ? "bg-rose-500/20 text-rose-200"
                              : "bg-slate-700/60 text-slate-300"
                          }`}
                        >
                          {rec.actual_machine_failure === 1 ? "Failure (1)" : "Normal (0)"}
                        </span>
                      </td>
                      <td className="pl-2 py-2.5 text-right">
                        <button
                          type="button"
                          onClick={() => void inspectRecord(rec)}
                          className="rounded-md border border-cyan-400/35 px-2.5 py-1 font-sans text-[11px] font-semibold text-cyan-300 transition hover:bg-cyan-400 hover:text-slate-950"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </AppShell>
  );
}
