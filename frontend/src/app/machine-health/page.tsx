"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import {
  CorrelationHeatmap,
  SensorHistogramChart,
} from "@/components/DataCharts";
import { ErrorPanel, LoadingPanel, MetricCard } from "@/components/MetricCard";
import { fetchEdaMonitoring, getFigureUrl } from "@/lib/api";
import type { EdaMonitoringResponse } from "@/lib/types";

export default function MachineHealthPage() {
  const [data, setData] = useState<EdaMonitoringResponse | null>(null);
  const [selectedSensor, setSelectedSensor] = useState<string>(
    "Torque [Nm]"
  );
  const [showFailureOverlay, setShowFailureOverlay] = useState(true);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const requestVersion = useRef(0);

  const loadMonitoring = () => {
    requestVersion.current += 1;
    setLoading(true);
    setError(null);
    setReloadKey((key) => key + 1);
  };

  useEffect(() => {
    const requestId = ++requestVersion.current;
    let cancelled = false;

    const load = async () => {
      let sensorChanged = false;
      try {
        const res = await fetchEdaMonitoring();
        if (cancelled || requestId !== requestVersion.current) return;
        setData(res);
        if (
          res.sensor_statistics.length > 0 &&
          !res.sensor_statistics.some((s) => s.sensor === selectedSensor)
        ) {
          sensorChanged = true;
          setSelectedSensor(res.sensor_statistics[0].sensor);
        }
      } catch (err) {
        if (cancelled || requestId !== requestVersion.current) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load machine health telemetry."
        );
      } finally {
        if (
          !cancelled &&
          requestId === requestVersion.current &&
          !sensorChanged
        ) {
          setLoading(false);
        }
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, [reloadKey, selectedSensor]);

  const activeStat = useMemo(
    () =>
      data?.sensor_statistics.find((s) => s.sensor === selectedSensor) ?? null,
    [data, selectedSensor]
  );

  const activeBins = useMemo(
    () => (data ? data.histograms[selectedSensor] ?? [] : []),
    [data, selectedSensor]
  );

  const comparisonFigureUrl = getFigureUrl(
    "/api/figures/08_sensor_comparison_by_failure.png"
  );

  return (
    <AppShell
      badge="MODULE 01 · SENSOR TELEMETRY & EDA"
      title="Machine Health Monitoring"
      subtitle="Dataset-derived distributions, failure vs. non-failure comparisons, and sensor correlation structure across the five operational AI4I parameters."
    >
      {loading && (
        <LoadingPanel message="Computing operational sensor distributions and correlations..." />
      )}

      {error && (
        <ErrorPanel
          title="Unable to Load Machine Health Data"
          message={error}
          onRetry={loadMonitoring}
        />
      )}

      {!loading && !error && data && (
        <>
          {/* 5 Operational Sensor Overview Cards */}
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            {data.sensor_statistics.map((stat) => {
              const isSelected = stat.sensor === selectedSensor;
              return (
                <button
                  key={stat.sensor}
                  type="button"
                  onClick={() => {
                    if (stat.sensor === selectedSensor) return;
                    requestVersion.current += 1;
                    setLoading(true);
                    setError(null);
                    setSelectedSensor(stat.sensor);
                  }}
                  className={`rounded-2xl border p-4 text-left transition ${
                    isSelected
                      ? "border-cyan-400/60 bg-cyan-400/10 shadow-lg shadow-cyan-500/10"
                      : "border-white/10 bg-[#0d1624]/90 hover:border-cyan-400/30 hover:bg-[#111e30]"
                  }`}
                >
                  <div className="text-[11px] font-semibold text-slate-400">
                    {stat.sensor}
                  </div>
                  <div className="mt-2 font-mono text-2xl font-bold text-white">
                    {stat.mean.toFixed(2)}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-cyan-300">
                    Range: {stat.min.toFixed(1)} – {stat.max.toFixed(1)}
                  </div>
                </button>
              );
            })}
          </section>

          {/* Active Sensor Detail + Interactive Histogram */}
          {activeStat && (
            <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-lg font-bold text-white">
                    {activeStat.sensor} — Distribution & Operating Spread
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Select any sensor card above to inspect its empirical
                    histogram and healthy vs. failure overlap.
                  </p>
                </div>

                <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={showFailureOverlay}
                    onChange={(e) => setShowFailureOverlay(e.target.checked)}
                    className="accent-rose-500"
                  />
                  <span>Highlight Failure Records (Red)</span>
                </label>
              </div>

              <div className="mt-5 grid gap-4 sm:grid-cols-4">
                <MetricCard
                  label="Mean / Median"
                  value={`${activeStat.mean.toFixed(2)}`}
                  hint={`Median: ${activeStat.median.toFixed(2)}`}
                  accent="cyan"
                />
                <MetricCard
                  label="Std Deviation"
                  value={activeStat.std.toFixed(2)}
                  hint={`IQR: ${activeStat.iqr.toFixed(2)}`}
                  accent="blue"
                />
                <MetricCard
                  label="Q25 – Q75"
                  value={`${activeStat.q25.toFixed(1)} – ${activeStat.q75.toFixed(1)}`}
                  hint={`Min ${activeStat.min.toFixed(1)} / Max ${activeStat.max.toFixed(1)}`}
                  accent="emerald"
                />
                <MetricCard
                  label="Skewness"
                  value={activeStat.skew.toFixed(3)}
                  hint={
                    Math.abs(activeStat.skew) > 1
                      ? "Strongly skewed distribution"
                      : "Approximately symmetric"
                  }
                  accent="amber"
                />
              </div>

              <div className="mt-6">
                <SensorHistogramChart
                  bins={activeBins}
                  sensorName={activeStat.sensor}
                  showFailureOverlay={showFailureOverlay}
                />
              </div>
            </section>
          )}

          {/* Failure vs Non-Failure Comparison Table */}
          <section className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
            <h2 className="text-lg font-bold text-white">
              Failure vs. Non-Failure Sensor Comparison
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Empirical comparison between Healthy (Class 0, n=
              {data.failure_distribution.non_failure_count.toLocaleString()}) and
              Failure (Class 1, n=
              {data.failure_distribution.failure_count.toLocaleString()}) records
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[700px] text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-3 pr-4 font-semibold">Sensor</th>
                    <th className="px-3 py-3 font-semibold">Normal Mean</th>
                    <th className="px-3 py-3 font-semibold">Failure Mean</th>
                    <th className="px-3 py-3 font-semibold">Mean Diff</th>
                    <th className="px-3 py-3 font-semibold">% Difference</th>
                    <th className="px-3 py-3 font-semibold">Normal Median</th>
                    <th className="px-3 py-3 font-semibold">Failure Median</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5 font-mono">
                  {data.failure_comparison.map((row) => {
                    const higherInFailure = row.mean_difference >= 0;
                    return (
                      <tr key={row.sensor} className="hover:bg-white/[0.02]">
                        <td className="py-3 pr-4 font-sans font-medium text-slate-100">
                          {row.sensor}
                        </td>
                        <td className="px-3 py-3 text-slate-300">
                          {row.normal_mean.toFixed(2)}
                        </td>
                        <td className="px-3 py-3 text-cyan-200">
                          {row.failure_mean.toFixed(2)}
                        </td>
                        <td
                          className={`px-3 py-3 ${
                            higherInFailure ? "text-rose-300" : "text-amber-300"
                          }`}
                        >
                          {higherInFailure ? "+" : ""}
                          {row.mean_difference.toFixed(2)}
                        </td>
                        <td
                          className={`px-3 py-3 font-semibold ${
                            higherInFailure ? "text-rose-300" : "text-amber-300"
                          }`}
                        >
                          {higherInFailure ? "+" : ""}
                          {row.pct_difference.toFixed(2)}%
                        </td>
                        <td className="px-3 py-3 text-slate-400">
                          {row.normal_median.toFixed(1)}
                        </td>
                        <td className="px-3 py-3 text-slate-200">
                          {row.failure_median.toFixed(1)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Correlation Matrix + Static EDA Boxplot Figure */}
          <section className="grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
            <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
              <h2 className="text-lg font-bold text-white">
                Pearson Correlation Matrix
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Shows strong physical coupling between Air/Process temperature
                (+0.876) and RPM/Torque (-0.875), motivating engineered features.
              </p>
              <div className="mt-5">
                <CorrelationHeatmap
                  labels={data.correlation.labels}
                  matrix={data.correlation.matrix}
                />
              </div>
            </div>

            {comparisonFigureUrl && (
              <div className="rounded-2xl border border-white/10 bg-[#0d1624]/90 p-6">
                <h2 className="text-lg font-bold text-white">
                  Sensor Comparison Plot (EDA Figure)
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Generated by src/analysis/eda.py and served from
                  reports/figures/.
                </p>
                <div className="mt-4 overflow-hidden rounded-xl border border-white/10 bg-white p-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={comparisonFigureUrl}
                    alt="Operational sensor comparison between non-failure and failure records"
                    className="h-auto w-full rounded-lg"
                  />
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </AppShell>
  );
}
