"use client";

import { useState } from "react";
import type {
  GlobalFeatureImportanceItem,
  HistogramBin,
  ShapContributionItem,
} from "@/lib/types";

export function FailureSplitChart({
  healthyCount,
  failureCount,
  healthyPct,
  failurePct,
}: {
  healthyCount: number;
  failureCount: number;
  healthyPct: number;
  failurePct: number;
}) {
  return (
    <div className="space-y-4">
      <div className="h-5 w-full overflow-hidden rounded-full bg-slate-800/90 p-0.5">
        <div className="flex h-full w-full overflow-hidden rounded-full">
          <div
            style={{ width: `${healthyPct}%` }}
            className="bg-gradient-to-r from-cyan-500 to-sky-400 transition-all"
            title={`Healthy: ${healthyCount.toLocaleString()} (${healthyPct.toFixed(2)}%)`}
          />
          <div
            style={{ width: `${Math.max(failurePct, 1.5)}%` }}
            className="bg-gradient-to-r from-rose-500 to-amber-500 transition-all"
            title={`Failures: ${failureCount.toLocaleString()} (${failurePct.toFixed(2)}%)`}
          />
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <div className="flex items-center justify-between rounded-xl border border-cyan-400/20 bg-cyan-400/[0.05] px-4 py-3">
          <div className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" />
            <span className="text-xs font-medium text-slate-300">
              Healthy (Class 0)
            </span>
          </div>
          <div className="font-mono text-sm font-bold text-cyan-200">
            {healthyCount.toLocaleString()} ({healthyPct.toFixed(2)}%)
          </div>
        </div>

        <div className="flex items-center justify-between rounded-xl border border-rose-400/25 bg-rose-500/[0.08] px-4 py-3">
          <div className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-400" />
            <span className="text-xs font-medium text-slate-300">
              Failure (Class 1)
            </span>
          </div>
          <div className="font-mono text-sm font-bold text-rose-200">
            {failureCount.toLocaleString()} ({failurePct.toFixed(2)}%)
          </div>
        </div>
      </div>
    </div>
  );
}

export function SensorHistogramChart({
  bins,
  sensorName,
  showFailureOverlay,
}: {
  bins: HistogramBin[];
  sensorName: string;
  showFailureOverlay: boolean;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const maxVal = Math.max(
    1,
    ...bins.map((b) => (showFailureOverlay ? b.total_count : b.healthy_count + b.failure_count))
  );

  const activeBin = hoveredIdx !== null ? bins[hoveredIdx] : null;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>Distribution across {bins.length} histogram bins — {sensorName}</span>
        {activeBin ? (
          <span className="font-mono text-cyan-300">
            Bin [{activeBin.label}]: {activeBin.healthy_count.toLocaleString()} healthy,{" "}
            {activeBin.failure_count.toLocaleString()} failure
          </span>
        ) : (
          <span>Hover a bar to inspect bin counts</span>
        )}
      </div>

      <div className="flex h-52 items-end gap-1 rounded-xl border border-white/10 bg-[#070d17] px-3 pt-4 pb-2">
        {bins.map((bin, idx) => {
          const totalHeightPct = Math.max(
            bin.total_count > 0 ? 3 : 0,
            (bin.total_count / maxVal) * 100
          );
          const failureSharePct =
            bin.total_count > 0 ? (bin.failure_count / bin.total_count) * 100 : 0;

          return (
            <button
              key={bin.label}
              type="button"
              onMouseEnter={() => setHoveredIdx(idx)}
              onMouseLeave={() => setHoveredIdx(null)}
              onFocus={() => setHoveredIdx(idx)}
              aria-label={`Bin ${bin.label}: ${bin.total_count} records`}
              className="group flex h-full flex-1 flex-col justify-end focus:outline-none"
            >
              <div
                style={{ height: `${totalHeightPct}%` }}
                className="relative w-full overflow-hidden rounded-t bg-cyan-500/75 transition group-hover:bg-cyan-400"
              >
                {showFailureOverlay && failureSharePct > 0 && (
                  <div
                    style={{ height: `${Math.max(failureSharePct, 8)}%` }}
                    className="absolute inset-x-0 top-0 bg-rose-500"
                  />
                )}
              </div>
            </button>
          );
        })}
      </div>

      <div className="flex justify-between font-mono text-[11px] text-slate-500">
        <span>{bins[0]?.bin_start.toFixed(1)}</span>
        <span>
          {bins[Math.floor(bins.length / 2)]?.bin_start.toFixed(1)}
        </span>
        <span>{bins[bins.length - 1]?.bin_end.toFixed(1)}</span>
      </div>
    </div>
  );
}

export function CorrelationHeatmap({
  labels,
  matrix,
}: {
  labels: string[];
  matrix: number[][];
}) {
  const shortLabel = (name: string) =>
    name
      .replace("Air temperature [K]", "Air Temp")
      .replace("Process temperature [K]", "Proc Temp")
      .replace("Rotational speed [rpm]", "RPM")
      .replace("Torque [Nm]", "Torque")
      .replace("Tool wear [min]", "Tool Wear")
      .replace("Machine failure", "Failure");

  const cellStyle = (val: number) => {
    const abs = Math.min(1, Math.abs(val));
    if (val >= 0) {
      return `rgba(var(--brand-rgb), ${0.12 + abs * 0.55})`;
    }
    return `rgba(var(--danger-rgb), ${0.12 + abs * 0.55})`;
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[540px] border-separate border-spacing-1 text-center text-xs">
        <thead>
          <tr>
            <th className="p-2 text-left text-slate-400">Feature</th>
            {labels.map((label) => (
              <th key={label} className="p-2 font-semibold text-slate-300">
                {shortLabel(label)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((rowLabel, rIdx) => (
            <tr key={rowLabel}>
              <td className="p-2 text-left font-semibold text-slate-300">
                {shortLabel(rowLabel)}
              </td>
              {matrix[rIdx].map((val, cIdx) => (
                <td
                  key={`${rowLabel}-${labels[cIdx]}`}
                  style={{ backgroundColor: cellStyle(val) }}
                  title={`${rowLabel} vs ${labels[cIdx]}: r = ${val.toFixed(4)}`}
                  className="rounded-lg border border-white/10 p-2.5 font-mono text-[11px] font-semibold text-white"
                >
                  {val.toFixed(3)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ProbabilityGauge({
  probability,
  threshold,
}: {
  probability: number;
  threshold: number;
}) {
  const pct = Math.min(100, Math.max(0, probability * 100));
  const thrPct = Math.min(100, Math.max(0, threshold * 100));
  const isFailureRisk = probability >= threshold;

  return (
    <div className="space-y-3">
      <div className="flex items-baseline justify-between">
        <div>
          <div className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
            Failure Probability
          </div>
          <div
            className={`mt-1 font-mono text-4xl font-bold ${
              isFailureRisk ? "text-rose-300" : "text-cyan-300"
            }`}
          >
            {pct.toFixed(1)}%
          </div>
        </div>
        <div className="text-right">
          <div className="text-xs text-slate-400">Validation Threshold</div>
          <div className="mt-1 font-mono text-lg font-bold text-amber-300">
            {(threshold * 100).toFixed(0)}% ({threshold.toFixed(2)})
          </div>
        </div>
      </div>

      <div className="relative h-5 w-full rounded-full border border-white/10 bg-[#070d17] p-0.5">
        <div
          style={{ width: `${pct}%` }}
          className={`h-full rounded-full transition-all duration-300 ${
            isFailureRisk
              ? "bg-gradient-to-r from-amber-500 to-rose-500"
              : "bg-gradient-to-r from-cyan-500 to-blue-500"
          }`}
        />
        <div
          style={{ left: `${thrPct}%` }}
          title={`Classification threshold: ${threshold.toFixed(2)}`}
          className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-amber-300 shadow-[0_0_8px_rgba(252,211,77,0.9)]"
        />
      </div>

      <div className="flex justify-between font-mono text-[11px] text-slate-500">
        <span>0% (Low Risk)</span>
        <span className="text-amber-300">Threshold {threshold.toFixed(2)}</span>
        <span>100% (High Risk)</span>
      </div>
    </div>
  );
}

export function FeatureImportanceChart({
  items,
}: {
  items: GlobalFeatureImportanceItem[];
}) {
  const maxImp = Math.max(0.001, ...items.map((item) => item.importance));

  return (
    <div className="space-y-3">
      {items.map((item) => {
        const widthPct = (item.importance / maxImp) * 100;
        return (
          <div key={item.feature} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">{item.feature}</span>
              <span className="font-mono text-cyan-300">
                {item.importance_pct.toFixed(2)}%
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800/90">
              <div
                style={{ width: `${widthPct}%` }}
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-blue-500"
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ShapContributionChart({
  contributions,
}: {
  contributions: ShapContributionItem[];
}) {
  const maxAbs = Math.max(
    0.001,
    ...contributions.map((item) => item.abs_shap_value)
  );

  return (
    <div className="space-y-3">
      {contributions.map((item) => {
        const barWidthPct = Math.min(100, (item.abs_shap_value / maxAbs) * 100);
        const increases = item.shap_value >= 0;

        return (
          <div
            key={item.feature}
            className="rounded-xl border border-white/10 bg-[#08101c] px-4 py-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div>
                <span className="font-semibold text-slate-100">
                  {item.feature}
                </span>
                <span className="ml-2 font-mono text-slate-400">
                  = {item.value.toFixed(3)}
                </span>
              </div>
              <span
                className={`font-mono font-bold ${
                  increases ? "text-rose-300" : "text-cyan-300"
                }`}
              >
                {increases ? "+" : ""}
                {item.shap_value.toFixed(4)}
              </span>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                style={{ width: `${Math.max(2, barWidthPct)}%` }}
                className={`h-full rounded-full ${
                  increases
                    ? "bg-gradient-to-r from-amber-500 to-rose-500"
                    : "bg-gradient-to-r from-cyan-500 to-blue-500"
                }`}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
