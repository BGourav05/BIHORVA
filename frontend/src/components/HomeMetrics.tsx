"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { fetchDatasetSummary, fetchModelsStatus } from "@/lib/api";
import type { DatasetSummary, ModelsStatusResponse } from "@/lib/types";

type HomeMetricsState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | {
      status: "ready";
      dataset: DatasetSummary;
      models: ModelsStatusResponse;
    };

function AnimatedMetric({
  value,
  precision = 0,
  suffix = "",
}: {
  value: number;
  precision?: number;
  suffix?: string;
}) {
  const [displayValue, setDisplayValue] = useState(0);

  useEffect(() => {
    let frameId = 0;
    const startTime = performance.now();
    const duration = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches
      ? 0
      : 900;

    const update = (now: number) => {
      const progress =
        duration === 0 ? 1 : Math.min(1, (now - startTime) / duration);
      const easedProgress = 1 - (1 - progress) ** 3;
      setDisplayValue(value * easedProgress);

      if (progress < 1) {
        frameId = window.requestAnimationFrame(update);
      }
    };

    frameId = window.requestAnimationFrame(update);
    return () => window.cancelAnimationFrame(frameId);
  }, [value]);

  const formatted =
    precision === 0
      ? Math.round(displayValue).toLocaleString()
      : displayValue.toFixed(precision);

  return (
    <span className="metric-value">
      {formatted}
      {suffix}
    </span>
  );
}

export function HomeMetrics() {
  const [retryCount, setRetryCount] = useState(0);
  const [state, setState] = useState<HomeMetricsState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;

    const loadMetrics = async () => {
      try {
        const [dataset, models] = await Promise.all([
          fetchDatasetSummary(),
          fetchModelsStatus(),
        ]);
        if (cancelled) return;
        setState({ status: "ready", dataset, models });
      } catch (error) {
        if (cancelled) return;
        setState({
          status: "error",
          message:
            error instanceof Error
              ? error.message
              : "Unable to load current BIHORVA model metrics.",
        });
      }
    };

    void loadMetrics();
    return () => {
      cancelled = true;
    };
  }, [retryCount]);

  if (state.status === "loading") {
    return (
      <div
        aria-busy="true"
        aria-live="polite"
        className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"
      >
        {["Dataset records", "Failure prevalence", "CV PR-AUC", "Test PR-AUC"].map(
          (label) => (
            <div
              key={label}
              className="min-h-32 animate-pulse rounded-2xl border border-[var(--border)] bg-surface p-5"
            >
              <span className="text-xs font-medium text-muted">{label}</span>
              <div className="mt-4 h-7 w-24 rounded bg-surface-muted" />
            </div>
          )
        )}
      </div>
    );
  }

  if (state.status === "error") {
    return (
      <div
        role="alert"
        className="flex flex-col gap-4 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-5 sm:flex-row sm:items-center sm:justify-between"
      >
        <div>
          <p className="font-semibold text-rose-700">
            Live metrics are unavailable
          </p>
          <p className="mt-1 text-sm text-rose-700">
            {state.message}
          </p>
        </div>
        <button
          type="button"
          onClick={() => setRetryCount((count) => count + 1)}
          className="shrink-0 rounded-lg border border-rose-500/40 px-4 py-2 text-sm font-semibold text-rose-700 transition hover:bg-rose-500/10"
        >
          Retry
        </button>
      </div>
    );
  }

  const { dataset, models } = state;
  const failureModel = models.failure_model.metadata;
  const selectedModelLabel = failureModel.selected_model
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
  const metricCards = [
    {
      label: "Dataset records",
      value: dataset.records,
      hint: dataset.dataset,
      precision: 0,
      suffix: "",
    },
    {
      label: "Failure prevalence",
      value: dataset.failure_percentage,
      hint: `${dataset.failure_records.toLocaleString()} failure records`,
      precision: 2,
      suffix: "%",
    },
    {
      label: "Stratified CV PR-AUC",
      value: failureModel.oof_cv_pr_auc,
      hint: "Selected failure model · 5 folds",
      precision: 4,
      suffix: "",
    },
    {
      label: "Held-out test PR-AUC",
      value: failureModel.test_pr_auc,
      hint: `${selectedModelLabel} · test split`,
      precision: 4,
      suffix: "",
    },
  ];

  return (
    <div>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {metricCards.map((metric, index) => (
          <div
            key={metric.label}
            className="rounded-2xl border border-[var(--border)] bg-surface p-5 shadow-sm transition hover:-translate-y-0.5 hover:border-[var(--brand)]/35"
            style={{ transitionDelay: `${index * 45}ms` }}
          >
            <div className="text-[11px] font-semibold tracking-[0.12em] text-muted">
              {metric.label}
            </div>
            <div className="mt-3 text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              <AnimatedMetric
                value={metric.value}
                precision={metric.precision}
                suffix={metric.suffix}
              />
            </div>
            <div className="mt-2 truncate text-xs text-muted" title={metric.hint}>
              {metric.hint}
            </div>
          </div>
        ))}
      </div>

      <div className="mt-4 flex flex-col gap-3 rounded-2xl border border-[var(--border)] bg-surface-muted/70 p-4 text-sm sm:flex-row sm:items-center sm:justify-between">
        <p className="text-secondary">
          Failure model selection:{" "}
          <span className="font-semibold text-foreground">
            {selectedModelLabel}
          </span>{" "}
          by {failureModel.selection_criterion}
        </p>
        <Link
          href="/dashboard"
          className="shrink-0 font-semibold text-[var(--brand)] transition hover:underline"
        >
          Explore model results <span aria-hidden="true">↗</span>
        </Link>
      </div>
    </div>
  );
}
