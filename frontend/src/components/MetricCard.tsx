interface MetricCardProps {
  label: string;
  value: string;
  hint?: string;
  accent?: "cyan" | "blue" | "emerald" | "amber" | "rose";
}

const ACCENT_MAP = {
  cyan: "border-cyan-400/25 text-cyan-300",
  blue: "border-blue-400/25 text-blue-300",
  emerald: "border-emerald-400/25 text-emerald-300",
  amber: "border-amber-400/25 text-amber-300",
  rose: "border-rose-400/25 text-rose-300",
};

export function MetricCard({
  label,
  value,
  hint,
  accent = "cyan",
}: MetricCardProps) {
  return (
    <div
      className={`rounded-2xl border bg-[#0d1624]/90 p-5 backdrop-blur-xl transition hover:bg-[#101c2d] ${ACCENT_MAP[accent]}`}
    >
      <div className="text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
        {label}
      </div>
      <div className="metric-value mt-2.5 font-sans text-2xl font-bold tabular-nums sm:text-3xl">
        {value}
      </div>
      {hint && <div className="mt-1.5 text-xs text-slate-400">{hint}</div>}
    </div>
  );
}

export function LoadingPanel({ message }: { message: string }) {
  return (
    <div className="flex items-center gap-3 rounded-2xl border border-cyan-400/20 bg-[#0d1624]/90 p-6 text-sm text-slate-300">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
      <span>{message}</span>
    </div>
  );
}

export function ErrorPanel({
  title,
  message,
  onRetry,
}: {
  title: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-6 text-rose-100">
      <div className="text-sm font-bold text-rose-300">{title}</div>
      <p className="mt-1.5 text-sm text-rose-100/90">{message}</p>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-4 rounded-lg border border-rose-300/40 bg-rose-500/20 px-4 py-2 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/30"
        >
          Retry Connection
        </button>
      )}
    </div>
  );
}
