"use client";

import { useEffect, useRef, useState } from "react";
import { API_BASE_URL, fetchHealth } from "@/lib/api";

type ConnectionState = "checking" | "online" | "degraded" | "offline";

export function ApiStatusPill() {
  const [state, setState] = useState<ConnectionState>("checking");
  const [detail, setDetail] = useState<string>("Connecting to FastAPI...");
  const [checkKey, setCheckKey] = useState(0);
  const requestVersion = useRef(0);

  const checkConnection = () => {
    requestVersion.current += 1;
    setState("checking");
    setCheckKey((key) => key + 1);
  };

  useEffect(() => {
    const requestId = ++requestVersion.current;
    let cancelled = false;

    const check = async () => {
      try {
        const res = await fetchHealth();
        if (cancelled || requestId !== requestVersion.current) return;
        if (res.status === "healthy" && res.models_ready && res.dataset_ready) {
          setState("online");
          setDetail("FastAPI + ML engine online");
        } else {
          setState("degraded");
          setDetail("API running (models or dataset missing)");
        }
      } catch {
        if (cancelled || requestId !== requestVersion.current) return;
        setState("offline");
        setDetail(`FastAPI offline (${API_BASE_URL})`);
      }
    };

    void check();
    return () => {
      cancelled = true;
    };
  }, [checkKey]);

  const badgeStyles: Record<ConnectionState, string> = {
    checking: "border-slate-600/50 bg-slate-800/60 text-slate-300",
    online: "border-emerald-400/35 bg-emerald-400/10 text-emerald-300",
    degraded: "border-amber-400/40 bg-amber-400/10 text-amber-300",
    offline: "border-rose-400/40 bg-rose-500/10 text-rose-300",
  };

  const dotStyles: Record<ConnectionState, string> = {
    checking: "bg-slate-400 animate-pulse",
    online: "bg-emerald-400",
    degraded: "bg-amber-400",
    offline: "bg-rose-400",
  };

  const labelText: Record<ConnectionState, string> = {
    checking: "Checking API",
    online: "API Online",
    degraded: "API Degraded",
    offline: "API Offline",
  };

  return (
    <button
      type="button"
      onClick={() => void checkConnection()}
      title={`${detail} — Click to re-check`}
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition hover:brightness-110 ${badgeStyles[state]}`}
    >
      <span className={`h-2 w-2 rounded-full ${dotStyles[state]}`} />
      <span>{labelText[state]}</span>
    </button>
  );
}
