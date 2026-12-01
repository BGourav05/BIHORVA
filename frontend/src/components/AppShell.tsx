"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { SiteHeader } from "./SiteHeader";
import { APP_NAV_ITEMS } from "@/lib/navigation";

export { APP_NAV_ITEMS } from "@/lib/navigation";
export type { NavItem } from "@/lib/navigation";

interface AppShellProps {
  title: string;
  subtitle: string;
  badge?: string;
  children: React.ReactNode;
}

export function AppShell({ title, subtitle, badge, children }: AppShellProps) {
  const pathname = usePathname();

  return (
    <div className="min-h-screen bg-background text-foreground">
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="absolute -top-40 right-0 h-[420px] w-[420px] rounded-full bg-[var(--brand)]/5 blur-[140px]" />
        <div className="absolute bottom-0 left-0 h-80 w-80 rounded-full bg-[var(--accent)]/5 blur-[120px]" />
      </div>

      <SiteHeader />

      <div className="relative mx-auto flex max-w-[1440px] gap-6 px-4 py-6 sm:px-6 lg:px-8">
        <aside className="hidden w-64 shrink-0 lg:block">
          <div className="sticky top-24 space-y-6 rounded-2xl border border-white/10 bg-[#0b1320]/90 p-4 backdrop-blur-xl">
            <div>
              <div className="px-2 text-[10px] font-bold tracking-[0.22em] text-slate-400">
                CONTROL MODULES
              </div>
              <nav aria-label="Operations modules" className="mt-3 space-y-1.5">
                {APP_NAV_ITEMS.map((item) => {
                  const active = pathname === item.href;
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      aria-current={active ? "page" : undefined}
                      className={`flex items-center justify-between rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                        active
                          ? "border border-cyan-400/40 bg-gradient-to-r from-cyan-400/15 to-blue-500/10 text-cyan-200 shadow-sm shadow-cyan-500/10"
                          : "border border-transparent text-slate-300 hover:border-white/10 hover:bg-white/[0.04] hover:text-white"
                      }`}
                    >
                      <span>{item.label}</span>
                      <span
                        className={`font-mono text-[11px] ${
                          active ? "text-cyan-300" : "text-slate-500"
                        }`}
                      >
                        {item.shortTag}
                      </span>
                    </Link>
                  );
                })}
              </nav>
            </div>

            <div className="rounded-xl border border-cyan-400/15 bg-cyan-400/[0.04] p-3.5 text-xs leading-relaxed text-slate-400">
              <div className="font-semibold text-cyan-300">
                Research Prototype
              </div>
              <p className="mt-1">
                UCI AI4I 2020 telemetry, Random Forest failure prediction,
                Isolation Forest anomaly detection, and SHAP TreeExplainer.
              </p>
            </div>
          </div>
        </aside>

        <main className="min-w-0 flex-1 space-y-6 pb-12">
          <section className="rounded-2xl border border-white/10 bg-[#0b1320]/85 p-6 backdrop-blur-xl">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                {badge && (
                  <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-cyan-400/25 bg-cyan-400/10 px-3 py-1 text-[11px] font-semibold tracking-wider text-cyan-300">
                    {badge}
                  </div>
                )}
                <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
                  {title}
                </h1>
                <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
                  {subtitle}
                </p>
              </div>
              <Link
                href="/dashboard"
                className="rounded-lg border border-white/15 bg-white/[0.03] px-3.5 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-400/40 hover:text-cyan-200"
              >
                Dashboard Overview
              </Link>
            </div>
          </section>

          {children}
        </main>
      </div>
    </div>
  );
}
