"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { ApiStatusPill } from "./ApiStatusPill";
import { ThemeToggle } from "./ThemeToggle";
import { APP_NAV_ITEMS } from "@/lib/navigation";

const SITE_NAVIGATION = [
  { href: "/", label: "Home" },
  { href: "/#platform", label: "Platform" },
  { href: "/#solutions", label: "Solutions" },
  { href: "/#technology", label: "Technology" },
  { href: "/#research", label: "Research" },
  { href: "/#about", label: "About" },
];

export function SiteHeader() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  const closeMobileMenu = () => setMobileOpen(false);

  return (
    <header className="sticky top-0 z-50 border-b border-[var(--border)] bg-background/90 backdrop-blur-xl">
      <div className="mx-auto flex min-h-[76px] max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <Link
          href="/"
          className="flex shrink-0 items-center gap-3"
          aria-label="BIHORVA home"
          onClick={closeMobileMenu}
        >
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--brand)] text-lg font-bold text-white shadow-lg shadow-[color-mix(in_srgb,var(--brand)_22%,transparent)]">
            B
          </span>
          <span>
            <span className="block text-base font-bold tracking-[0.16em]">
              BIHORVA<span className="text-[var(--accent)]">.</span>
            </span>
            <span className="hidden text-[9px] font-medium tracking-[0.18em] text-muted sm:block">
              INDUSTRIAL INTELLIGENCE
            </span>
          </span>
        </Link>

        <nav
          aria-label="Main navigation"
          className="hidden items-center gap-5 text-sm font-medium text-muted xl:flex 2xl:gap-7"
        >
          {SITE_NAVIGATION.map((item) => (
            <Link
              key={item.label}
              href={item.href}
              aria-current={
                item.href === "/" && pathname === "/" ? "page" : undefined
              }
              className="whitespace-nowrap transition-colors hover:text-[var(--brand)]"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-2 sm:gap-3">
          <div className="hidden 2xl:block">
            <ApiStatusPill />
          </div>
          <ThemeToggle />
          <Link
            href="/dashboard"
            className="hidden items-center gap-2 rounded-full bg-[var(--brand)] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand)] sm:inline-flex"
          >
            Dashboard <span aria-hidden="true">↗</span>
          </Link>
          <button
            type="button"
            aria-label={mobileOpen ? "Close navigation" : "Open navigation"}
            aria-expanded={mobileOpen}
            aria-controls="mobile-navigation"
            onClick={() => setMobileOpen((open) => !open)}
            className="inline-flex h-10 w-10 items-center justify-center rounded-full border border-current/15 bg-surface text-foreground transition hover:border-[var(--brand)] hover:text-[var(--brand)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand)] xl:hidden"
          >
            {mobileOpen ? (
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                className="h-5 w-5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
              >
                <path d="m6 6 12 12M18 6 6 18" />
              </svg>
            ) : (
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                className="h-5 w-5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
              >
                <path d="M4 7h16M4 12h16M4 17h16" />
              </svg>
            )}
          </button>
        </div>
      </div>

      <div
        id="mobile-navigation"
        className={`border-t border-[var(--border)] bg-background px-4 py-4 xl:hidden ${
          mobileOpen ? "block" : "hidden"
        }`}
      >
        <nav aria-label="Mobile main navigation" className="grid gap-1">
          {SITE_NAVIGATION.map((item) => (
            <Link
              key={item.label}
              href={item.href}
              onClick={closeMobileMenu}
              className="rounded-lg px-3 py-2.5 text-sm font-medium text-secondary transition hover:bg-surface-muted hover:text-[var(--brand)]"
            >
              {item.label}
            </Link>
          ))}
          <Link
            href="/dashboard"
            onClick={closeMobileMenu}
            className="mt-1 rounded-lg bg-[var(--brand)] px-3 py-2.5 text-sm font-semibold text-white"
          >
            Open Dashboard
          </Link>
          <div className="mt-3 border-t border-[var(--border)] pt-3">
            <p className="px-3 pb-2 text-[10px] font-bold tracking-[0.18em] text-muted">
              OPERATIONS MODULES
            </p>
            {APP_NAV_ITEMS.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                onClick={closeMobileMenu}
                className={`flex items-center justify-between rounded-lg px-3 py-2.5 text-sm transition hover:bg-surface-muted ${
                  pathname === item.href
                    ? "font-semibold text-[var(--brand)]"
                    : "text-secondary"
                }`}
              >
                <span>{item.label}</span>
                <span className="font-mono text-xs text-muted">
                  {item.shortTag}
                </span>
              </Link>
            ))}
          </div>
        </nav>
      </div>
    </header>
  );
}
