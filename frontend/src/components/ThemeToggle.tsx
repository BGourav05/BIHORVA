"use client";

import { useEffect, useSyncExternalStore } from "react";

type ThemePreference = "system" | "light" | "dark";

const STORAGE_KEY = "bihorva-theme";
const THEME_CHANGE_EVENT = "bihorva-theme-change";
const THEME_PREFERENCES: ThemePreference[] = ["system", "light", "dark"];

function getThemePreference(): ThemePreference {
  const preference = document.documentElement.dataset.themePreference;
  return preference === "light" || preference === "dark" ? preference : "system";
}

function subscribeToThemeChanges(callback: () => void) {
  document.addEventListener(THEME_CHANGE_EVENT, callback);
  return () => document.removeEventListener(THEME_CHANGE_EVENT, callback);
}

function getServerThemePreference(): ThemePreference {
  return "system";
}

function applyThemePreference(preference: ThemePreference) {
  const root = document.documentElement;
  const systemPrefersDark = window.matchMedia(
    "(prefers-color-scheme: dark)"
  ).matches;

  root.dataset.themePreference = preference;
  root.dataset.theme =
    preference === "system"
      ? systemPrefersDark
        ? "dark"
        : "light"
      : preference;
  document.dispatchEvent(new Event(THEME_CHANGE_EVENT));

  try {
    window.localStorage.setItem(STORAGE_KEY, preference);
  } catch (error) {
    console.error("Unable to save the BIHORVA theme preference.", error);
  }
}

export function ThemeToggle() {
  const preference = useSyncExternalStore(
    subscribeToThemeChanges,
    getThemePreference,
    getServerThemePreference
  );
  const nextPreference =
    THEME_PREFERENCES[
      (THEME_PREFERENCES.indexOf(preference) + 1) % THEME_PREFERENCES.length
    ];

  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    const updateSystemTheme = () => {
      const root = document.documentElement;
      if (root.dataset.themePreference !== "system") return;
      root.dataset.theme = mediaQuery.matches ? "dark" : "light";
      document.dispatchEvent(new Event(THEME_CHANGE_EVENT));
    };

    mediaQuery.addEventListener("change", updateSystemTheme);
    return () => mediaQuery.removeEventListener("change", updateSystemTheme);
  }, []);

  return (
    <button
      type="button"
      onClick={() => applyThemePreference(nextPreference)}
      aria-label={`Color theme: ${preference}. Activate to use ${nextPreference} theme.`}
      title={`Theme: ${preference} · switch to ${nextPreference}`}
      className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-current/15 bg-surface text-foreground transition hover:border-[var(--brand)] hover:text-[var(--brand)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand)]"
    >
      <svg
        aria-hidden="true"
        className="theme-toggle-icon theme-icon-system h-5 w-5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <rect x="3.5" y="4.5" width="17" height="12" rx="2" />
        <path d="M8 20h8M12 16.5V20" />
      </svg>
      <svg
        aria-hidden="true"
        className="theme-toggle-icon theme-icon-light h-5 w-5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <circle cx="12" cy="12" r="3.8" />
        <path d="M12 2.5v2M12 19.5v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2.5 12h2m15 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" />
      </svg>
      <svg
        aria-hidden="true"
        className="theme-toggle-icon theme-icon-dark h-5 w-5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
      >
        <path d="M20.2 15.7A8.3 8.3 0 0 1 8.3 3.8 8.4 8.4 0 1 0 20.2 15.7Z" />
      </svg>
    </button>
  );
}
