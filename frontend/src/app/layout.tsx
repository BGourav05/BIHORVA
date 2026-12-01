import type { Metadata } from "next";
import Script from "next/script";
import { Inter, Space_Grotesk } from "next/font/google";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const spaceGrotesk = Space_Grotesk({
  variable: "--font-space-grotesk",
  subsets: ["latin"],
});

const themeInitialization = `
  (() => {
    const root = document.documentElement;
    const storageKey = "bihorva-theme";
    let preference = "system";
    try {
      const saved = window.localStorage.getItem(storageKey);
      if (saved === "light" || saved === "dark" || saved === "system") {
        preference = saved;
      }
    } catch (error) {
      console.error("Unable to read the BIHORVA theme preference.", error);
    }
    const systemPrefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.themePreference = preference;
    root.dataset.theme = preference === "system"
      ? (systemPrefersDark ? "dark" : "light")
      : preference;
    root.dataset.motionReady = "true";
  })();
`;

export const metadata: Metadata = {
  title: "BIHORVA | Intelligent Industrial Operations",
  description:
    "Engineering research platform for industrial sensor analysis, ML failure prediction, Isolation Forest anomaly detection, and SHAP explainability.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-theme="system"
      data-theme-preference="system"
      className={`${inter.variable} ${spaceGrotesk.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <head>
        <Script
          id="bihorva-theme-initialization"
          strategy="beforeInteractive"
          dangerouslySetInnerHTML={{ __html: themeInitialization }}
        />
      </head>
      <body className="flex min-h-full flex-col bg-background text-foreground">
        {children}
      </body>
    </html>
  );
}
