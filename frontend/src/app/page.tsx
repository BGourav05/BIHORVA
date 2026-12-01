import Link from "next/link";
import { HomeMetrics } from "@/components/HomeMetrics";
import { ScrollReveal } from "@/components/ScrollReveal";
import { SiteHeader } from "@/components/SiteHeader";

const platformModules = [
  {
    number: "01",
    href: "/machine-health",
    eyebrow: "SENSOR INTELLIGENCE",
    title: "Machine health",
    description:
      "Explore sensor distributions, failure comparisons, and correlations across the AI4I operating telemetry.",
    icon: "01",
  },
  {
    number: "02",
    href: "/failure-analysis",
    eyebrow: "PREDICTIVE MAINTENANCE",
    title: "Failure prediction",
    description:
      "Estimate machine failure risk with the selected Random Forest classifier and its validation threshold.",
    icon: "02",
  },
  {
    number: "03",
    href: "/anomaly-detection",
    eyebrow: "UNSUPERVISED LEARNING",
    title: "Anomaly detection",
    description:
      "Surface unusual operating patterns with an Isolation Forest trained on normal observations.",
    icon: "03",
  },
  {
    number: "04",
    href: "/explainable-ai",
    eyebrow: "MODEL TRANSPARENCY",
    title: "Explainable AI",
    description:
      "Inspect global feature importance and local SHAP contributions for individual predictions.",
    icon: "04",
  },
];

const workflow = [
  {
    number: "01",
    title: "Operational data",
    description:
      "Validate the AI4I 2020 sensor readings and separate the failure target from model inputs.",
  },
  {
    number: "02",
    title: "Engineered signals",
    description:
      "Derive thermal delta, mechanical power, and torque-wear interaction features.",
  },
  {
    number: "03",
    title: "Risk and anomalies",
    description:
      "Run supervised failure prediction alongside unsupervised anomaly scoring.",
  },
  {
    number: "04",
    title: "Interpretable output",
    description:
      "Use SHAP contributions to inspect the features that influence a prediction.",
  },
];

const technologies = [
  "Next.js",
  "TypeScript",
  "Tailwind CSS",
  "FastAPI",
  "Python",
  "Scikit-learn",
  "Random Forest",
  "XGBoost",
  "Isolation Forest",
  "SHAP",
];

function SectionHeading({
  eyebrow,
  title,
  description,
  centered = false,
}: {
  eyebrow: string;
  title: React.ReactNode;
  description: string;
  centered?: boolean;
}) {
  return (
    <div className={centered ? "mx-auto max-w-3xl text-center" : "max-w-3xl"}>
      <p className="text-xs font-bold tracking-[0.2em] text-[var(--brand)]">
        {eyebrow}
      </p>
      <h2 className="mt-4 text-3xl font-semibold leading-tight tracking-tight sm:text-4xl lg:text-5xl">
        {title}
      </h2>
      <p className="mt-5 text-base leading-7 text-muted sm:text-lg sm:leading-8">
        {description}
      </p>
    </div>
  );
}

export default function Home() {
  return (
    <main className="min-h-screen overflow-hidden bg-background text-foreground">
      <SiteHeader />

      <section className="hero-dark relative isolate flex min-h-[680px] items-center overflow-hidden bg-[#101820] text-white sm:min-h-[740px]">
        <div
          aria-hidden="true"
          className="hero-image absolute inset-0 -z-20 bg-cover bg-center"
          style={{ backgroundImage: "url('/industrial-hero.svg')" }}
        />
        <div
          aria-hidden="true"
          className="absolute inset-0 -z-10 bg-[linear-gradient(90deg,rgba(16,24,32,.98)_0%,rgba(16,24,32,.78)_42%,rgba(16,24,32,.12)_100%)]"
        />
        <div
          aria-hidden="true"
          className="absolute inset-x-0 bottom-0 -z-10 h-48 bg-gradient-to-t from-[#101820] to-transparent"
        />

        <div className="hero-copy mx-auto w-full max-w-[1440px] px-5 py-24 sm:px-8 lg:px-12 lg:py-32">
          <div className="max-w-3xl">
            <div className="mb-7 inline-flex items-center gap-2.5 rounded-full border border-white/20 bg-white/[0.06] px-4 py-2 text-xs font-medium tracking-wide text-slate-200 backdrop-blur-md">
              <span className="h-2 w-2 rounded-full bg-[var(--brand)] shadow-[0_0_14px_var(--brand)]" />
              INTELLIGENT INDUSTRIAL OPERATIONS
            </div>
            <h1 className="max-w-3xl text-4xl leading-[1.06] font-semibold tracking-[-0.04em] text-white sm:text-6xl lg:text-7xl">
              INTELLIGENCE
              <br />
              POWERING{" "}
              <span className="text-[var(--brand)]">INDUSTRY.</span>
            </h1>
            <p className="mt-7 max-w-2xl text-base leading-7 text-slate-200 sm:text-lg sm:leading-8">
              Turn machine telemetry into earlier failure warnings, operational
              anomaly signals, and explanations your engineering team can act
              on.
            </p>
            <div className="mt-9 flex flex-wrap gap-3">
              <Link
                href="#platform"
                className="inline-flex items-center gap-2 rounded-full bg-[var(--brand)] px-6 py-3.5 text-sm font-semibold text-white transition hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
              >
                Explore Platform <span aria-hidden="true">↓</span>
              </Link>
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-2 rounded-full border border-white/30 bg-transparent px-6 py-3.5 text-sm font-semibold text-white backdrop-blur-sm transition hover:border-white/60 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
              >
                View Dashboard <span aria-hidden="true">↗</span>
              </Link>
            </div>
            <div className="mt-14 flex flex-wrap gap-x-8 gap-y-3 border-t border-white/20 pt-6 text-xs text-slate-200">
              <span>Predictive maintenance research prototype</span>
              <span>UCI AI4I 2020 benchmark</span>
              <span>FastAPI + Next.js</span>
            </div>
          </div>
        </div>

        <div className="absolute right-8 bottom-10 hidden items-center gap-3 text-[10px] font-medium tracking-[0.18em] text-white/70 xl:flex">
          <span className="h-px w-12 bg-white/40" />
          INDUSTRIAL INTELLIGENCE
        </div>
      </section>

      <section id="platform" className="scroll-mt-24 bg-background py-20 sm:py-28">
        <div className="mx-auto max-w-[1440px] px-5 sm:px-8 lg:px-12">
          <ScrollReveal>
            <SectionHeading
              eyebrow="THE BIHORVA PLATFORM"
              title={
                <>
                  Machine intelligence,
                  <br className="hidden sm:block" /> built for operations.
                </>
              }
              description="A connected set of engineering tools for understanding machine condition, estimating failure risk, finding anomalous behaviour, and interpreting model output."
            />
          </ScrollReveal>

          <div className="mt-12 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {platformModules.map((module) => (
              <ScrollReveal key={module.number}>
                <Link
                  href={module.href}
                  className="group flex h-full min-h-[270px] flex-col rounded-2xl border border-[var(--border)] bg-surface p-6 shadow-sm transition duration-300 hover:-translate-y-1 hover:border-[var(--brand)]/50 hover:shadow-lg hover:shadow-[color-mix(in_srgb,var(--brand)_8%,transparent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--brand)]"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold tracking-[0.15em] text-muted">
                      {module.number}
                    </span>
                    <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[var(--brand)]/10 text-xs font-bold text-[var(--brand)] transition group-hover:bg-[var(--brand)] group-hover:text-white">
                      {module.icon}
                    </span>
                  </div>
                  <p className="mt-7 text-[10px] font-bold tracking-[0.16em] text-[var(--accent-contrast)]">
                    {module.eyebrow}
                  </p>
                  <h3 className="mt-2 text-xl font-semibold tracking-tight">
                    {module.title}
                  </h3>
                  <p className="mt-3 flex-1 text-sm leading-6 text-muted">
                    {module.description}
                  </p>
                  <span className="mt-5 inline-flex items-center gap-2 text-sm font-semibold text-[var(--brand)]">
                    Explore module{" "}
                    <span className="transition group-hover:translate-x-1" aria-hidden="true">
                      →
                    </span>
                  </span>
                </Link>
              </ScrollReveal>
            ))}
          </div>
        </div>
      </section>

      <section id="solutions" className="scroll-mt-24 bg-surface-muted py-20 sm:py-28">
        <div className="mx-auto max-w-[1440px] px-5 sm:px-8 lg:px-12">
          <ScrollReveal>
            <SectionHeading
              eyebrow="FROM DATA TO DECISION"
              title="A transparent path from sensor reading to insight."
              description="The workflow combines engineered operating signals with supervised and unsupervised learning, while keeping model explanations close to each result."
              centered
            />
          </ScrollReveal>

          <div className="mt-14 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            {workflow.map((step) => (
              <ScrollReveal key={step.number}>
                <div className="h-full rounded-2xl border border-[var(--border)] bg-surface p-6">
                  <span className="text-sm font-bold text-[var(--accent-contrast)]">
                    {step.number}
                  </span>
                  <h3 className="mt-5 text-lg font-semibold">{step.title}</h3>
                  <p className="mt-3 text-sm leading-6 text-muted">
                    {step.description}
                  </p>
                </div>
              </ScrollReveal>
            ))}
          </div>

          <div className="mt-8 rounded-2xl border border-[var(--border)] bg-background p-6 sm:p-8">
            <div className="grid gap-6 lg:grid-cols-[1fr_auto_1fr] lg:items-center">
              <div>
                <p className="text-xs font-bold tracking-[0.16em] text-[var(--brand)]">
                  FEATURE ENGINEERING
                </p>
                <p className="mt-3 text-sm leading-6 text-muted">
                  Thermal delta, mechanical power, and torque-wear interaction
                  features augment the five original sensor measurements.
                </p>
              </div>
              <div className="hidden h-12 w-px bg-[var(--border)] lg:block" />
              <div>
                <p className="text-xs font-bold tracking-[0.16em] text-[var(--accent-contrast)]">
                  MODEL TRANSPARENCY
                </p>
                <p className="mt-3 text-sm leading-6 text-muted">
                  SHAP TreeExplainer contributions make global feature
                  importance and individual prediction drivers inspectable.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="research" className="scroll-mt-24 bg-background py-20 sm:py-28">
        <div className="mx-auto max-w-[1440px] px-5 sm:px-8 lg:px-12">
          <ScrollReveal>
            <div className="mb-10 flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
              <SectionHeading
                eyebrow="MEASURED PERFORMANCE"
                title="Evidence from the AI4I benchmark."
                description="Dataset summary and selected failure-model scores are loaded from the BIHORVA API. No placeholder analytics are shown as results."
              />
              <p className="max-w-sm text-sm leading-6 text-muted lg:pb-1">
                Dataset: UCI AI4I 2020 Predictive Maintenance. The classification
                task is imbalanced, so PR-AUC is used for model selection.
              </p>
            </div>
          </ScrollReveal>

          <HomeMetrics />

          <div className="mt-8 grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
            <div className="rounded-2xl border border-[var(--border)] bg-surface p-6 sm:p-8">
              <p className="text-xs font-bold tracking-[0.16em] text-[var(--brand)]">
                MODEL SELECTION
              </p>
              <h3 className="mt-3 text-xl font-semibold">
                Cross-validation guided the choice.
              </h3>
              <p className="mt-3 text-sm leading-7 text-muted">
                Random Forest was selected using 5-fold Stratified CV PR-AUC
                (0.8693). XGBoost achieved a higher held-out test PR-AUC (0.8805
                versus 0.8416 for Random Forest), but the test score was not the
                selection criterion.
              </p>
            </div>
            <div className="rounded-2xl border border-[var(--border)] bg-surface p-6 sm:p-8">
              <p className="text-xs font-bold tracking-[0.16em] text-[var(--accent-contrast)]">
                ANOMALY ANALYSIS
              </p>
              <h3 className="mt-3 text-xl font-semibold">
                Isolation Forest, trained on normal operation.
              </h3>
              <p className="mt-3 text-sm leading-7 text-muted">
                The unsupervised model identifies outlying operating patterns
                without using failure labels in its training population.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section id="technology" className="scroll-mt-24 bg-surface-muted py-20 sm:py-28">
        <div className="mx-auto grid max-w-[1440px] gap-10 px-5 sm:px-8 lg:grid-cols-[0.9fr_1.1fr] lg:items-center lg:px-12">
          <ScrollReveal>
            <SectionHeading
              eyebrow="ENGINEERED FOR CLARITY"
              title="A modern interface over a focused ML service."
              description="BIHORVA pairs a responsive Next.js and TypeScript frontend with a Python FastAPI service for dataset analytics, model inference, anomaly detection, and SHAP explanations."
            />
          </ScrollReveal>
          <ScrollReveal>
            <div className="flex flex-wrap gap-2.5">
              {technologies.map((technology, index) => (
                <span
                  key={technology}
                  className={`rounded-full border px-4 py-2.5 text-sm font-medium transition hover:-translate-y-0.5 ${
                    index % 3 === 1
                      ? "border-[var(--accent)]/25 bg-[var(--accent)]/10 text-[var(--accent-contrast)]"
                      : "border-[var(--brand)]/20 bg-[var(--brand)]/8 text-[var(--brand)]"
                  }`}
                >
                  {technology}
                </span>
              ))}
            </div>
          </ScrollReveal>
        </div>
      </section>

      <section id="about" className="scroll-mt-24 bg-background py-20 sm:py-28">
        <div className="mx-auto max-w-4xl px-5 text-center sm:px-8">
          <ScrollReveal>
            <p className="text-xs font-bold tracking-[0.2em] text-[var(--brand)]">
              ABOUT BIHORVA
            </p>
            <h2 className="mt-4 text-3xl font-semibold tracking-tight sm:text-5xl">
              Intelligent industrial operations,
              <span className="text-[var(--brand)]"> made explainable.</span>
            </h2>
            <p className="mx-auto mt-6 max-w-3xl text-base leading-8 text-muted sm:text-lg">
              BIHORVA is an engineering-focused predictive maintenance
              research platform for exploring how machine learning, anomaly
              detection, and explainable AI can support machine health
              analysis. It is a research prototype, not a certified safety
              system.
            </p>
            <div className="mt-9 flex flex-wrap justify-center gap-3">
              <Link
                href="/dashboard"
                className="rounded-full bg-[var(--brand)] px-6 py-3.5 text-sm font-semibold text-white transition hover:brightness-110"
              >
                Open the dashboard <span aria-hidden="true">↗</span>
              </Link>
              <Link
                href="/failure-analysis"
                className="rounded-full border border-[var(--border)] px-6 py-3.5 text-sm font-semibold transition hover:border-[var(--brand)] hover:text-[var(--brand)]"
              >
                Try a failure prediction
              </Link>
            </div>
          </ScrollReveal>
        </div>
      </section>

      <footer className="border-t border-[var(--border)] bg-surface">
        <div className="mx-auto flex max-w-[1440px] flex-col gap-6 px-5 py-8 sm:px-8 md:flex-row md:items-center md:justify-between lg:px-12">
          <div>
            <p className="text-sm font-bold tracking-[0.16em]">
              BIHORVA<span className="text-[var(--accent)]">.</span>
            </p>
            <p className="mt-1 text-xs text-muted">
              Intelligent Industrial Operations & Predictive Maintenance
            </p>
          </div>
          <nav aria-label="Footer navigation" className="flex flex-wrap gap-x-5 gap-y-2 text-xs text-muted">
            <Link href="/dashboard" className="transition hover:text-[var(--brand)]">
              Dashboard
            </Link>
            <Link href="/machine-health" className="transition hover:text-[var(--brand)]">
              Machine Health
            </Link>
            <Link href="/failure-analysis" className="transition hover:text-[var(--brand)]">
              Failure Prediction
            </Link>
            <Link href="/anomaly-detection" className="transition hover:text-[var(--brand)]">
              Anomaly Detection
            </Link>
            <Link href="/explainable-ai" className="transition hover:text-[var(--brand)]">
              Explainable AI
            </Link>
          </nav>
          <p className="text-xs text-muted">© 2026 BIHORVA</p>
        </div>
      </footer>
    </main>
  );
}
