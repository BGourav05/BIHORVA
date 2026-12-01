export interface NavItem {
  href: string;
  label: string;
  shortTag: string;
}

export const APP_NAV_ITEMS: NavItem[] = [
  { href: "/dashboard", label: "Operations Dashboard", shortTag: "00" },
  { href: "/machine-health", label: "Machine Health", shortTag: "01" },
  { href: "/failure-analysis", label: "Failure Prediction", shortTag: "02" },
  { href: "/anomaly-detection", label: "Anomaly Detection", shortTag: "03" },
  { href: "/explainable-ai", label: "Explainable AI (SHAP)", shortTag: "04" },
];
