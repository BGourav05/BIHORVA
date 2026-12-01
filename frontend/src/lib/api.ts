import type {
  AnomalyOverviewResponse,
  DatasetSummary,
  EdaMonitoringResponse,
  ExplainPredictionResponse,
  GlobalExplainResponse,
  HealthResponse,
  ModelsStatusResponse,
  PredictionResponse,
  SensorInputPayload,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiClientError extends Error {
  status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

export function getFigureUrl(relativePath: string | null): string | null {
  if (!relativePath) return null;
  if (relativePath.startsWith("http://") || relativePath.startsWith("https://")) {
    return relativePath;
  }
  return `${API_BASE_URL}${relativePath.startsWith("/") ? "" : "/"}${relativePath}`;
}

async function requestJson<T>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options?.headers ?? {}),
      },
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `API request failed (${response.status})`;
      try {
        const body = (await response.json()) as {
          detail?: string | Array<{ msg?: string; loc?: (string | number)[] }>;
        };
        if (typeof body.detail === "string") {
          detail = body.detail;
        } else if (Array.isArray(body.detail) && body.detail.length > 0) {
          detail = body.detail
            .map((item) => {
              const field = item.loc ? item.loc.slice(1).join(".") : "input";
              return `${field}: ${item.msg ?? "Invalid value"}`;
            })
            .join("; ");
        }
      } catch {
        // Fallback to HTTP status message when response is not JSON.
      }
      throw new ApiClientError(detail, response.status);
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError(
        `Request to BIHORVA API (${API_BASE_URL}) timed out.`,
        408
      );
    }
    throw new ApiClientError(
      `Unable to reach BIHORVA API at ${API_BASE_URL}. Ensure FastAPI is running on port 8000.`,
      0
    );
  } finally {
    clearTimeout(timeout);
  }
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { cache: "no-store" });
}

export function fetchDatasetSummary(): Promise<DatasetSummary> {
  return requestJson<DatasetSummary>("/api/dataset/summary", {
    cache: "no-store",
  });
}

export function fetchModelsStatus(): Promise<ModelsStatusResponse> {
  return requestJson<ModelsStatusResponse>("/api/models/status", {
    cache: "no-store",
  });
}

export function fetchEdaMonitoring(): Promise<EdaMonitoringResponse> {
  return requestJson<EdaMonitoringResponse>("/api/eda/monitoring", {
    cache: "no-store",
  });
}

export function fetchAnomalyOverview(): Promise<AnomalyOverviewResponse> {
  return requestJson<AnomalyOverviewResponse>("/api/anomaly/overview", {
    cache: "no-store",
  });
}

export function fetchGlobalExplanation(): Promise<GlobalExplainResponse> {
  return requestJson<GlobalExplainResponse>("/api/explain/global", {
    cache: "no-store",
  });
}

export function predictMachineHealth(
  payload: SensorInputPayload
): Promise<PredictionResponse> {
  return requestJson<PredictionResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function explainMachinePrediction(
  payload: SensorInputPayload
): Promise<ExplainPredictionResponse> {
  return requestJson<ExplainPredictionResponse>("/api/explain/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
