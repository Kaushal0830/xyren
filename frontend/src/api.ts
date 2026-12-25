import type {
  AlertExplanation,
  DetectionResult,
  EmailAlertResponse,
  EmailStatusResponse,
  FeatureContribution,
  FlowContext,
  HealthResponse,
  MetricsApiResponse,
  ReplayBatchResponse,
  TrafficClass,
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL || "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchMetrics(): Promise<MetricsApiResponse> {
  return requestJson<MetricsApiResponse>("/api/metrics");
}

export function fetchReplayBatch(offset: number, limit = 8): Promise<ReplayBatchResponse> {
  return requestJson<ReplayBatchResponse>(`/api/replay/batch?offset=${offset}&limit=${limit}`);
}

export function requestExplanation(payload: {
  predicted_class: TrafficClass;
  confidence: number;
  features: Record<string, number>;
  top_feature_contributions: FeatureContribution[];
  context?: FlowContext;
  bypass_cache?: boolean;
}): Promise<AlertExplanation> {
  return requestJson<AlertExplanation>("/api/explain", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchEmailStatus(): Promise<EmailStatusResponse> {
  return requestJson<EmailStatusResponse>("/api/alerts/email/status");
}

export function sendEmailAlert(payload: {
  recipient?: string;
  detection: DetectionResult;
  explanation?: AlertExplanation | null;
  context?: FlowContext | null;
  features: Record<string, number>;
  force?: boolean;
}): Promise<EmailAlertResponse> {
  return requestJson<EmailAlertResponse>("/api/alerts/email/send", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
