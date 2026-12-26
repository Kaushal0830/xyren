import type {
  AlertExplanation,
  AnalyzeResponse,
  CsvIngestResponse,
  DetectionResult,
  EmailAlertResponse,
  EmailStatusResponse,
  FeatureContribution,
  FlowContext,
  HealthResponse,
  MetricsApiResponse,
  ReplayBatchResponse,
  StreamSummary,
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

export function fetchReplayStreams(): Promise<StreamSummary[]> {
  return requestJson<StreamSummary[]>("/api/replay/streams");
}

export function shuffleLiveStream(): Promise<StreamSummary> {
  return requestJson<StreamSummary>("/api/replay/shuffle", { method: "POST" });
}

export function fetchReplayBatch(
  offset: number,
  limit = 8,
  stream = "heldout_mixed"
): Promise<ReplayBatchResponse> {
  return requestJson<ReplayBatchResponse>(
    `/api/replay/batch?offset=${offset}&limit=${limit}&stream=${encodeURIComponent(stream)}`
  );
}

export function ingestRawCsv(payload: {
  filename: string;
  csv_text: string;
  max_rows?: number;
}): Promise<CsvIngestResponse> {
  return requestJson<CsvIngestResponse>("/api/ingest/csv", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function analyzeFlow(payload: {
  features: Record<string, number>;
  context?: FlowContext | null;
  explain_benign?: boolean;
  bypass_cache?: boolean;
}): Promise<AnalyzeResponse> {
  return requestJson<AnalyzeResponse>("/api/analyze", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getSampleCsvDownloadUrl(): string {
  return `${API_BASE}/api/ingest/sample-csv`;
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
