import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Pause,
  Play,
  RotateCcw,
  Shield,
  SkipForward,
} from "lucide-react";
import { fetchHealth, fetchMetrics, fetchReplayBatch, requestExplanation } from "./api";
import { AlertInspector } from "./components/AlertInspector";
import { ModelDiagnostics } from "./components/ModelDiagnostics";
import { TimelineChart } from "./components/TimelineChart";
import type {
  AlertRecord,
  HealthResponse,
  MetricsApiResponse,
  ReplayFlowItem,
  TimelineBucket,
  TrafficClass,
} from "./types";

type ActiveTab = "replay" | "diagnostics";
type AlertFilter = "ALL" | "DDoS" | "PortScan" | "BruteForce";

const BATCH_SIZE = 8;

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("replay");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsApiResponse | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  // Replay state
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [offset, setOffset] = useState<number>(0);
  const [totalFlows, setTotalFlows] = useState<number>(0);
  const [hasMore, setHasMore] = useState<boolean>(true);
  const [isFetchingBatch, setIsFetchingBatch] = useState<boolean>(false);

  // Counters & timeline
  const [counts, setCounts] = useState<Record<TrafficClass, number>>({
    BENIGN: 0,
    DDoS: 0,
    PortScan: 0,
    BruteForce: 0,
  });
  const [avgLatencyMs, setAvgLatencyMs] = useState<number>(0);
  const [buckets, setBuckets] = useState<TimelineBucket[]>([]);

  // Alerts (flagged attacks) + async LLM explanations
  const [alerts, setAlerts] = useState<AlertRecord[]>([]);
  const [selectedSeqId, setSelectedSeqId] = useState<number | null>(null);
  const [alertFilter, setAlertFilter] = useState<AlertFilter>("ALL");

  const offsetRef = useRef(0);
  const tickRef = useRef(0);
  const latencySamplesRef = useRef<number[]>([]);
  const fetchingRef = useRef(false);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setTotalFlows(h.replay_flows_available);
        setApiError(null);
      })
      .catch((err) => {
        setApiError(
          `Cannot reach FastAPI backend (${err instanceof Error ? err.message : String(err)}). Start uvicorn on port 8000.`
        );
      });
  }, []);

  useEffect(() => {
    if (activeTab === "diagnostics" && !metrics && !metricsLoading) {
      setMetricsLoading(true);
      fetchMetrics()
        .then((m) => setMetrics(m))
        .catch(() => {})
        .finally(() => setMetricsLoading(false));
    }
  }, [activeTab, metrics, metricsLoading]);

  const explainAlertAsync = useCallback(
    async (item: ReplayFlowItem, bypassCache = false) => {
      try {
        const explanation = await requestExplanation({
          predicted_class: item.detection.predicted_class,
          confidence: item.detection.confidence,
          features: item.features,
          top_feature_contributions: item.detection.top_feature_contributions,
          context: item.context,
          bypass_cache: bypassCache,
        });
        setAlerts((prev) =>
          prev.map((a) =>
            a.item.seq_id === item.seq_id
              ? { ...a, explanation, explanationStatus: "ready" }
              : a
          )
        );
      } catch {
        setAlerts((prev) =>
          prev.map((a) =>
            a.item.seq_id === item.seq_id
              ? { ...a, explanationStatus: "error" }
              : a
          )
        );
      }
    },
    []
  );

  const stepReplay = useCallback(async () => {
    if (fetchingRef.current) return;
    fetchingRef.current = true;
    setIsFetchingBatch(true);

    try {
      const batch = await fetchReplayBatch(offsetRef.current, BATCH_SIZE);
      setApiError(null);
      setTotalFlows(batch.total_flows);
      setHasMore(batch.has_more);

      if (batch.flows.length === 0) {
        setIsPlaying(false);
        return;
      }

      offsetRef.current += batch.flows.length;
      setOffset(offsetRef.current);

      const batchCounts: Record<TrafficClass, number> = {
        BENIGN: 0,
        DDoS: 0,
        PortScan: 0,
        BruteForce: 0,
      };
      const newAlerts: AlertRecord[] = [];

      for (const flow of batch.flows) {
        const cls = flow.detection.predicted_class;
        batchCounts[cls] += 1;
        latencySamplesRef.current.push(flow.detection.inference_latency_ms);
        if (flow.detection.is_attack) {
          newAlerts.push({
            item: flow,
            explanation: null,
            explanationStatus: "pending",
          });
        }
      }

      const samples = latencySamplesRef.current.slice(-200);
      latencySamplesRef.current = samples;
      const meanLat = samples.reduce((a, b) => a + b, 0) / Math.max(1, samples.length);
      setAvgLatencyMs(meanLat);

      setCounts((prev) => ({
        BENIGN: prev.BENIGN + batchCounts.BENIGN,
        DDoS: prev.DDoS + batchCounts.DDoS,
        PortScan: prev.PortScan + batchCounts.PortScan,
        BruteForce: prev.BruteForce + batchCounts.BruteForce,
      }));

      tickRef.current += 1;
      const lastTs = batch.flows[batch.flows.length - 1].context.timestamp || `Tick ${tickRef.current}`;
      setBuckets((prev) => [
        ...prev,
        {
          tick: tickRef.current,
          timestamp: lastTs,
          ...batchCounts,
        },
      ]);

      if (newAlerts.length > 0) {
        setAlerts((prev) => [...newAlerts.reverse(), ...prev].slice(0, 250));
        setSelectedSeqId((curr) => curr ?? newAlerts[0].item.seq_id);
        // Trigger async LLM explanations without blocking flow ingestion
        for (const alertRec of newAlerts) {
          void explainAlertAsync(alertRec.item, false);
        }
      }

      if (!batch.has_more) {
        setIsPlaying(false);
      }
    } catch (err) {
      setIsPlaying(false);
      setApiError(
        `Replay request failed: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      fetchingRef.current = false;
      setIsFetchingBatch(false);
    }
  }, [explainAlertAsync]);

  useEffect(() => {
    if (!isPlaying) return;
    const intervalMs = Math.max(300, Math.round(1400 / speed));
    const timer = window.setInterval(() => {
      void stepReplay();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speed, stepReplay]);

  const handleReset = () => {
    setIsPlaying(false);
    offsetRef.current = 0;
    tickRef.current = 0;
    latencySamplesRef.current = [];
    setOffset(0);
    setHasMore(true);
    setCounts({ BENIGN: 0, DDoS: 0, PortScan: 0, BruteForce: 0 });
    setAvgLatencyMs(0);
    setBuckets([]);
    setAlerts([]);
    setSelectedSeqId(null);
  };

  const handleRegenerate = (alertRec: AlertRecord) => {
    setAlerts((prev) =>
      prev.map((a) =>
        a.item.seq_id === alertRec.item.seq_id
          ? { ...a, explanationStatus: "pending" }
          : a
      )
    );
    void explainAlertAsync(alertRec.item, true);
  };

  const totalProcessed = counts.BENIGN + counts.DDoS + counts.PortScan + counts.BruteForce;
  const totalAlerts = counts.DDoS + counts.PortScan + counts.BruteForce;
  const filteredAlerts =
    alertFilter === "ALL"
      ? alerts
      : alerts.filter((a) => a.item.detection.predicted_class === alertFilter);
  const selectedAlert =
    alerts.find((a) => a.item.seq_id === selectedSeqId) ?? filteredAlerts[0] ?? null;

  const progressPct = totalFlows > 0 ? Math.min(100, (offset / totalFlows) * 100) : 0;

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="top-header">
        <div className="brand-block">
          <div className="brand-icon">
            <Shield size={22} />
          </div>
          <div>
            <h1 className="brand-title">NetGuard AI &mdash; Network Traffic Anomaly Detector</h1>
            <p className="brand-subtitle">
              CICIDS2017 Hybrid IDS: XGBoost Inline Detection + Constrained Two-Line LLM Explanation Layer
            </p>
          </div>
        </div>

        <div className="header-right">
          {health && (
            <>
              <span className="status-pill" title="Loaded XGBoost detection model">
                <span className="status-dot" />
                ML: {health.model_version} ({health.feature_count} features)
              </span>
              <span className="status-pill" title="LLM explanation backend status">
                <span className={`status-dot ${health.llm_mode === "live_llm" ? "" : "warn"}`} />
                LLM: {health.llm_mode === "live_llm" ? `${health.llm_provider} live` : "template fallback"}
              </span>
            </>
          )}

          <div className="tab-group">
            <button
              className={`tab-btn ${activeTab === "replay" ? "active" : ""}`}
              onClick={() => setActiveTab("replay")}
            >
              <Activity size={14} />
              Live Traffic Replay
            </button>
            <button
              className={`tab-btn ${activeTab === "diagnostics" ? "active" : ""}`}
              onClick={() => setActiveTab("diagnostics")}
            >
              <BarChart3 size={14} />
              Model Diagnostics &amp; FP Analysis
            </button>
          </div>
        </div>
      </header>

      {apiError && (
        <div
          className="card"
          style={{
            marginBottom: "16px",
            borderColor: "rgba(244, 63, 94, 0.5)",
            background: "rgba(244, 63, 94, 0.08)",
            color: "#fecdd3",
            fontSize: "0.85rem",
          }}
        >
          {apiError}
        </div>
      )}

      {activeTab === "replay" ? (
        <>
          {/* Replay Control Bar */}
          <section className="control-bar">
            <div className="control-buttons">
              <button
                className="btn btn-primary"
                onClick={() => {
                  if (!isPlaying && offset === 0) {
                    void stepReplay();
                  }
                  setIsPlaying((p) => !p);
                }}
                disabled={!hasMore && offset > 0}
              >
                {isPlaying ? <Pause size={15} /> : <Play size={15} />}
                {isPlaying ? "Pause Replay" : offset === 0 ? "Play Replay" : "Resume Replay"}
              </button>

              <button
                className="btn"
                onClick={() => void stepReplay()}
                disabled={isFetchingBatch || !hasMore}
              >
                <SkipForward size={15} />
                Step ({BATCH_SIZE} flows)
              </button>

              <button className="btn" onClick={handleReset}>
                <RotateCcw size={15} />
                Reset
              </button>

              <div className="speed-group">
                <span style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginRight: "4px" }}>
                  Speed:
                </span>
                {[1, 2, 4].map((s) => (
                  <button
                    key={s}
                    className={`speed-btn ${speed === s ? "active" : ""}`}
                    onClick={() => setSpeed(s)}
                  >
                    {s}x
                  </button>
                ))}
              </div>
            </div>

            <div className="progress-block">
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
              <span className="mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)", whiteSpace: "nowrap" }}>
                {offset} / {totalFlows || "—"} flows
              </span>
            </div>
          </section>

          {/* KPI Summary Cards */}
          <section className="kpi-grid">
            <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-ml)" }}>
              <div className="kpi-label">
                <span>Flows Analyzed</span>
                <span className="mono">{avgLatencyMs.toFixed(2)} ms</span>
              </div>
              <div className="kpi-value">{totalProcessed.toLocaleString()}</div>
              <div className="kpi-sub">
                {totalAlerts} flagged ({totalProcessed > 0 ? ((totalAlerts / totalProcessed) * 100).toFixed(1) : "0.0"}%)
              </div>
            </div>

            <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-benign)" }}>
              <div className="kpi-label">Benign Traffic</div>
              <div className="kpi-value" style={{ color: "#34d399" }}>
                {counts.BENIGN.toLocaleString()}
              </div>
              <div className="kpi-sub">Passed inline without LLM call</div>
            </div>

            <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-ddos)" }}>
              <div className="kpi-label">DDoS Alerts</div>
              <div className="kpi-value" style={{ color: "#fb7185" }}>
                {counts.DDoS.toLocaleString()}
              </div>
              <div className="kpi-sub">SYN flood / volumetric bursts</div>
            </div>

            <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-portscan)" }}>
              <div className="kpi-label">PortScan Alerts</div>
              <div className="kpi-value" style={{ color: "#fbbf24" }}>
                {counts.PortScan.toLocaleString()}
              </div>
              <div className="kpi-sub">Short zero-payload port probes</div>
            </div>

            <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-bruteforce)" }}>
              <div className="kpi-label">BruteForce Alerts</div>
              <div className="kpi-value" style={{ color: "#c084fc" }}>
                {counts.BruteForce.toLocaleString()}
              </div>
              <div className="kpi-sub">SSH / FTP credential stuffing</div>
            </div>
          </section>

          {/* Live Traffic Timeline */}
          <TimelineChart buckets={buckets} />

          {/* Split Workspace: Alert Feed + Separated Inspector */}
          <section className="workspace-grid">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Live Alert Feed ({filteredAlerts.length})</h3>
                <div className="filter-row">
                  {(["ALL", "DDoS", "PortScan", "BruteForce"] as const).map((f) => (
                    <button
                      key={f}
                      className={`filter-pill ${alertFilter === f ? "active" : ""}`}
                      onClick={() => setAlertFilter(f)}
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>

              {filteredAlerts.length === 0 ? (
                <div className="empty-state">
                  {totalProcessed === 0
                    ? "No flows replayed yet. Click Play Replay to start streaming CICIDS2017 traffic."
                    : "No alerts matching this filter yet."}
                </div>
              ) : (
                <div className="alert-list">
                  {filteredAlerts.map((rec) => {
                    const { item, explanation, explanationStatus } = rec;
                    const isSelected = selectedAlert?.item.seq_id === item.seq_id;
                    const isFp = item.ground_truth === "BENIGN";
                    return (
                      <button
                        key={item.seq_id}
                        className={`alert-row ${isSelected ? "selected" : ""}`}
                        onClick={() => setSelectedSeqId(item.seq_id)}
                      >
                        <div className="alert-row-top">
                          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                            <span className={`class-badge badge-${item.detection.predicted_class}`}>
                              {item.detection.predicted_class}
                            </span>
                            <span className="mono" style={{ fontSize: "0.78rem", color: "#e2e8f0" }}>
                              {(item.detection.confidence * 100).toFixed(1)}%
                            </span>
                            {isFp && (
                              <span
                                style={{
                                  fontSize: "0.68rem",
                                  padding: "1px 6px",
                                  borderRadius: "4px",
                                  background: "rgba(244,63,94,0.16)",
                                  color: "#fda4af",
                                }}
                              >
                                FP
                              </span>
                            )}
                          </div>
                          <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                            #{item.seq_id} &middot; {item.context.timestamp.split(" ").pop()}
                          </span>
                        </div>

                        <div className="alert-meta">
                          {item.context.src_ip}:{item.context.src_port} &rarr; {item.context.dst_ip}:{item.context.dst_port}
                          {" · "}
                          {item.detection.inference_latency_ms.toFixed(2)} ms
                        </div>

                        <div className="alert-preview">
                          {explanation
                            ? explanation.what_happened
                            : explanationStatus === "pending"
                            ? "LLM explanation loading asynchronously..."
                            : "Explanation unavailable"}
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <AlertInspector alert={selectedAlert} onRegenerate={handleRegenerate} />
          </section>
        </>
      ) : (
        <ModelDiagnostics data={metrics} loading={metricsLoading} />
      )}
    </div>
  );
};

export default App;
