import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  BarChart3,
  Download,
  FlaskConical,
  Mail,
  Pause,
  Play,
  Radar,
  RotateCcw,
  Shield,
  Shuffle,
  SkipForward,
  Upload,
} from "lucide-react";
import {
  fetchEmailStatus,
  fetchHealth,
  fetchMetrics,
  fetchReplayBatch,
  fetchReplayStreams,
  getSampleCsvDownloadUrl,
  ingestRawCsv,
  requestExplanation,
  sendEmailAlert,
  shuffleLiveStream,
} from "./api";
import { AlertInspector } from "./components/AlertInspector";
import { FlowProbeLab } from "./components/FlowProbeLab";
import { ModelDiagnostics } from "./components/ModelDiagnostics";
import { TimelineChart } from "./components/TimelineChart";
import type {
  AlertRecord,
  CsvIngestResponse,
  EmailAlertResponse,
  EmailDispatchRecord,
  EmailStatusResponse,
  HealthResponse,
  MetricsApiResponse,
  ReplayFlowItem,
  StreamSummary,
  TimelineBucket,
  TrafficClass,
} from "./types";

type ActiveTab = "replay" | "probe" | "diagnostics";
type AlertFilter = "ALL" | "DDoS" | "PortScan" | "BruteForce";

const BATCH_SIZE = 8;

const ROW_SEV_COLORS: Record<string, string> = {
  DDoS: "var(--sev-critical)",
  BruteForce: "var(--sev-high)",
  PortScan: "var(--sev-medium)",
  BENIGN: "var(--sev-normal)",
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("replay");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsApiResponse | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  // Replay & multi-stream state
  const [streams, setStreams] = useState<StreamSummary[]>([]);
  const [activeStreamId, setActiveStreamId] = useState<string>("heldout_mixed");
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [offset, setOffset] = useState<number>(0);
  const [totalFlows, setTotalFlows] = useState<number>(0);
  const [hasMore, setHasMore] = useState<boolean>(true);
  const [isFetchingBatch, setIsFetchingBatch] = useState<boolean>(false);

  // Raw CSV ingestion drawer state
  const [csvDrawerOpen, setCsvDrawerOpen] = useState<boolean>(false);
  const [csvFilename, setCsvFilename] = useState<string>("");
  const [csvText, setCsvText] = useState<string>("");
  const [csvIngesting, setCsvIngesting] = useState<boolean>(false);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvReport, setCsvReport] = useState<CsvIngestResponse | null>(null);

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

  // Email alerting state
  const [emailPanelOpen, setEmailPanelOpen] = useState<boolean>(false);
  const [emailStatus, setEmailStatus] = useState<EmailStatusResponse | null>(null);
  const [recipientEmail, setRecipientEmail] = useState<string>("");
  const [autoEmailEnabled, setAutoEmailEnabled] = useState<boolean>(false);
  const [emailHistory, setEmailHistory] = useState<EmailDispatchRecord[]>([]);
  const [emailSendingSeqId, setEmailSendingSeqId] = useState<number | null>(null);

  const offsetRef = useRef(0);
  const tickRef = useRef(0);
  const latencySamplesRef = useRef<number[]>([]);
  const fetchingRef = useRef(false);
  const activeStreamRef = useRef("heldout_mixed");
  const autoEmailRef = useRef(false);
  const recipientRef = useRef("");

  useEffect(() => {
    activeStreamRef.current = activeStreamId;
  }, [activeStreamId]);

  useEffect(() => {
    autoEmailRef.current = autoEmailEnabled;
  }, [autoEmailEnabled]);

  useEffect(() => {
    recipientRef.current = recipientEmail;
  }, [recipientEmail]);

  const refreshStreams = useCallback(() => {
    fetchReplayStreams()
      .then((list) => {
        setStreams(list);
        const cur = list.find((s) => s.id === activeStreamRef.current);
        if (cur) {
          setTotalFlows(cur.total_flows);
        }
      })
      .catch(() => {});
  }, []);

  const refreshEmailStatus = useCallback(() => {
    fetchEmailStatus()
      .then((st) => {
        setEmailStatus(st);
        setEmailHistory(st.recent_history);
        setRecipientEmail((curr) => curr || st.default_recipient || "");
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setTotalFlows(h.replay_flows_available);
        if (h.email_default_recipient) {
          setRecipientEmail((curr) => curr || h.email_default_recipient);
        }
        setApiError(null);
      })
      .catch((err) => {
        setApiError(
          `Cannot reach FastAPI backend (${err instanceof Error ? err.message : String(err)}). Start run_backend.py on port 8000.`
        );
      });
    refreshStreams();
    refreshEmailStatus();
  }, [refreshEmailStatus, refreshStreams]);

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
    async (item: ReplayFlowItem, bypassCache = false, allowAutoEmail = true) => {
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
        // Optional auto-email dispatch (non-blocking, backend enforces per-class cooldown)
        if (allowAutoEmail && autoEmailRef.current && recipientRef.current.trim()) {
          void sendEmailAlert({
            recipient: recipientRef.current.trim(),
            detection: item.detection,
            explanation,
            context: item.context,
            features: item.features,
            force: false,
          })
            .then(() => refreshEmailStatus())
            .catch(() => {});
        }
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
    [refreshEmailStatus]
  );

  const handleManualEmailAlert = useCallback(
    async (alertRec: AlertRecord): Promise<EmailAlertResponse | null> => {
      const targetEmail = recipientEmail.trim();
      if (!targetEmail) {
        setEmailPanelOpen(true);
      }
      setEmailSendingSeqId(alertRec.item.seq_id);
      try {
        const resp = await sendEmailAlert({
          recipient: targetEmail || undefined,
          detection: alertRec.item.detection,
          explanation: alertRec.explanation,
          context: alertRec.item.context,
          features: alertRec.item.features,
          force: true,
        });
        refreshEmailStatus();
        return resp;
      } catch (err) {
        return {
          status: "failed",
          recipient: targetEmail,
          subject: "",
          body_preview: "",
          delivery_mode: emailStatus?.delivery_mode ?? "simulated_dry_run",
          sent_at_utc: new Date().toISOString(),
          cooldown_remaining_seconds: null,
          detail: err instanceof Error ? err.message : String(err),
        };
      } finally {
        setEmailSendingSeqId(null);
      }
    },
    [recipientEmail, refreshEmailStatus, emailStatus?.delivery_mode]
  );

  const stepReplay = useCallback(async () => {
    if (fetchingRef.current) return;
    fetchingRef.current = true;
    setIsFetchingBatch(true);

    try {
      const batch = await fetchReplayBatch(offsetRef.current, BATCH_SIZE, activeStreamRef.current);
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

  const handleSelectStream = (streamId: string) => {
    handleReset();
    activeStreamRef.current = streamId;
    setActiveStreamId(streamId);
    const meta = streams.find((s) => s.id === streamId);
    if (meta) {
      setTotalFlows(meta.total_flows);
    }
  };

  const handleShuffleStream = async () => {
    handleReset();
    try {
      const updated = await shuffleLiveStream();
      activeStreamRef.current = updated.id;
      setActiveStreamId(updated.id);
      setTotalFlows(updated.total_flows);
      refreshStreams();
    } catch (err) {
      setApiError(`Shuffle failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCsvFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 5_200_000) {
      setCsvError("File exceeds 5 MB limit. Slice the CSV (e.g., first 1,500 rows) and retry.");
      return;
    }
    setCsvError(null);
    setCsvFilename(file.name);
    const text = await file.text();
    setCsvText(text);
  };

  const handleIngestCsv = async () => {
    if (!csvText.trim()) {
      setCsvError("Choose a CICIDS2017 CSV file or paste raw CSV rows first.");
      return;
    }
    setCsvIngesting(true);
    setCsvError(null);
    try {
      const resp = await ingestRawCsv({
        filename: csvFilename || "pasted_flows.csv",
        csv_text: csvText,
        max_rows: 1500,
      });
      setCsvReport(resp);
      handleReset();
      activeStreamRef.current = resp.stream_id;
      setActiveStreamId(resp.stream_id);
      setTotalFlows(resp.clean_flows);
      refreshStreams();
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : String(err));
    } finally {
      setCsvIngesting(false);
    }
  };

  const handleRegenerate = (alertRec: AlertRecord) => {
    setAlerts((prev) =>
      prev.map((a) =>
        a.item.seq_id === alertRec.item.seq_id
          ? { ...a, explanationStatus: "pending" }
          : a
      )
    );
    void explainAlertAsync(alertRec.item, true, false);
  };

  const totalProcessed = counts.BENIGN + counts.DDoS + counts.PortScan + counts.BruteForce;
  const totalAlerts = counts.DDoS + counts.PortScan + counts.BruteForce;
  const alertRatePct = totalProcessed > 0 ? (totalAlerts / totalProcessed) * 100 : 0;

  const filteredAlerts =
    alertFilter === "ALL"
      ? alerts
      : alerts.filter((a) => a.item.detection.predicted_class === alertFilter);
  const selectedAlert =
    alerts.find((a) => a.item.seq_id === selectedSeqId) ?? filteredAlerts[0] ?? null;

  const progressPct = totalFlows > 0 ? Math.min(100, (offset / totalFlows) * 100) : 0;

  const toggleClassFilter = (target: AlertFilter) => {
    setAlertFilter((prev) => (prev === target ? "ALL" : target));
  };

  const alertCountsByFilter: Record<AlertFilter, number> = {
    ALL: alerts.length,
    DDoS: alerts.filter((a) => a.item.detection.predicted_class === "DDoS").length,
    BruteForce: alerts.filter((a) => a.item.detection.predicted_class === "BruteForce").length,
    PortScan: alerts.filter((a) => a.item.detection.predicted_class === "PortScan").length,
  };

  return (
    <div className="console-root">
      {/* Global SOC Top Navigation */}
      <header className="top-nav">
        <div className="top-nav-inner">
          <div className="nav-left">
            <div className="brand-mark">
              <div className="brand-emblem">
                <Shield size={15} strokeWidth={2.2} />
              </div>
              <div className="brand-name">
                XYREN
                <span className="brand-tag">NDR</span>
              </div>
            </div>

            <div className="nav-divider" />

            <nav className="nav-tabs" aria-label="Console views">
              <button
                className={`nav-tab ${activeTab === "replay" ? "active" : ""}`}
                onClick={() => setActiveTab("replay")}
              >
                <Activity size={14} />
                Traffic Monitor
              </button>
              <button
                className={`nav-tab ${activeTab === "probe" ? "active" : ""}`}
                onClick={() => setActiveTab("probe")}
              >
                <FlaskConical size={14} />
                Flow Probe
              </button>
              <button
                className={`nav-tab ${activeTab === "diagnostics" ? "active" : ""}`}
                onClick={() => setActiveTab("diagnostics")}
              >
                <BarChart3 size={14} />
                Model Diagnostics
              </button>
            </nav>
          </div>

          <div className="nav-right">
            {health && (
              <>
                <span className="sys-chip" title="Inline XGBoost classifier">
                  <span className="dot dot-ok" />
                  ENGINE <strong>{health.model_version}</strong> ({health.feature_count}f)
                </span>
                <span className="sys-chip" title="Constrained explanation layer">
                  <span className={`dot ${health.llm_mode === "live_llm" ? "dot-ok" : "dot-warn"}`} />
                  ADVISOR{" "}
                  <strong>
                    {health.llm_mode === "live_llm" ? `${health.llm_provider.toUpperCase()} LIVE` : "TEMPLATE"}
                  </strong>
                </span>
                <button
                  type="button"
                  className={`sys-chip sys-chip-btn ${emailPanelOpen ? "active" : ""}`}
                  onClick={() => setEmailPanelOpen((o) => !o)}
                  title="Configure email attack alerts and view dispatch history"
                >
                  <span
                    className={`dot ${
                      health.email_mode === "resend_api" || health.email_mode === "smtp_live"
                        ? "dot-ok"
                        : "dot-warn"
                    }`}
                  />
                  <Mail size={11} />
                  EMAIL{" "}
                  <strong>
                    {health.email_mode === "resend_api"
                      ? "RESEND LIVE"
                      : health.email_mode === "smtp_live"
                      ? "SMTP LIVE"
                      : "DRY-RUN"}
                    {emailStatus && emailStatus.sent_count > 0 ? ` (${emailStatus.sent_count})` : ""}
                  </strong>
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="console-main">
        {apiError && (
          <div className="alert-banner" role="alert">
            <AlertCircle size={15} />
            <span>{apiError}</span>
          </div>
        )}

        {emailPanelOpen && (
          <section className="panel">
            <div className="panel-header">
              <div className="panel-title-group">
                <Mail size={14} color="var(--accent-steel)" />
                <h2 className="panel-title">Email Attack Alert Routing</h2>
                <span className="panel-subtitle">
                  {emailStatus?.delivery_mode === "resend_api"
                    ? `Resend HTTPS live · cooldown ${emailStatus.cooldown_seconds}s/class`
                    : emailStatus?.delivery_mode === "smtp_live"
                    ? `SMTP live · cooldown ${emailStatus.cooldown_seconds}s/class`
                    : `simulated dry-run (add RESEND_API_KEY in Railway for live emails) · cooldown ${emailStatus?.cooldown_seconds ?? 60}s/class`}
                </span>
              </div>
              <button className="btn btn-ghost" onClick={() => setEmailPanelOpen(false)}>
                Close
              </button>
            </div>
            <div className="panel-body">
              <div className="email-drawer-controls">
                <div className="email-input-group">
                  <label htmlFor="xyren-alert-email" className="telemetry-label">
                    Recipient
                  </label>
                  <input
                    id="xyren-alert-email"
                    type="email"
                    className="console-input"
                    placeholder="soc-analyst@company.com"
                    value={emailStatus?.recipient_locked ? emailStatus.default_recipient : recipientEmail}
                    readOnly={Boolean(emailStatus?.recipient_locked)}
                    title={
                      emailStatus?.recipient_locked
                        ? "Recipient locked by server policy (ALERT_EMAIL_LOCK_RECIPIENT=true)"
                        : "Enter recipient email address"
                    }
                    onChange={(e) => setRecipientEmail(e.target.value)}
                  />
                  <button
                    type="button"
                    className={`toggle-btn ${autoEmailEnabled ? "on" : ""}`}
                    onClick={() => setAutoEmailEnabled((v) => !v)}
                    title="Automatically email flagged attacks above confidence threshold (rate-limited per class)"
                  >
                    <span className={`dot ${autoEmailEnabled ? "dot-ok" : "dot-idle"}`} />
                    AUTO-EMAIL: {autoEmailEnabled ? "ON" : "OFF"}
                  </button>
                </div>
                <span className="sys-chip">
                  MIN CONF <strong>{((emailStatus?.min_confidence ?? 0.75) * 100).toFixed(0)}%</strong> · DISPATCHED{" "}
                  <strong>{emailStatus?.sent_count ?? 0}</strong>
                </span>
              </div>

              {emailStatus && emailStatus.delivery_mode === "simulated_dry_run" && (
                <div className="email-feedback warn">
                  <strong className="mono">DRY-RUN MODE ACTIVE:</strong> Emails are previewed here and not yet sent to
                  your real inbox because <span className="mono">RESEND_API_KEY</span> is not set in Railway Variables.
                  Add a free key from <span className="mono">resend.com</span> in Railway to enable live inbox delivery.
                </div>
              )}

              {emailHistory.length > 0 && (
                <div className="table-scroll" style={{ marginTop: "12px", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Status</th>
                        <th>Class</th>
                        <th>Recipient</th>
                        <th>Subject</th>
                        <th className="num-col">Time (UTC)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {emailHistory.slice(0, 6).map((rec, idx) => (
                        <tr key={`${rec.sent_at_utc}-${idx}`}>
                          <td>
                            <span className={`dispatch-status dispatch-${rec.status}`}>{rec.status}</span>
                          </td>
                          <td>
                            <span className={`class-badge badge-${rec.predicted_class}`}>{rec.predicted_class}</span>
                          </td>
                          <td className="mono" style={{ color: "var(--text-secondary)" }}>{rec.recipient}</td>
                          <td style={{ color: "var(--text-primary)" }}>{rec.subject}</td>
                          <td className="num-col" style={{ color: "var(--text-tertiary)" }}>
                            {rec.sent_at_utc.split("T")[1]?.slice(0, 8) ?? rec.sent_at_utc}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </section>
        )}

        {activeTab === "replay" ? (
          <>
            {/* Replay Command Strip */}
            <section className="command-strip">
              <div className="command-left">
                <span className={`stream-badge ${isPlaying ? "live" : ""}`}>
                  <span
                    className={`dot ${
                      isPlaying ? "dot-ok dot-pulse" : offset > 0 ? "dot-warn" : "dot-idle"
                    }`}
                  />
                  {isPlaying ? "REPLAYING" : offset > 0 && !hasMore ? "COMPLETE" : offset > 0 ? "PAUSED" : "STANDBY"}
                </span>

                <select
                  aria-label="Select traffic stream"
                  className="console-select"
                  value={activeStreamId}
                  onChange={(e) => handleSelectStream(e.target.value)}
                  title="Switch between traffic attack scenarios or uploaded raw CSV"
                >
                  {streams.length > 0 ? (
                    streams.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.name} ({s.total_flows})
                      </option>
                    ))
                  ) : (
                    <option value="heldout_mixed">Held-Out Mixed</option>
                  )}
                </select>

                {activeStreamId === "randomized_live" && (
                  <button
                    className="btn"
                    onClick={() => void handleShuffleStream()}
                    title="Generate a fresh randomized sequence of unseen flows"
                  >
                    <Shuffle size={13} />
                    Shuffle
                  </button>
                )}

                <button
                  className={`btn ${csvDrawerOpen ? "btn-primary" : ""}`}
                  onClick={() => setCsvDrawerOpen((v) => !v)}
                  title="Upload or paste any raw CICIDS2017 CSV file to clean and score live"
                >
                  <Upload size={13} />
                  Upload CSV
                </button>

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
                  {isPlaying ? <Pause size={13} /> : <Play size={13} />}
                  {isPlaying ? "Pause" : offset === 0 ? "Start Replay" : "Resume"}
                </button>

                <button
                  className="btn"
                  onClick={() => void stepReplay()}
                  disabled={isFetchingBatch || !hasMore}
                >
                  <SkipForward size={13} />
                  Step +{BATCH_SIZE}
                </button>

                <button className="btn" onClick={handleReset} disabled={offset === 0 && !isPlaying}>
                  <RotateCcw size={13} />
                  Reset
                </button>

                <div className="segmented" role="group" aria-label="Replay speed">
                  {[1, 2, 4].map((s) => (
                    <button
                      key={s}
                      className={`segmented-btn ${speed === s ? "active" : ""}`}
                      onClick={() => setSpeed(s)}
                    >
                      {s}x
                    </button>
                  ))}
                </div>
              </div>

              <div className="command-right">
                <span className="sys-chip" title="Mean XGBoost per-flow scoring latency">
                  INFERENCE <strong>{avgLatencyMs.toFixed(2)} ms</strong>/flow
                </span>
                <div className="progress-wrap">
                  <div className="progress-rail">
                    <div className="progress-bar" style={{ width: `${progressPct}%` }} />
                  </div>
                  <span className="progress-meta">
                    {offset} / {totalFlows || "—"} ({progressPct.toFixed(0)}%)
                  </span>
                </div>
              </div>
            </section>

            {/* Live Raw CICIDS2017 CSV Ingestion Drawer */}
            {csvDrawerOpen && (
              <section className="panel">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <Upload size={14} color="var(--accent-steel)" />
                    <h2 className="panel-title">Raw CICIDS2017 CSV Ingestion</h2>
                    <span className="panel-subtitle">
                      cleans Inf/NaN, neg-duration, duplicates &amp; strips IPs/ports live
                    </span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                    <a
                      href={getSampleCsvDownloadUrl()}
                      download="xyren_raw_cicids_sample.csv"
                      className="btn"
                      style={{ textDecoration: "none", padding: "4px 9px", fontSize: "0.72rem" }}
                    >
                      <Download size={12} />
                      Download Raw Sample CSV
                    </a>
                    <button className="btn btn-ghost" onClick={() => setCsvDrawerOpen(false)}>
                      Close
                    </button>
                  </div>
                </div>
                <div className="panel-body">
                  <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px", marginBottom: "10px" }}>
                    <input
                      type="file"
                      accept=".csv,text/csv"
                      onChange={(e) => void handleCsvFileChange(e)}
                      style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}
                    />
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => void handleIngestCsv()}
                      disabled={csvIngesting || !csvText.trim()}
                    >
                      <Upload size={13} />
                      {csvIngesting ? "Cleaning & Loading..." : "Clean & Load into Replay"}
                    </button>
                    {csvFilename && <span className="sys-chip">FILE <strong>{csvFilename}</strong></span>}
                  </div>

                  <textarea
                    className="csv-textarea"
                    placeholder="Or paste raw CICIDS2017 CSV rows here (labeled or unlabeled — header row required)..."
                    value={csvText}
                    onChange={(e) => setCsvText(e.target.value)}
                  />

                  {csvError && <div className="email-feedback err">{csvError}</div>}

                  {csvReport && (
                    <div className="email-feedback ok">
                      <strong className="mono">LOADED STREAM: {csvReport.filename}</strong> —{" "}
                      {csvReport.raw_rows} raw rows &rarr; <strong>{csvReport.clean_flows} clean flows</strong>{" "}
                      (dropped {csvReport.dropped_inf_nan_rows} Inf/NaN, {csvReport.dropped_negative_rows} neg-duration,{" "}
                      {csvReport.dropped_duplicate_rows} duplicates; excluded {csvReport.dropped_identifier_columns.length}{" "}
                      identifier cols; matched {csvReport.matched_feature_count} features). Click{" "}
                      <strong>Start Replay</strong> above to score your uploaded stream live.
                    </div>
                  )}
                </div>
              </section>
            )}

            {/* Unified 5-Column Telemetry Bar */}
            <section className="telemetry-strip">
              <div className="telemetry-cell">
                <div className="telemetry-head">
                  <span className="telemetry-label">Flows Inspected</span>
                  <span className="sev-tag">INLINE ML</span>
                </div>
                <div className="telemetry-num-row">
                  <span className="telemetry-num">{totalProcessed.toLocaleString()}</span>
                  <span className="telemetry-pct">{alertRatePct.toFixed(1)}% flagged</span>
                </div>
                <div className="telemetry-sub">
                  {totalAlerts.toLocaleString()} alerts · held-out CICIDS2017 stream
                </div>
                <div className="micro-bar">
                  <div
                    className="micro-bar-fill"
                    style={{ width: `${progressPct}%`, background: "var(--accent-steel)" }}
                  />
                </div>
              </div>

              <div className="telemetry-cell">
                <div className="telemetry-head">
                  <span className="telemetry-label">
                    <span className="dot dot-ok" />
                    Benign Baseline
                  </span>
                  <span className="sev-tag">PASS</span>
                </div>
                <div className="telemetry-num-row">
                  <span className="telemetry-num">{counts.BENIGN.toLocaleString()}</span>
                  <span className="telemetry-pct">
                    {totalProcessed > 0 ? `${((counts.BENIGN / totalProcessed) * 100).toFixed(1)}%` : "0.0%"}
                  </span>
                </div>
                <div className="telemetry-sub">Cleared inline · zero LLM calls</div>
                <div className="micro-bar">
                  <div
                    className="micro-bar-fill"
                    style={{
                      width: `${totalProcessed > 0 ? (counts.BENIGN / totalProcessed) * 100 : 0}%`,
                      background: "var(--sev-normal)",
                    }}
                  />
                </div>
              </div>

              <button
                type="button"
                className={`telemetry-cell clickable ${alertFilter === "DDoS" ? "active-filter" : ""}`}
                style={{ ["--cell-accent" as string]: "var(--sev-critical)" }}
                onClick={() => toggleClassFilter("DDoS")}
                title="Click to filter threat queue by DDoS"
              >
                <div className="telemetry-head">
                  <span className="telemetry-label">DDoS</span>
                  <span className="sev-tag sev-tag-crit">CRITICAL</span>
                </div>
                <div className="telemetry-num-row">
                  <span className="telemetry-num" style={{ color: counts.DDoS > 0 ? "#f38b8f" : undefined }}>
                    {counts.DDoS.toLocaleString()}
                  </span>
                  <span className="telemetry-pct">
                    {totalAlerts > 0 ? `${((counts.DDoS / totalAlerts) * 100).toFixed(0)}% of alerts` : "—"}
                  </span>
                </div>
                <div className="telemetry-sub">SYN floods &amp; volumetric bursts</div>
                <div className="micro-bar">
                  <div
                    className="micro-bar-fill"
                    style={{
                      width: `${totalAlerts > 0 ? (counts.DDoS / totalAlerts) * 100 : 0}%`,
                      background: "var(--sev-critical)",
                    }}
                  />
                </div>
              </button>

              <button
                type="button"
                className={`telemetry-cell clickable ${alertFilter === "BruteForce" ? "active-filter" : ""}`}
                style={{ ["--cell-accent" as string]: "var(--sev-high)" }}
                onClick={() => toggleClassFilter("BruteForce")}
                title="Click to filter threat queue by BruteForce"
              >
                <div className="telemetry-head">
                  <span className="telemetry-label">BruteForce</span>
                  <span className="sev-tag sev-tag-high">HIGH</span>
                </div>
                <div className="telemetry-num-row">
                  <span className="telemetry-num" style={{ color: counts.BruteForce > 0 ? "#f2aa74" : undefined }}>
                    {counts.BruteForce.toLocaleString()}
                  </span>
                  <span className="telemetry-pct">
                    {totalAlerts > 0 ? `${((counts.BruteForce / totalAlerts) * 100).toFixed(0)}% of alerts` : "—"}
                  </span>
                </div>
                <div className="telemetry-sub">SSH / FTP credential stuffing</div>
                <div className="micro-bar">
                  <div
                    className="micro-bar-fill"
                    style={{
                      width: `${totalAlerts > 0 ? (counts.BruteForce / totalAlerts) * 100 : 0}%`,
                      background: "var(--sev-high)",
                    }}
                  />
                </div>
              </button>

              <button
                type="button"
                className={`telemetry-cell clickable ${alertFilter === "PortScan" ? "active-filter" : ""}`}
                style={{ ["--cell-accent" as string]: "var(--sev-medium)" }}
                onClick={() => toggleClassFilter("PortScan")}
                title="Click to filter threat queue by PortScan"
              >
                <div className="telemetry-head">
                  <span className="telemetry-label">PortScan</span>
                  <span className="sev-tag sev-tag-med">MEDIUM</span>
                </div>
                <div className="telemetry-num-row">
                  <span className="telemetry-num" style={{ color: counts.PortScan > 0 ? "#ebd07a" : undefined }}>
                    {counts.PortScan.toLocaleString()}
                  </span>
                  <span className="telemetry-pct">
                    {totalAlerts > 0 ? `${((counts.PortScan / totalAlerts) * 100).toFixed(0)}% of alerts` : "—"}
                  </span>
                </div>
                <div className="telemetry-sub">Low-payload reconnaissance probes</div>
                <div className="micro-bar">
                  <div
                    className="micro-bar-fill"
                    style={{
                      width: `${totalAlerts > 0 ? (counts.PortScan / totalAlerts) * 100 : 0}%`,
                      background: "var(--sev-medium)",
                    }}
                  />
                </div>
              </button>
            </section>

            {/* Traffic Telemetry Visualization */}
            <TimelineChart buckets={buckets} />

            {/* Split Operations Workspace: Threat Queue + Separated Inspector */}
            <section className="workspace-split">
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <Radar size={14} color="var(--sev-critical)" />
                    <h2 className="panel-title">Threat Activity Queue</h2>
                    <span className="panel-subtitle">{filteredAlerts.length} events</span>
                  </div>

                  <div className="filter-tabs" role="tablist" aria-label="Filter alerts by attack class">
                    {(["ALL", "DDoS", "BruteForce", "PortScan"] as const).map((f) => (
                      <button
                        key={f}
                        role="tab"
                        aria-selected={alertFilter === f}
                        className={`filter-tab ${alertFilter === f ? "active" : ""}`}
                        onClick={() => setAlertFilter(f)}
                      >
                        {f === "ALL" ? "All" : f}
                        <span className="filter-count">{alertCountsByFilter[f]}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {filteredAlerts.length === 0 ? (
                  <div className="empty-box" style={{ padding: "48px 20px" }}>
                    <span>
                      {totalProcessed === 0
                        ? "No threat events recorded. Start Replay to monitor incoming network flows."
                        : `No ${alertFilter === "ALL" ? "" : alertFilter + " "}alerts detected yet.`}
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="feed-col-headers">
                      <span>Class</span>
                      <span>Flow Endpoints</span>
                      <span style={{ textAlign: "right" }}>Conf.</span>
                      <span style={{ textAlign: "right" }}>Time</span>
                    </div>
                    <div className="alert-feed-scroll">
                      {filteredAlerts.map((rec) => {
                        const { item, explanation, explanationStatus } = rec;
                        const isSelected = selectedAlert?.item.seq_id === item.seq_id;
                        const isFp = item.ground_truth === "BENIGN";
                        const pred = item.detection.predicted_class;
                        const timeShort = item.context.timestamp.split(" ").pop() || `#${item.seq_id}`;

                        return (
                          <button
                            key={item.seq_id}
                            className={`alert-item ${isSelected ? "selected" : ""}`}
                            style={{ ["--row-sev" as string]: ROW_SEV_COLORS[pred] }}
                            onClick={() => setSelectedSeqId(item.seq_id)}
                          >
                            <div className="alert-item-grid">
                              <div className="alert-col-class" style={{ display: "flex", alignItems: "center", gap: "5px", flexWrap: "wrap" }}>
                                <span className={`class-badge badge-${pred}`}>{pred}</span>
                                {isFp && <span className="fp-chip" title="Held-out evaluation: Benign False Positive">FP</span>}
                              </div>

                              <div className="alert-col-endpoints" style={{ minWidth: 0 }}>
                                <div className="alert-endpoint">
                                  {item.context.src_ip}:{item.context.src_port} &rarr; {item.context.dst_ip}:
                                  {item.context.dst_port}
                                </div>
                                <div className="alert-endpoint-sub">
                                  Flow #{item.seq_id} &middot; {item.detection.inference_latency_ms.toFixed(2)} ms
                                </div>
                              </div>

                              <div className="alert-col-conf mono" style={{ textAlign: "right", fontSize: "0.76rem", fontWeight: 600 }}>
                                {(item.detection.confidence * 100).toFixed(1)}%
                              </div>

                              <div className="alert-col-time mono" style={{ textAlign: "right", fontSize: "0.71rem", color: "var(--text-tertiary)" }}>
                                {timeShort}
                              </div>
                            </div>

                            <div className="alert-summary-line">
                              {explanation ? (
                                explanation.what_happened
                              ) : explanationStatus === "pending" ? (
                                <span style={{ color: "var(--text-tertiary)" }}>
                                  Generating advisor triage summary...
                                </span>
                              ) : (
                                <span style={{ color: "var(--text-tertiary)" }}>Advisor summary unavailable</span>
                              )}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </>
                )}
              </div>

              <AlertInspector
                alert={selectedAlert}
                onRegenerate={handleRegenerate}
                recipientEmail={recipientEmail}
                onSendEmail={handleManualEmailAlert}
                emailSendingSeqId={emailSendingSeqId}
              />
            </section>
          </>
        ) : activeTab === "probe" ? (
          <FlowProbeLab />
        ) : (
          <ModelDiagnostics data={metrics} loading={metricsLoading} />
        )}
      </main>
    </div>
  );
};

export default App;
