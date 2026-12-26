import React, { useEffect, useState } from "react";
import { Cpu, Lock, Mail, RefreshCw, ShieldAlert, Terminal } from "lucide-react";
import type { AlertRecord, EmailAlertResponse } from "../types";

interface Props {
  alert: AlertRecord | null;
  onRegenerate: (alert: AlertRecord) => void;
  recipientEmail: string;
  onSendEmail: (alert: AlertRecord) => Promise<EmailAlertResponse | null>;
  emailSendingSeqId: number | null;
}

const CLASS_COLORS: Record<string, string> = {
  BENIGN: "#2ba876",
  DDoS: "#e5484d",
  PortScan: "#d9a520",
  BruteForce: "#e07a2f",
};

export const AlertInspector: React.FC<Props> = ({
  alert,
  onRegenerate,
  recipientEmail,
  onSendEmail,
  emailSendingSeqId,
}) => {
  const [lastEmailResp, setLastEmailResp] = useState<EmailAlertResponse | null>(null);
  const [showEmailPreview, setShowEmailPreview] = useState(false);

  useEffect(() => {
    setLastEmailResp(null);
    setShowEmailPreview(false);
  }, [alert?.item.seq_id]);

  if (!alert) {
    return (
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title-group">
            <Cpu size={14} color="var(--text-tertiary)" />
            <h2 className="panel-title">Alert Inspector</h2>
          </div>
          <span className="panel-subtitle">no event selected</span>
        </div>
        <div className="empty-box" style={{ padding: "56px 24px" }}>
          <ShieldAlert size={20} color="var(--text-tertiary)" />
          <span>
            Select any event in the Threat Activity Queue to inspect its{" "}
            <strong style={{ color: "var(--text-primary)" }}>XGBoost detection verdict</strong> and{" "}
            <strong style={{ color: "var(--text-primary)" }}>constrained two-line advisor output</strong>.
          </span>
        </div>
      </div>
    );
  }

  const { item, explanation, explanationStatus } = alert;
  const { detection, context, ground_truth, features } = item;
  const isFalsePositive = ground_truth === "BENIGN" && detection.is_attack;
  const isExactMatch = ground_truth === detection.predicted_class;
  const isEmailing = emailSendingSeqId === item.seq_id;

  const handleManualEmail = async () => {
    const resp = await onSendEmail(alert);
    if (resp) {
      setLastEmailResp(resp);
    }
  };

  const maxAbsShap = Math.max(
    0.05,
    ...detection.top_feature_contributions.map((c) => Math.abs(c.shap_contribution))
  );

  const syn = features["SYN Flag Count"] ?? 0;
  const ack = features["ACK Flag Count"] ?? 0;
  const rst = features["RST Flag Count"] ?? 0;
  const psh = features["PSH Flag Count"] ?? 0;
  const fwdPkts = features["Total Fwd Packets"] ?? 0;
  const bwdPkts = features["Total Backward Packets"] ?? 0;
  const pktRate = features["Flow Packets/s"] ?? 0;
  const durMs = (features["Flow Duration"] ?? 0) / 1000;

  return (
    <div className="inspector-col">
      {/* MODULE 01: AUTHORITATIVE DETECTION ENGINE (XGBOOST ONLY) */}
      <section className="panel panel-ml-accent">
        <div className="panel-header">
          <div className="panel-title-group">
            <Cpu size={14} color="var(--accent-steel)" />
            <h2 className="panel-title">Detection Verdict</h2>
            <span className="panel-subtitle">Flow #{item.seq_id}</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="module-pill module-pill-ml">DECISION · XGBOOST</span>
            <button
              className="btn"
              style={{ padding: "4px 9px", fontSize: "0.72rem" }}
              onClick={() => void handleManualEmail()}
              disabled={isEmailing}
              title={
                recipientEmail
                  ? `Email this alert to ${recipientEmail}`
                  : "Configure a recipient email in Email Alerts to dispatch"
              }
            >
              <Mail size={12} />
              {isEmailing ? "Sending..." : "Email Alert"}
            </button>
          </div>
        </div>

        <div className="panel-body">
          {/* Primary Verdict Strip */}
          <div className="verdict-row">
            <div className="verdict-primary">
              <span
                className={`class-badge badge-${detection.predicted_class}`}
                style={{ fontSize: "0.78rem", padding: "3px 8px" }}
              >
                {detection.predicted_class}
              </span>
              <span className="verdict-conf">{(detection.confidence * 100).toFixed(1)}%</span>
              {detection.applied_threshold !== null && (
                <span className="sys-chip">
                  threshold &ge; <strong>{detection.applied_threshold.toFixed(2)}</strong>
                </span>
              )}
              <span className="sys-chip">
                <strong>{detection.inference_latency_ms.toFixed(2)}</strong> ms
              </span>
            </div>

            <div className="verdict-meta">
              <span
                className={`eval-chip ${
                  isFalsePositive ? "eval-fp" : isExactMatch ? "eval-tp" : "eval-other"
                }`}
                title="Held-out CICIDS2017 ground-truth label (never exposed to the model)"
              >
                {isFalsePositive
                  ? "EVAL · FALSE POSITIVE (BENIGN)"
                  : isExactMatch
                  ? `EVAL · TRUE POSITIVE`
                  : `EVAL · TRUE=${ground_truth}`}
              </span>
            </div>
          </div>

          {/* 4-Class Probability Distribution */}
          <div className="section-label">
            <span>Class Probability Distribution</span>
            {detection.applied_threshold !== null && (
              <span style={{ fontWeight: 400 }}>| marker = decision threshold</span>
            )}
          </div>
          <div className="prob-stack">
            {(["BENIGN", "DDoS", "BruteForce", "PortScan"] as const).map((cls) => {
              const prob = detection.probabilities[cls] ?? 0;
              const isPred = cls === detection.predicted_class;
              const showThreshold = isPred && detection.applied_threshold !== null;
              return (
                <div className="prob-item" key={cls}>
                  <span className={`prob-name ${isPred ? "active" : ""}`}>{cls}</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill"
                      style={{
                        width: `${Math.max(1, prob * 100)}%`,
                        background: CLASS_COLORS[cls],
                        opacity: isPred ? 1 : 0.45,
                      }}
                    />
                    {showThreshold && detection.applied_threshold !== null && (
                      <div
                        className="threshold-tick"
                        style={{ left: `${Math.min(99, detection.applied_threshold * 100)}%` }}
                        title={`Tuned threshold: ${(detection.applied_threshold * 100).toFixed(0)}%`}
                      />
                    )}
                  </div>
                  <span
                    className="prob-val"
                    style={{ color: isPred ? "var(--text-primary)" : undefined, fontWeight: isPred ? 600 : 400 }}
                  >
                    {(prob * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>

          {/* Native TreeSHAP Feature Attribution */}
          <div className="section-label">
            <span>Top TreeSHAP Feature Drivers</span>
            <span style={{ fontWeight: 400 }}>exact local contribution</span>
          </div>
          <div className="table-scroll" style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Behavioral Feature</th>
                  <th className="num-col">Value</th>
                  <th className="num-col">SHAP Impact</th>
                </tr>
              </thead>
              <tbody>
                {detection.top_feature_contributions.map((c) => {
                  const pct = Math.min(100, (Math.abs(c.shap_contribution) / maxAbsShap) * 100);
                  const isPos = c.shap_contribution >= 0;
                  return (
                    <tr key={c.feature}>
                      <td>
                        <div className="mono" style={{ color: "var(--text-primary)", fontSize: "0.74rem" }}>
                          {c.feature}
                        </div>
                        <div style={{ fontSize: "0.69rem", color: "var(--text-tertiary)" }}>{c.description}</div>
                      </td>
                      <td className="num-col" style={{ color: "var(--text-secondary)" }}>
                        {Number(c.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                      </td>
                      <td className="num-col">
                        <div className="shap-bar-wrap">
                          <div className="shap-track">
                            <div
                              className="shap-fill"
                              style={{
                                width: `${Math.max(4, pct)}%`,
                                background: isPos ? "var(--sev-critical)" : "var(--sev-normal)",
                              }}
                            />
                          </div>
                          <span
                            style={{
                              color: isPos ? "#f38b8f" : "#7ee2b8",
                              fontWeight: 600,
                              minWidth: "50px",
                              textAlign: "right",
                            }}
                          >
                            {isPos ? "+" : ""}
                            {c.shap_contribution.toFixed(3)}
                          </span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Flow Telemetry Snapshot */}
          <div className="kv-strip">
            <div className="kv-cell">
              <div className="kv-key">TCP Flags</div>
              <div className={`kv-val ${syn > 0 || rst > 0 ? "flag-hot" : ""}`}>
                SYN:{syn} ACK:{ack} RST:{rst} PSH:{psh}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-key">Packets (Fwd / Bwd)</div>
              <div className="kv-val">
                {fwdPkts} / {bwdPkts}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-key">Packet Rate</div>
              <div className="kv-val">{Math.round(pktRate).toLocaleString()} pkt/s</div>
            </div>
            <div className="kv-cell">
              <div className="kv-key">Duration</div>
              <div className="kv-val">{durMs >= 1000 ? `${(durMs / 1000).toFixed(2)} s` : `${durMs.toFixed(1)} ms`}</div>
            </div>
          </div>

          {/* Display-only Flow Endpoints (Excluded from Model) */}
          <div className="context-footer">
            <span>
              {context.src_ip}:{context.src_port} &rarr; {context.dst_ip}:{context.dst_port} &middot; {context.timestamp}
            </span>
            <span className="exclusion-note">IPs / Ports / Timestamp excluded from ML input</span>
          </div>

          {lastEmailResp && (
            <div
              className={`email-feedback ${
                lastEmailResp.status === "sent" || lastEmailResp.status === "simulated"
                  ? "ok"
                  : lastEmailResp.status === "throttled" || lastEmailResp.status === "skipped"
                  ? "warn"
                  : "err"
              }`}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px", flexWrap: "wrap" }}>
                <span>
                  <strong className="mono">{lastEmailResp.status.toUpperCase()}</strong>
                  {lastEmailResp.recipient ? ` → ${lastEmailResp.recipient}` : ""}: {lastEmailResp.detail}
                </span>
                {lastEmailResp.body_preview && (
                  <button
                    className="btn btn-ghost"
                    style={{ padding: "2px 6px", fontSize: "0.69rem" }}
                    onClick={() => setShowEmailPreview((v) => !v)}
                  >
                    {showEmailPreview ? "Hide Email Preview" : "Inspect Email"}
                  </button>
                )}
              </div>
              {showEmailPreview && lastEmailResp.body_preview && (
                <pre className="email-preview-pre">
                  {`Subject: ${lastEmailResp.subject}\n\n${lastEmailResp.body_preview}`}
                </pre>
              )}
            </div>
          )}
        </div>
      </section>

      {/* MODULE 02: CONSTRAINED LLM EXPLANATION LAYER (SEPARATE FROM DETECTION) */}
      <section className="panel panel-llm-accent">
        <div className="panel-header">
          <div className="panel-title-group">
            <Terminal size={14} color="var(--accent-advisor)" />
            <h2 className="panel-title">SOC Triage Advisor</h2>
            <span className="panel-subtitle">strict 2-line contract</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="module-pill module-pill-llm">EXPLAIN &amp; RECOMMEND ONLY</span>
            <button
              className="btn btn-ghost"
              onClick={() => onRegenerate(alert)}
              disabled={explanationStatus === "pending"}
              title="Regenerate two-line explanation (bypassing cache)"
            >
              <RefreshCw size={12} className={explanationStatus === "pending" ? "spin" : ""} />
              Regenerate
            </button>
          </div>
        </div>

        <div className="panel-body">
          {explanationStatus === "pending" && !explanation && (
            <div className="advisor-lines">
              <div className="advisor-block">
                <div className="advisor-block-label">01 · What Happened</div>
                <div className="skeleton-line" style={{ width: "92%", marginBottom: "6px" }} />
                <div className="skeleton-line" style={{ width: "68%" }} />
              </div>
              <div className="advisor-block action">
                <div className="advisor-block-label">02 · Recommended Analyst Action</div>
                <div className="skeleton-line" style={{ width: "86%", marginBottom: "6px" }} />
                <div className="skeleton-line" style={{ width: "54%" }} />
              </div>
            </div>
          )}

          {explanationStatus === "error" && !explanation && (
            <div className="alert-banner" style={{ margin: 0 }}>
              Explanation service unavailable for this alert. Click Regenerate to retry.
            </div>
          )}

          {explanation && (
            <>
              <div className="advisor-lines">
                <div className="advisor-block">
                  <div className="advisor-block-label">01 · What Happened</div>
                  <div className="advisor-block-text">{explanation.what_happened}</div>
                </div>
                <div className="advisor-block action">
                  <div className="advisor-block-label">02 · Recommended Analyst Action</div>
                  <div className="advisor-block-text">{explanation.analyst_action}</div>
                </div>
              </div>

              <div className="advisor-meta-bar">
                <span>
                  SOURCE: <strong style={{ color: "var(--text-secondary)" }}>
                    {explanation.source === "live_llm" ? "LIVE LLM" : "DETERMINISTIC FALLBACK"}
                  </strong>
                  {" · "}
                  {explanation.provider} ({explanation.model})
                </span>
                <span>
                  {explanation.latency_ms.toFixed(1)} ms{explanation.cached ? " · cached" : ""}
                </span>
              </div>

              <div className="guardrail-strip">
                <Lock size={11} />
                <span>{explanation.disclaimer}</span>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
};
