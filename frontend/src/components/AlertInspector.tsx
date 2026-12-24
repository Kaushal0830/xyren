import React from "react";
import { Cpu, RefreshCw, ShieldAlert, Sparkles } from "lucide-react";
import type { AlertRecord } from "../types";

interface Props {
  alert: AlertRecord | null;
  onRegenerate: (alert: AlertRecord) => void;
}

const CLASS_COLORS: Record<string, string> = {
  BENIGN: "#10b981",
  DDoS: "#f43f5e",
  PortScan: "#f59e0b",
  BruteForce: "#a855f7",
};

export const AlertInspector: React.FC<Props> = ({ alert, onRegenerate }) => {
  if (!alert) {
    return (
      <div className="card">
        <div className="empty-state">
          Select any flagged alert from the feed to inspect the <strong>XGBoost detection verdict</strong> and the <strong>LLM two-line explanation</strong> side by side.
        </div>
      </div>
    );
  }

  const { item, explanation, explanationStatus } = alert;
  const { detection, context, ground_truth, features } = item;
  const isFalsePositive = ground_truth === "BENIGN" && detection.is_attack;
  const isExactMatch = ground_truth === detection.predicted_class;

  return (
    <div className="inspector-stack">
      {/* PANEL 1: MODEL DETECTION OUTPUT (XGBOOST ONLY) */}
      <div className="card panel-ml">
        <div className="card-header">
          <h3 className="card-title">
            <Cpu size={16} color="#06b6d4" />
            Detection Engine Output
          </h3>
          <span className="layer-tag layer-tag-ml">DECIDED BY: XGBOOST</span>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px", marginBottom: "8px" }}>
          <span className={`class-badge badge-${detection.predicted_class}`} style={{ fontSize: "0.85rem", padding: "4px 10px" }}>
            <ShieldAlert size={14} />
            {detection.predicted_class}
          </span>
          <span className="mono" style={{ fontSize: "0.86rem", fontWeight: 700 }}>
            {(detection.confidence * 100).toFixed(1)}% confidence
          </span>
          {detection.applied_threshold !== null && (
            <span className="status-pill">
              threshold &ge; {detection.applied_threshold.toFixed(2)}
            </span>
          )}
          <span className="status-pill">
            {detection.inference_latency_ms.toFixed(2)} ms
          </span>
          <span
            className="status-pill"
            style={{
              borderColor: isFalsePositive
                ? "rgba(244,63,94,0.45)"
                : isExactMatch
                ? "rgba(16,185,129,0.45)"
                : "rgba(245,158,11,0.45)",
              color: isFalsePositive ? "#fda4af" : isExactMatch ? "#6ee7b7" : "#fcd34d",
            }}
            title="Held-out CICIDS2017 ground-truth label (never shown to the model)"
          >
            {isFalsePositive
              ? "Eval: False Positive (BENIGN)"
              : isExactMatch
              ? `Eval: True Positive (${ground_truth})`
              : `Eval: True=${ground_truth}`}
          </span>
        </div>

        {/* Class Probability Distribution */}
        <div className="prob-list">
          {(["BENIGN", "DDoS", "PortScan", "BruteForce"] as const).map((cls) => {
            const prob = detection.probabilities[cls] ?? 0;
            return (
              <div className="prob-row" key={cls}>
                <span className="mono" style={{ color: cls === detection.predicted_class ? "#f8fafc" : "#94a3b8" }}>
                  {cls}
                </span>
                <div className="prob-track">
                  <div
                    className="prob-bar"
                    style={{
                      width: `${Math.max(1.5, prob * 100)}%`,
                      background: CLASS_COLORS[cls],
                    }}
                  />
                </div>
                <span className="mono" style={{ textAlign: "right", color: "#cbd5e1" }}>
                  {(prob * 100).toFixed(1)}%
                </span>
              </div>
            );
          })}
        </div>

        {/* Top TreeSHAP Contributors */}
        <div style={{ marginTop: "12px" }}>
          <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-secondary)" }}>
            Top XGBoost TreeSHAP Feature Drivers
          </div>
          <table className="shap-table">
            <thead>
              <tr>
                <th>Flow Feature</th>
                <th>Value</th>
                <th>SHAP</th>
              </tr>
            </thead>
            <tbody>
              {detection.top_feature_contributions.map((c) => (
                <tr key={c.feature}>
                  <td>
                    <div className="mono" style={{ color: "#e2e8f0" }}>{c.feature}</div>
                    <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>{c.description}</div>
                  </td>
                  <td className="mono">{Number(c.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                  <td
                    className="mono"
                    style={{ color: c.shap_contribution >= 0 ? "#fb7185" : "#34d399", fontWeight: 600 }}
                  >
                    {c.shap_contribution >= 0 ? "+" : ""}
                    {c.shap_contribution.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Display-only flow context (explicitly excluded from ML features) */}
        <div className="context-strip">
          <span>
            <strong style={{ color: "#94a3b8" }}>Flow:</strong> #{item.seq_id}
          </span>
          <span>
            <strong style={{ color: "#94a3b8" }}>Time:</strong> {context.timestamp}
          </span>
          <span>
            <strong style={{ color: "#94a3b8" }}>Endpoints:</strong> {context.src_ip}:{context.src_port} &rarr; {context.dst_ip}:{context.dst_port}
          </span>
          <span style={{ color: "#38bdf8" }}>
            [IPs/Ports/Timestamp excluded from ML input]
          </span>
        </div>

        {/* Key TCP Flag & Rate snapshot */}
        <div className="context-strip" style={{ marginTop: "8px" }}>
          <span>SYN={features["SYN Flag Count"] ?? 0}</span>
          <span>ACK={features["ACK Flag Count"] ?? 0}</span>
          <span>RST={features["RST Flag Count"] ?? 0}</span>
          <span>PSH={features["PSH Flag Count"] ?? 0}</span>
          <span>FwdPkts={features["Total Fwd Packets"] ?? 0}</span>
          <span>BwdPkts={features["Total Backward Packets"] ?? 0}</span>
          <span>Pkt/s={Math.round(features["Flow Packets/s"] ?? 0).toLocaleString()}</span>
        </div>
      </div>

      {/* PANEL 2: LLM EXPLANATION LAYER (STRICTLY SEPARATED, EXPLAIN & RECOMMEND ONLY) */}
      <div className="card panel-llm">
        <div className="card-header">
          <h3 className="card-title">
            <Sparkles size={16} color="#818cf8" />
            LLM Alert Explanation Layer
          </h3>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="layer-tag layer-tag-llm">EXPLAIN &amp; RECOMMEND ONLY</span>
            <button
              className="btn"
              style={{ padding: "4px 9px", fontSize: "0.73rem" }}
              onClick={() => onRegenerate(alert)}
              disabled={explanationStatus === "pending"}
              title="Regenerate two-line explanation (bypasses cache)"
            >
              <RefreshCw size={12} />
              Regenerate
            </button>
          </div>
        </div>

        {explanationStatus === "pending" && !explanation && (
          <div className="empty-state" style={{ padding: "22px 0" }}>
            Generating constrained two-line SOC explanation asynchronously...
          </div>
        )}

        {explanationStatus === "error" && !explanation && (
          <div className="empty-state" style={{ padding: "22px 0", color: "#fda4af" }}>
            Failed to fetch explanation from backend. Click Regenerate to retry.
          </div>
        )}

        {explanation && (
          <>
            <div className="llm-two-lines">
              <div className="llm-line-box">
                <div className="llm-line-label">Line 1 &middot; What Happened</div>
                <div className="llm-line-text">{explanation.what_happened}</div>
              </div>
              <div className="llm-line-box action">
                <div className="llm-line-label">Line 2 &middot; What the Analyst Should Do</div>
                <div className="llm-line-text">{explanation.analyst_action}</div>
              </div>
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", marginTop: "10px" }}>
              <span className="status-pill">
                source: {explanation.source === "live_llm" ? "Live LLM" : "Template Fallback"}
              </span>
              <span className="status-pill">
                provider: {explanation.provider} ({explanation.model})
              </span>
              <span className="status-pill">
                latency: {explanation.latency_ms.toFixed(1)} ms {explanation.cached ? "(cached)" : ""}
              </span>
            </div>

            <div className="guardrail-note">
              {explanation.disclaimer}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
