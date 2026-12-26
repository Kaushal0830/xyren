import React, { useState } from "react";
import { Cpu, FlaskConical, Lock, Play, Terminal } from "lucide-react";
import { analyzeFlow } from "../api";
import type { AnalyzeResponse } from "../types";

interface ProbeForm {
  durationUs: number;
  fwdPkts: number;
  bwdPkts: number;
  fwdPktMean: number;
  fwdPktStd: number;
  bwdPktMean: number;
  bwdPktStd: number;
  iatJitter: number;
  initWinFwd: number;
  initWinBwd: number;
  syn: number;
  ack: number;
  rst: number;
  psh: number;
  fin: number;
}

interface PresetDef {
  id: string;
  label: string;
  tag: string;
  form: ProbeForm;
}

const PRESETS: PresetDef[] = [
  {
    id: "syn_flood",
    label: "SYN Flood (DDoS)",
    tag: "DDoS",
    form: {
      durationUs: 18000,
      fwdPkts: 14,
      bwdPkts: 0,
      fwdPktMean: 10,
      fwdPktStd: 4,
      bwdPktMean: 0,
      bwdPktStd: 0,
      iatJitter: 0.2,
      initWinFwd: 512,
      initWinBwd: -1,
      syn: 1,
      ack: 0,
      rst: 0,
      psh: 0,
      fin: 0,
    },
  },
  {
    id: "portscan",
    label: "Nmap SYN/RST Probe",
    tag: "PortScan",
    form: {
      durationUs: 320,
      fwdPkts: 1,
      bwdPkts: 1,
      fwdPktMean: 4,
      fwdPktStd: 2,
      bwdPktMean: 4,
      bwdPktStd: 0,
      iatJitter: 0.12,
      initWinFwd: 1024,
      initWinBwd: 0,
      syn: 1,
      ack: 0,
      rst: 1,
      psh: 0,
      fin: 0,
    },
  },
  {
    id: "bruteforce",
    label: "SSH-Patator Loop",
    tag: "BruteForce",
    form: {
      durationUs: 540000,
      fwdPkts: 16,
      bwdPkts: 15,
      fwdPktMean: 145,
      fwdPktStd: 78,
      bwdPktMean: 175,
      bwdPktStd: 92,
      iatJitter: 0.28,
      initWinFwd: 29200,
      initWinBwd: 235,
      syn: 1,
      ack: 1,
      rst: 0,
      psh: 1,
      fin: 1,
    },
  },
  {
    id: "benign_https",
    label: "Normal HTTPS Session",
    tag: "BENIGN",
    form: {
      durationUs: 1450000,
      fwdPkts: 18,
      bwdPkts: 26,
      fwdPktMean: 240,
      fwdPktStd: 130,
      bwdPktMean: 760,
      bwdPktStd: 310,
      iatJitter: 1.2,
      initWinFwd: 64240,
      initWinBwd: 29200,
      syn: 0,
      ack: 1,
      rst: 0,
      psh: 1,
      fin: 1,
    },
  },
  {
    id: "k8s_health",
    label: "K8s TCP Health Check",
    tag: "Edge Case",
    form: {
      durationUs: 2400,
      fwdPkts: 2,
      bwdPkts: 2,
      fwdPktMean: 34,
      fwdPktStd: 10,
      bwdPktMean: 48,
      bwdPktStd: 14,
      iatJitter: 0.35,
      initWinFwd: 29200,
      initWinBwd: 29200,
      syn: 1,
      ack: 1,
      rst: 0,
      psh: 0,
      fin: 1,
    },
  },
];

function buildConsistentFeatureVector(f: ProbeForm): Record<string, number> {
  const durUs = Math.max(1, f.durationUs);
  const durS = durUs / 1_000_000;
  const fwdPkts = Math.max(1, Math.round(f.fwdPkts));
  const bwdPkts = Math.max(0, Math.round(f.bwdPkts));
  const totalPkts = fwdPkts + bwdPkts;

  const fwdMean = Math.max(0, f.fwdPktMean);
  const fwdStd = Math.max(0, f.fwdPktStd);
  const bwdMean = bwdPkts > 0 ? Math.max(0, f.bwdPktMean) : 0;
  const bwdStd = bwdPkts > 1 ? Math.max(0, f.bwdPktStd) : 0;

  const fwdTotal = fwdPkts * fwdMean;
  const bwdTotal = bwdPkts * bwdMean;
  const totalBytes = fwdTotal + bwdTotal;
  const pktMean = totalBytes / totalPkts;
  const pktStd = Math.sqrt(
    (fwdPkts * (fwdStd ** 2 + (fwdMean - pktMean) ** 2) +
      bwdPkts * (bwdStd ** 2 + (bwdMean - pktMean) ** 2)) /
      Math.max(1, totalPkts)
  );

  const fwdMin = Math.max(0, fwdMean - 1.1 * fwdStd);
  const fwdMax = Math.min(1500, fwdMean + 1.4 * fwdStd);
  const bwdMin = bwdPkts > 0 ? Math.max(0, bwdMean - 1.1 * bwdStd) : 0;
  const bwdMax = bwdPkts > 0 ? Math.min(1500, bwdMean + 1.4 * bwdStd) : 0;

  const flowIatMean = durUs / Math.max(1, totalPkts - 1);
  const flowIatStd = flowIatMean * Math.max(0.02, f.iatJitter);
  const fwdIatTotal = durUs * 0.88;
  const fwdIatMean = fwdPkts > 1 ? fwdIatTotal / (fwdPkts - 1) : 0;
  const fwdIatStd = fwdPkts > 2 ? fwdIatMean * f.iatJitter : 0;
  const bwdIatTotal = bwdPkts > 1 ? durUs * 0.8 : 0;
  const bwdIatMean = bwdPkts > 1 ? bwdIatTotal / (bwdPkts - 1) : 0;
  const bwdIatStd = bwdPkts > 2 ? bwdIatMean * f.iatJitter : 0;

  const activeMean = durUs > 50_000 ? durUs * 0.45 : 0;
  const idleMean = durUs > 200_000 ? durUs * 0.55 : 0;

  return {
    "Flow Duration": durUs,
    "Total Fwd Packets": fwdPkts,
    "Total Backward Packets": bwdPkts,
    "Total Length of Fwd Packets": Number(fwdTotal.toFixed(2)),
    "Total Length of Bwd Packets": Number(bwdTotal.toFixed(2)),
    "Fwd Packet Length Max": Number(fwdMax.toFixed(2)),
    "Fwd Packet Length Min": Number(fwdMin.toFixed(2)),
    "Fwd Packet Length Mean": Number(fwdMean.toFixed(4)),
    "Fwd Packet Length Std": Number(fwdStd.toFixed(4)),
    "Bwd Packet Length Max": Number(bwdMax.toFixed(2)),
    "Bwd Packet Length Min": Number(bwdMin.toFixed(2)),
    "Bwd Packet Length Mean": Number(bwdMean.toFixed(4)),
    "Bwd Packet Length Std": Number(bwdStd.toFixed(4)),
    "Flow Bytes/s": Number((totalBytes / durS).toFixed(4)),
    "Flow Packets/s": Number((totalPkts / durS).toFixed(4)),
    "Flow IAT Mean": Number(flowIatMean.toFixed(4)),
    "Flow IAT Std": Number(flowIatStd.toFixed(4)),
    "Flow IAT Max": Number((flowIatMean + flowIatStd * 1.6).toFixed(2)),
    "Flow IAT Min": Number((flowIatMean * 0.25).toFixed(2)),
    "Fwd IAT Total": Number(fwdIatTotal.toFixed(2)),
    "Fwd IAT Mean": Number(fwdIatMean.toFixed(4)),
    "Fwd IAT Std": Number(fwdIatStd.toFixed(4)),
    "Fwd IAT Max": Number((fwdIatMean + fwdIatStd * 1.4).toFixed(2)),
    "Fwd IAT Min": Number((fwdIatMean * 0.2).toFixed(2)),
    "Bwd IAT Total": Number(bwdIatTotal.toFixed(2)),
    "Bwd IAT Mean": Number(bwdIatMean.toFixed(4)),
    "Bwd IAT Std": Number(bwdIatStd.toFixed(4)),
    "Bwd IAT Max": Number((bwdIatMean + bwdIatStd * 1.4).toFixed(2)),
    "Bwd IAT Min": Number((bwdIatMean * 0.2).toFixed(2)),
    "Fwd PSH Flags": f.psh > 0 && fwdMean > 15 ? 1 : 0,
    "Fwd Header Length": fwdPkts * 20,
    "Bwd Header Length": bwdPkts * 20,
    "Fwd Packets/s": Number((fwdPkts / durS).toFixed(4)),
    "Bwd Packets/s": Number((bwdPkts / durS).toFixed(4)),
    "Min Packet Length": Number((bwdPkts > 0 ? Math.min(fwdMin, bwdMin) : fwdMin).toFixed(2)),
    "Max Packet Length": Number(Math.max(fwdMax, bwdMax).toFixed(2)),
    "Packet Length Mean": Number(pktMean.toFixed(4)),
    "Packet Length Std": Number(pktStd.toFixed(4)),
    "Packet Length Variance": Number((pktStd ** 2).toFixed(4)),
    "FIN Flag Count": f.fin,
    "SYN Flag Count": f.syn,
    "RST Flag Count": f.rst,
    "PSH Flag Count": f.psh,
    "ACK Flag Count": f.ack,
    "Down/Up Ratio": Number((bwdPkts / fwdPkts).toFixed(4)),
    "Average Packet Size": Number(((totalBytes / totalPkts) * (1 + 1 / Math.max(2, totalPkts))).toFixed(4)),
    "Avg Fwd Segment Size": Number(fwdMean.toFixed(4)),
    "Avg Bwd Segment Size": Number(bwdMean.toFixed(4)),
    "Subflow Fwd Packets": fwdPkts,
    "Subflow Fwd Bytes": Number(fwdTotal.toFixed(2)),
    "Subflow Bwd Packets": bwdPkts,
    "Subflow Bwd Bytes": Number(bwdTotal.toFixed(2)),
    "Init_Win_bytes_forward": f.initWinFwd,
    "Init_Win_bytes_backward": f.initWinBwd,
    "act_data_pkt_fwd": Math.round(fwdPkts * (fwdMean > 20 ? 0.75 : 0.05)),
    "min_seg_size_forward": 20,
    "Active Mean": Number(activeMean.toFixed(2)),
    "Active Std": Number((activeMean * 0.2).toFixed(2)),
    "Active Max": Number((activeMean * 1.2).toFixed(2)),
    "Active Min": Number((activeMean * 0.8).toFixed(2)),
    "Idle Mean": Number(idleMean.toFixed(2)),
    "Idle Std": Number((idleMean * 0.2).toFixed(2)),
    "Idle Max": Number((idleMean * 1.2).toFixed(2)),
    "Idle Min": Number((idleMean * 0.8).toFixed(2)),
  };
}

const CLASS_COLORS: Record<string, string> = {
  BENIGN: "#2ba876",
  DDoS: "#e5484d",
  PortScan: "#d9a520",
  BruteForce: "#e07a2f",
};

export const FlowProbeLab: React.FC = () => {
  const [activePreset, setActivePreset] = useState<string>("syn_flood");
  const [form, setForm] = useState<ProbeForm>(PRESETS[0].form);
  const [rawJsonMode, setRawJsonMode] = useState<boolean>(false);
  const [rawJsonText, setRawJsonText] = useState<string>(() =>
    JSON.stringify(buildConsistentFeatureVector(PRESETS[0].form), null, 2)
  );
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);

  const selectPreset = (preset: PresetDef) => {
    setActivePreset(preset.id);
    setForm(preset.form);
    setRawJsonText(JSON.stringify(buildConsistentFeatureVector(preset.form), null, 2));
    setError(null);
  };

  const updateNum = (key: keyof ProbeForm, val: string) => {
    const parsed = Number(val);
    const next = { ...form, [key]: Number.isFinite(parsed) ? parsed : 0 };
    setForm(next);
    setRawJsonText(JSON.stringify(buildConsistentFeatureVector(next), null, 2));
  };

  const toggleFlag = (key: "syn" | "ack" | "rst" | "psh" | "fin") => {
    const next = { ...form, [key]: form[key] ? 0 : 1 };
    setForm(next);
    setRawJsonText(JSON.stringify(buildConsistentFeatureVector(next), null, 2));
  };

  const handleRunProbe = async () => {
    setRunning(true);
    setError(null);
    try {
      let features: Record<string, number>;
      if (rawJsonMode) {
        const parsed = JSON.parse(rawJsonText);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("Raw JSON must be an object mapping CICIDS2017 feature names to numbers.");
        }
        features = parsed as Record<string, number>;
      } else {
        features = buildConsistentFeatureVector(form);
      }

      const resp = await analyzeFlow({
        features,
        context: {
          flow_id: `PROBE-${activePreset.toUpperCase()}`,
          timestamp: new Date().toISOString().replace("T", " ").slice(0, 19),
          src_ip: "probe-client",
          dst_ip: "target-vip",
          src_port: "ephemeral",
          dst_port: "n/a",
          source_file: "interactive_flow_probe",
        },
        explain_benign: true,
        bypass_cache: true,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const det = result?.detection;
  const exp = result?.explanation;
  const maxAbsShap = det
    ? Math.max(0.05, ...det.top_feature_contributions.map((c) => Math.abs(c.shap_contribution)))
    : 1;

  return (
    <div className="probe-grid">
      {/* Left: Interactive Telemetry Builder */}
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title-group">
            <FlaskConical size={14} color="var(--accent-steel)" />
            <h2 className="panel-title">Interactive Flow Probe (What-If Lab)</h2>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`segmented-btn ${!rawJsonMode ? "active" : ""}`}
              onClick={() => setRawJsonMode(false)}
            >
              Structured
            </button>
            <button
              type="button"
              className={`segmented-btn ${rawJsonMode ? "active" : ""}`}
              onClick={() => {
                setRawJsonText(JSON.stringify(buildConsistentFeatureVector(form), null, 2));
                setRawJsonMode(true);
              }}
            >
              Raw JSON (64f)
            </button>
          </div>
        </div>

        <div className="panel-body">
          <div className="section-label">
            <span>Attack &amp; Benign Archetype Presets</span>
            <span style={{ fontWeight: 400 }}>click to load, then tweak live</span>
          </div>

          <div className="preset-row">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`btn ${activePreset === p.id ? "btn-primary" : ""}`}
                style={{ padding: "5px 9px", fontSize: "0.73rem" }}
                onClick={() => selectPreset(p)}
              >
                {p.label}
              </button>
            ))}
          </div>

          {!rawJsonMode ? (
            <>
              <div className="probe-fields">
                <label className="field-group">
                  <span className="field-label">
                    <span>Flow Duration (µs)</span>
                    <span style={{ color: "var(--text-tertiary)" }}>{(form.durationUs / 1000).toFixed(2)} ms</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.durationUs}
                    onChange={(e) => updateNum("durationUs", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>IAT Jitter Ratio</span>
                    <span style={{ color: "var(--text-tertiary)" }}>std / mean</span>
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    className="field-input"
                    value={form.iatJitter}
                    onChange={(e) => updateNum("iatJitter", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Total Fwd Packets</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.fwdPkts}
                    onChange={(e) => updateNum("fwdPkts", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Total Backward Packets</span>
                    <span style={{ color: "var(--text-tertiary)" }}>
                      Down/Up {(form.bwdPkts / Math.max(1, form.fwdPkts)).toFixed(2)}
                    </span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.bwdPkts}
                    onChange={(e) => updateNum("bwdPkts", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Fwd Pkt Length Mean (B)</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.fwdPktMean}
                    onChange={(e) => updateNum("fwdPktMean", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Bwd Pkt Length Mean (B)</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.bwdPktMean}
                    onChange={(e) => updateNum("bwdPktMean", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Init TCP Window Fwd</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.initWinFwd}
                    onChange={(e) => updateNum("initWinFwd", e.target.value)}
                  />
                </label>

                <label className="field-group">
                  <span className="field-label">
                    <span>Init TCP Window Bwd</span>
                  </span>
                  <input
                    type="number"
                    className="field-input"
                    value={form.initWinBwd}
                    onChange={(e) => updateNum("initWinBwd", e.target.value)}
                  />
                </label>
              </div>

              <div className="section-label" style={{ marginTop: "12px", marginBottom: "4px" }}>
                <span>TCP Control Flags</span>
                <span style={{ fontWeight: 400 }}>toggle to test sensitivity</span>
              </div>
              <div className="flag-toggle-row">
                {(["syn", "ack", "rst", "psh", "fin"] as const).map((flag) => (
                  <button
                    key={flag}
                    type="button"
                    className={`flag-btn ${form[flag] ? "active" : ""}`}
                    onClick={() => toggleFlag(flag)}
                  >
                    {flag.toUpperCase()}={form[flag]}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <div>
              <div className="section-label">
                <span>Raw 64-Feature JSON Payload</span>
                <span style={{ fontWeight: 400 }}>sent directly to POST /api/analyze</span>
              </div>
              <textarea
                className="csv-textarea"
                style={{ minHeight: "290px" }}
                value={rawJsonText}
                onChange={(e) => setRawJsonText(e.target.value)}
              />
            </div>
          )}

          {error && (
            <div className="email-feedback err" style={{ marginTop: "10px" }}>
              {error}
            </div>
          )}

          <div style={{ marginTop: "14px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: "10px" }}>
            <span className="panel-subtitle">Calls live POST /api/analyze (XGBoost + 2-Line Advisor)</span>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void handleRunProbe()}
              disabled={running}
            >
              <Play size={13} />
              {running ? "Scoring..." : "Run Detection + Advisor"}
            </button>
          </div>
        </div>
      </section>

      {/* Right: Live Separated Verdict + Explanation */}
      <div className="inspector-col" style={{ position: "static" }}>
        {!det ? (
          <section className="panel">
            <div className="panel-header">
              <div className="panel-title-group">
                <Cpu size={14} color="var(--text-tertiary)" />
                <h2 className="panel-title">Live Probe Result</h2>
              </div>
              <span className="panel-subtitle">awaiting execution</span>
            </div>
            <div className="empty-box" style={{ padding: "64px 24px" }}>
              <FlaskConical size={20} color="var(--text-tertiary)" />
              <span>
                Select any preset or modify TCP flags, packet counts, and timing, then click{" "}
                <strong style={{ color: "var(--text-primary)" }}>Run Detection + Advisor</strong> to inspect how
                XGBoost probabilities and TreeSHAP drivers shift in real time.
              </span>
            </div>
          </section>
        ) : (
          <>
            <section className="panel panel-ml-accent">
              <div className="panel-header">
                <div className="panel-title-group">
                  <Cpu size={14} color="var(--accent-steel)" />
                  <h2 className="panel-title">Detection Verdict</h2>
                  <span className="panel-subtitle">{det.inference_latency_ms.toFixed(2)} ms</span>
                </div>
                <span className="module-pill module-pill-ml">DECISION · XGBOOST</span>
              </div>
              <div className="panel-body">
                <div className="verdict-row">
                  <div className="verdict-primary">
                    <span className={`class-badge badge-${det.predicted_class}`} style={{ fontSize: "0.8rem", padding: "3px 9px" }}>
                      {det.predicted_class}
                    </span>
                    <span className="verdict-conf">{(det.confidence * 100).toFixed(1)}%</span>
                    {det.applied_threshold !== null && (
                      <span className="sys-chip">
                        threshold &ge; <strong>{det.applied_threshold.toFixed(2)}</strong>
                      </span>
                    )}
                  </div>
                </div>

                <div className="prob-stack">
                  {(["BENIGN", "DDoS", "BruteForce", "PortScan"] as const).map((cls) => {
                    const prob = det.probabilities[cls] ?? 0;
                    const isPred = cls === det.predicted_class;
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
                          {isPred && det.applied_threshold !== null && (
                            <div
                              className="threshold-tick"
                              style={{ left: `${Math.min(99, det.applied_threshold * 100)}%` }}
                            />
                          )}
                        </div>
                        <span className="prob-val">{(prob * 100).toFixed(1)}%</span>
                      </div>
                    );
                  })}
                </div>

                <div className="section-label">
                  <span>Top TreeSHAP Feature Drivers</span>
                </div>
                <div className="table-scroll" style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th className="num-col">Value</th>
                        <th className="num-col">SHAP</th>
                      </tr>
                    </thead>
                    <tbody>
                      {det.top_feature_contributions.map((c) => {
                        const pct = Math.min(100, (Math.abs(c.shap_contribution) / maxAbsShap) * 100);
                        const isPos = c.shap_contribution >= 0;
                        return (
                          <tr key={c.feature}>
                            <td className="mono">{c.feature}</td>
                            <td className="num-col">{Number(c.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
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
                                <span style={{ color: isPos ? "#f38b8f" : "#7ee2b8", fontWeight: 600, minWidth: "50px" }}>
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
              </div>
            </section>

            {exp && (
              <section className="panel panel-llm-accent">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <Terminal size={14} color="var(--accent-advisor)" />
                    <h2 className="panel-title">SOC Triage Advisor</h2>
                  </div>
                  <span className="module-pill module-pill-llm">EXPLAIN &amp; RECOMMEND ONLY</span>
                </div>
                <div className="panel-body">
                  <div className="advisor-lines">
                    <div className="advisor-block">
                      <div className="advisor-block-label">01 · What Happened</div>
                      <div className="advisor-block-text">{exp.what_happened}</div>
                    </div>
                    <div className="advisor-block action">
                      <div className="advisor-block-label">02 · Recommended Analyst Action</div>
                      <div className="advisor-block-text">{exp.analyst_action}</div>
                    </div>
                  </div>
                  <div className="guardrail-strip" style={{ marginTop: "10px" }}>
                    <Lock size={11} />
                    <span>{exp.disclaimer}</span>
                  </div>
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
};
