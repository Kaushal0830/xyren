import React from "react";
import { AlertTriangle, BarChart2, Database, Grid, ShieldCheck } from "lucide-react";
import type { MetricsApiResponse } from "../types";

interface Props {
  data: MetricsApiResponse | null;
  loading: boolean;
}

export const ModelDiagnostics: React.FC<Props> = ({ data, loading }) => {
  if (loading) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
        <div className="diag-strip">
          {[0, 1, 2, 3].map((i) => (
            <div className="telemetry-cell" key={i}>
              <div className="skeleton-line" style={{ width: "55%", marginBottom: "10px" }} />
              <div className="skeleton-line" style={{ width: "42%", height: "22px", marginBottom: "8px" }} />
              <div className="skeleton-line" style={{ width: "70%" }} />
            </div>
          ))}
        </div>
        <div className="panel">
          <div className="panel-body">
            <div className="skeleton-line" style={{ width: "35%", marginBottom: "12px" }} />
            <div className="skeleton-line" style={{ width: "100%", height: "120px" }} />
          </div>
        </div>
      </div>
    );
  }

  if (!data || !data.metrics?.production_model) {
    return (
      <div className="panel">
        <div className="empty-box">
          Evaluation artifacts unavailable. Run the training pipeline to generate metrics and false-positive diagnostics.
        </div>
      </div>
    );
  }

  const prod = data.metrics.production_model;
  const base = data.metrics.baseline_unweighted_model;
  const cm = prod.confusion_matrix;
  const fp = data.false_positive_analysis;
  const cleaning = data.metrics.cleaning_report as Record<string, unknown>;
  const topFeatures = (data.metrics.top_feature_importances ?? []).slice(0, 8);
  const maxShare = Math.max(0.01, ...topFeatures.map((f) => f.normalized_share));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
      {/* Executive Evaluation Bar */}
      <section className="diag-strip">
        <div className="telemetry-cell">
          <div className="telemetry-head">
            <span className="telemetry-label">Macro F1 (Primary)</span>
            <span className="sev-tag">BALANCED</span>
          </div>
          <div className="telemetry-num-row">
            <span className="telemetry-num">{(prod.macro_f1 * 100).toFixed(2)}%</span>
          </div>
          <div className="telemetry-sub mono">
            Unweighted baseline: {(base.macro_f1 * 100).toFixed(2)}%
          </div>
          <div className="micro-bar">
            <div className="micro-bar-fill" style={{ width: `${prod.macro_f1 * 100}%`, background: "var(--accent-steel)" }} />
          </div>
        </div>

        <div className="telemetry-cell">
          <div className="telemetry-head">
            <span className="telemetry-label">Macro PR-AUC</span>
            <span className="sev-tag">IMBALANCE</span>
          </div>
          <div className="telemetry-num-row">
            <span className="telemetry-num">{(prod.macro_pr_auc * 100).toFixed(2)}%</span>
          </div>
          <div className="telemetry-sub">
            Preferred over ROC-AUC ({(prod.macro_roc_auc * 100).toFixed(2)}%)
          </div>
          <div className="micro-bar">
            <div className="micro-bar-fill" style={{ width: `${prod.macro_pr_auc * 100}%`, background: "var(--accent-advisor)" }} />
          </div>
        </div>

        <div className="telemetry-cell">
          <div className="telemetry-head">
            <span className="telemetry-label">Attack Detection Rate</span>
            <span className="sev-tag">RECALL</span>
          </div>
          <div className="telemetry-num-row">
            <span className="telemetry-num" style={{ color: "#7ee2b8" }}>
              {(prod.binary_attack_detection_rate * 100).toFixed(2)}%
            </span>
          </div>
          <div className="telemetry-sub mono">
            Baseline: {(base.binary_attack_detection_rate * 100).toFixed(2)}%
          </div>
          <div className="micro-bar">
            <div
              className="micro-bar-fill"
              style={{ width: `${prod.binary_attack_detection_rate * 100}%`, background: "var(--sev-normal)" }}
            />
          </div>
        </div>

        <div className="telemetry-cell">
          <div className="telemetry-head">
            <span className="telemetry-label">Benign False Positive Rate</span>
            <span className="sev-tag sev-tag-crit">NOISE</span>
          </div>
          <div className="telemetry-num-row">
            <span className="telemetry-num" style={{ color: "#f38b8f" }}>
              {(prod.benign_false_positive_rate * 100).toFixed(2)}%
            </span>
          </div>
          <div className="telemetry-sub mono">
            {prod.benign_false_positive_count} / {fp.summary.total_benign_test_flows.toLocaleString()} benign flows
          </div>
          <div className="micro-bar">
            <div
              className="micro-bar-fill"
              style={{
                width: `${Math.min(100, prod.benign_false_positive_rate * 100 * 10)}%`,
                background: "var(--sev-critical)",
              }}
            />
          </div>
        </div>
      </section>

      {/* Per-Class Performance + Confusion Matrix */}
      <div className="diag-two-col">
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-group">
              <ShieldCheck size={14} color="var(--accent-steel)" />
              <h2 className="panel-title">Per-Class Held-Out Test Performance</h2>
            </div>
            <span className="sys-chip">
              Accuracy: <strong>{(prod.accuracy * 100).toFixed(2)}%</strong> (misleading alone)
            </span>
          </div>
          <div className="panel-body" style={{ padding: 0 }}>
            <div className="table-scroll">
              <table className="data-table">
              <thead>
                <tr>
                  <th>Class</th>
                  <th className="num-col">Precision</th>
                  <th className="num-col">Recall</th>
                  <th className="num-col">F1</th>
                  <th className="num-col">PR-AUC</th>
                  <th className="num-col">Support</th>
                  <th className="num-col">Thresh</th>
                </tr>
              </thead>
              <tbody>
                {cm.labels.map((cls) => {
                  const m = prod.per_class[cls];
                  const t = data.metrics.tuned_thresholds[cls];
                  return (
                    <tr key={cls}>
                      <td>
                        <span className={`class-badge badge-${cls}`}>{cls}</span>
                      </td>
                      <td className="num-col">{(m.precision * 100).toFixed(2)}%</td>
                      <td className="num-col">{(m.recall * 100).toFixed(2)}%</td>
                      <td className="num-col">
                        <div className="inline-metric">
                          <div className="inline-bar">
                            <div className="inline-bar-fill" style={{ width: `${m.f1 * 100}%` }} />
                          </div>
                          <strong style={{ color: "var(--text-primary)" }}>{(m.f1 * 100).toFixed(2)}%</strong>
                        </div>
                      </td>
                      <td className="num-col">{(m.pr_auc * 100).toFixed(2)}%</td>
                      <td className="num-col" style={{ color: "var(--text-secondary)" }}>
                        {m.support.toLocaleString()}
                      </td>
                      <td className="num-col" style={{ color: "var(--text-secondary)" }}>
                        {t ? t.toFixed(2) : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
            <div
              style={{
                padding: "10px 12px",
                borderTop: "1px solid var(--border-subtle)",
                fontSize: "0.73rem",
                color: "var(--text-secondary)",
                background: "var(--bg-inset)",
              }}
            >
              <strong style={{ color: "var(--text-primary)" }}>Imbalance handling:</strong> Damped inverse-frequency
              sample weights + validation-set coordinate-ascent threshold tuning · split:{" "}
              <span className="mono">{data.metrics.split_strategy}</span>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-group">
              <Grid size={14} color="var(--accent-steel)" />
              <h2 className="panel-title">Confusion Matrix</h2>
              <span className="panel-subtitle">rows = true · cols = predicted</span>
            </div>
          </div>
          <div className="panel-body">
            <div className="table-scroll">
              <table className="cm-table">
              <thead>
                <tr>
                  <th style={{ textAlign: "left", color: "var(--text-tertiary)" }}>TRUE \ PRED</th>
                  {cm.labels.map((lbl) => (
                    <th key={lbl}>{lbl}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.labels.map((rowLbl, rIdx) => (
                  <tr key={rowLbl}>
                    <td className="cm-row-label">{rowLbl}</td>
                    {cm.counts[rIdx].map((cnt, cIdx) => {
                      const norm = cm.normalized[rIdx][cIdx];
                      const isDiag = rIdx === cIdx;
                      const bg = isDiag
                        ? `rgba(43, 168, 118, ${0.1 + norm * 0.28})`
                        : cnt > 0
                        ? `rgba(229, 72, 77, ${0.1 + Math.min(0.42, norm * 3.5)})`
                        : "var(--bg-inset)";
                      return (
                        <td
                          key={cIdx}
                          className="cm-cell"
                          style={{ background: bg }}
                          title={`True ${rowLbl} predicted as ${cm.labels[cIdx]}: ${cnt} flows (${(norm * 100).toFixed(2)}%)`}
                        >
                          <div className="cm-count">{cnt.toLocaleString()}</div>
                          <div className="cm-pct">{(norm * 100).toFixed(1)}%</div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          </div>
        </section>
      </div>

      {/* False Positive Root-Cause & Operational Cost Analysis */}
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title-group">
            <AlertTriangle size={14} color="var(--sev-critical)" />
            <h2 className="panel-title">False Positive Root-Cause &amp; Operational Cost Analysis</h2>
          </div>
          <span className="sys-chip">
            Total Benign FPs: <strong>{fp.summary.total_false_positives}</strong> /{" "}
            {fp.summary.total_benign_test_flows.toLocaleString()} ({(fp.summary.overall_benign_fpr * 100).toFixed(2)}%)
          </span>
        </div>

        <div className="panel-body">
          <div className="fp-grid">
            {Object.entries(fp.by_predicted_attack).map(([attackCls, detail]) => (
              <div className="fp-module" key={attackCls}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
                  <span className={`class-badge badge-${attackCls}`}>BENIGN &rarr; {attackCls}</span>
                  <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 600 }}>
                    {detail.false_positive_count} FPs ({(detail.class_fpr_over_benign * 100).toFixed(2)}%)
                  </span>
                </div>

                <div className="fp-cost-banner">
                  <strong>Operational Cost:</strong> {detail.operational_cost}
                </div>

                {detail.top_driving_features.length > 0 && (
                  <div>
                    <div className="section-label" style={{ marginBottom: "5px" }}>
                      <span>Median Feature Overlap</span>
                      <span style={{ fontWeight: 400 }}>FP vs Benign vs Attack</span>
                    </div>
                    <div className="table-scroll" style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-xs)" }}>
                      <table className="data-table" style={{ fontSize: "0.7rem" }}>
                        <thead>
                          <tr>
                            <th>Feature</th>
                            <th className="num-col">FP</th>
                            <th className="num-col">Benign</th>
                            <th className="num-col">Attack</th>
                          </tr>
                        </thead>
                        <tbody>
                          {detail.top_driving_features.slice(0, 3).map((d) => (
                            <tr key={d.feature}>
                              <td className="mono">{d.feature}</td>
                              <td className="num-col" style={{ color: "#f38b8f" }}>
                                {d.fp_median.toLocaleString()}
                              </td>
                              <td className="num-col" style={{ color: "#7ee2b8" }}>
                                {d.true_benign_median.toLocaleString()}
                              </td>
                              <td className="num-col" style={{ color: "#ebd07a" }}>
                                {d.true_attack_median.toLocaleString()}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                <div>
                  <div className="section-label" style={{ marginBottom: "3px" }}>
                    Likely Benign Root Causes
                  </div>
                  <ul className="clean-list">
                    {detail.likely_benign_causes.slice(0, 2).map((cause, idx) => (
                      <li key={idx}>{cause}</li>
                    ))}
                  </ul>
                </div>

                {detail.mitigation_strategies && detail.mitigation_strategies.length > 0 && (
                  <div>
                    <div className="section-label" style={{ marginBottom: "3px" }}>
                      SOC Reduction Levers
                    </div>
                    <ul className="clean-list">
                      {detail.mitigation_strategies.slice(0, 2).map((m, idx) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Bottom Row: Top Global Feature Importance + CICIDS2017 Cleaning Audit */}
      <div className="diag-two-col">
        {topFeatures.length > 0 && (
          <section className="panel">
            <div className="panel-header">
              <div className="panel-title-group">
                <BarChart2 size={14} color="var(--accent-steel)" />
                <h2 className="panel-title">Top Global XGBoost Features (Gain)</h2>
              </div>
              <span className="panel-subtitle">behavioral flow signals only</span>
            </div>
            <div className="panel-body">
              <div className="feat-imp-list">
                {topFeatures.map((feat) => (
                  <div className="feat-imp-row" key={feat.feature} title={feat.description}>
                    <span className="mono" style={{ color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {feat.feature}
                    </span>
                    <div className="prob-track" style={{ height: "5px" }}>
                      <div
                        className="prob-fill"
                        style={{
                          width: `${Math.max(2, (feat.normalized_share / maxShare) * 100)}%`,
                          background: "var(--accent-steel)",
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: "right", color: "var(--text-secondary)" }}>
                      {(feat.normalized_share * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}

        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-group">
              <Database size={14} color="var(--accent-steel)" />
              <h2 className="panel-title">CICIDS2017 Data Hygiene &amp; Leakage Audit</h2>
            </div>
            <span className="sys-chip">{data.metrics.dataset_kind}</span>
          </div>
          <div className="panel-body">
            <div className="audit-grid" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
              <div className="kv-cell">
                <div className="kv-key">Raw Flows</div>
                <div className="kv-val">{Number(cleaning.raw_rows ?? 0).toLocaleString()}</div>
              </div>
              <div className="kv-cell">
                <div className="kv-key">Clean Unique</div>
                <div className="kv-val" style={{ color: "#7ee2b8" }}>
                  {Number(cleaning.clean_unique_rows ?? 0).toLocaleString()}
                </div>
              </div>
              <div className="kv-cell">
                <div className="kv-key">Features Kept</div>
                <div className="kv-val">{Number(cleaning.final_feature_count ?? 0)}</div>
              </div>
              <div className="kv-cell">
                <div className="kv-key">Dropped Inf/NaN</div>
                <div className="kv-val">{Number(cleaning.dropped_nan_or_inf_rows ?? 0).toLocaleString()}</div>
              </div>
              <div className="kv-cell">
                <div className="kv-key">Dropped Neg-Dur</div>
                <div className="kv-val">
                  {Number(cleaning.dropped_negative_duration_or_rate_rows ?? 0).toLocaleString()}
                </div>
              </div>
              <div className="kv-cell">
                <div className="kv-key">Dropped Dupes</div>
                <div className="kv-val">
                  {Number(cleaning.dropped_exact_duplicate_rows ?? 0).toLocaleString()}
                </div>
              </div>
            </div>

            <div className="context-footer" style={{ marginTop: "12px" }}>
              <span>
                Split: <strong style={{ color: "var(--text-primary)" }}>{data.metrics.split_strategy}</strong>
              </span>
              <span className="exclusion-note">IPs, Ports, Flow ID &amp; Timestamp dropped pre-training</span>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
