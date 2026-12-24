import React from "react";
import type { MetricsApiResponse } from "../types";

interface Props {
  data: MetricsApiResponse | null;
  loading: boolean;
}

export const ModelDiagnostics: React.FC<Props> = ({ data, loading }) => {
  if (loading) {
    return <div className="card empty-state">Loading held-out test metrics and false-positive diagnostics...</div>;
  }
  if (!data || !data.metrics?.production_model) {
    return <div className="card empty-state">Metrics artifacts unavailable. Train the model first.</div>;
  }

  const prod = data.metrics.production_model;
  const base = data.metrics.baseline_unweighted_model;
  const cm = prod.confusion_matrix;
  const fp = data.false_positive_analysis;
  const cleaning = data.metrics.cleaning_report as Record<string, unknown>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* Imbalance Handling Ablation Summary */}
      <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}>
        <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-ml)" }}>
          <div className="kpi-label">Macro F1 (Primary)</div>
          <div className="kpi-value">{(prod.macro_f1 * 100).toFixed(2)}%</div>
          <div className="kpi-sub">
            Unweighted baseline: {(base.macro_f1 * 100).toFixed(2)}%
          </div>
        </div>
        <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-llm)" }}>
          <div className="kpi-label">Macro PR-AUC</div>
          <div className="kpi-value">{(prod.macro_pr_auc * 100).toFixed(2)}%</div>
          <div className="kpi-sub">
            Preferred over ROC-AUC under imbalance
          </div>
        </div>
        <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-benign)" }}>
          <div className="kpi-label">Attack Detection Rate</div>
          <div className="kpi-value">{(prod.binary_attack_detection_rate * 100).toFixed(2)}%</div>
          <div className="kpi-sub">
            Baseline: {(base.binary_attack_detection_rate * 100).toFixed(2)}%
          </div>
        </div>
        <div className="kpi-card" style={{ ["--accent" as string]: "var(--color-ddos)" }}>
          <div className="kpi-label">Benign False Positive Rate</div>
          <div className="kpi-value">{(prod.benign_false_positive_rate * 100).toFixed(2)}%</div>
          <div className="kpi-sub">
            {prod.benign_false_positive_count} benign flows flagged on test set
          </div>
        </div>
      </div>

      {/* Per-Class Metrics + Confusion Matrix */}
      <div className="diag-grid">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Per-Class Precision, Recall, F1 &amp; PR-AUC (Held-Out Test)</h3>
            <span className="status-pill">Accuracy: {(prod.accuracy * 100).toFixed(2)}% (misleading alone)</span>
          </div>
          <table className="metrics-table">
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>PR-AUC</th>
                <th>Support</th>
                <th>Threshold</th>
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
                    <td className="mono">{(m.precision * 100).toFixed(2)}%</td>
                    <td className="mono">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="mono" style={{ fontWeight: 700 }}>{(m.f1 * 100).toFixed(2)}%</td>
                    <td className="mono">{(m.pr_auc * 100).toFixed(2)}%</td>
                    <td className="mono">{m.support.toLocaleString()}</td>
                    <td className="mono">{t ? t.toFixed(2) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div style={{ marginTop: "12px", fontSize: "0.76rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
            <strong>Imbalance handling:</strong> Damped inverse-frequency class weights during XGBoost training plus validation-set coordinate-ascent threshold tuning (split: <span className="mono">{data.metrics.split_strategy}</span>).
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Confusion Matrix (Rows = True, Cols = Predicted)</h3>
          </div>
          <table className="cm-grid">
            <thead>
              <tr>
                <th style={{ textAlign: "left", color: "var(--text-muted)", fontSize: "0.72rem" }}>True \ Pred</th>
                {cm.labels.map((lbl) => (
                  <th key={lbl} style={{ color: "var(--text-secondary)", fontSize: "0.74rem", paddingBottom: "6px" }}>
                    {lbl}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {cm.labels.map((rowLbl, rIdx) => (
                <tr key={rowLbl}>
                  <td style={{ fontWeight: 700, color: "var(--text-secondary)", paddingRight: "8px" }}>{rowLbl}</td>
                  {cm.counts[rIdx].map((cnt, cIdx) => {
                    const norm = cm.normalized[rIdx][cIdx];
                    const isDiag = rIdx === cIdx;
                    const bg = isDiag
                      ? `rgba(16, 185, 129, ${0.12 + norm * 0.45})`
                      : cnt > 0
                      ? `rgba(244, 63, 94, ${0.1 + Math.min(0.6, norm * 4)})`
                      : "rgba(15, 22, 37, 0.7)";
                    return (
                      <td key={cIdx} className="cm-cell" style={{ background: bg }}>
                        <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>{cnt.toLocaleString()}</div>
                        <div style={{ fontSize: "0.68rem", color: "var(--text-secondary)" }}>
                          {(norm * 100).toFixed(1)}%
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* False Positive Root-Cause & Operational Cost Analysis */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">False Positive Root-Cause &amp; Operational Cost Analysis</h3>
          <span className="status-pill">
            Total Benign FPs: {fp.summary.total_false_positives} / {fp.summary.total_benign_test_flows.toLocaleString()} ({(fp.summary.overall_benign_fpr * 100).toFixed(2)}%)
          </span>
        </div>

        <div className="fp-cards">
          {Object.entries(fp.by_predicted_attack).map(([attackCls, detail]) => (
            <div className="fp-card" key={attackCls}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "8px" }}>
                <span className={`class-badge badge-${attackCls}`}>BENIGN &rarr; {attackCls}</span>
                <span className="mono" style={{ fontSize: "0.8rem", fontWeight: 700 }}>
                  {detail.false_positive_count} FPs ({(detail.class_fpr_over_benign * 100).toFixed(2)}%)
                </span>
              </div>

              <div className="fp-cost-box">
                <strong>Operational Cost:</strong> {detail.operational_cost}
              </div>

              {detail.top_driving_features.length > 0 && (
                <div style={{ marginTop: "8px" }}>
                  <div style={{ fontSize: "0.7rem", textTransform: "uppercase", color: "var(--text-muted)", fontWeight: 700 }}>
                    Top Feature Overlap (Median: FP vs True Benign vs Attack)
                  </div>
                  <table className="shap-table" style={{ fontSize: "0.72rem" }}>
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>FP</th>
                        <th>Benign</th>
                        <th>Attack</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.top_driving_features.slice(0, 3).map((d) => (
                        <tr key={d.feature}>
                          <td className="mono">{d.feature}</td>
                          <td className="mono" style={{ color: "#fda4af" }}>{d.fp_median.toLocaleString()}</td>
                          <td className="mono" style={{ color: "#6ee7b7" }}>{d.true_benign_median.toLocaleString()}</td>
                          <td className="mono" style={{ color: "#fcd34d" }}>{d.true_attack_median.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div style={{ marginTop: "10px", fontSize: "0.74rem", fontWeight: 700, color: "var(--text-secondary)" }}>
                Root Causes
              </div>
              <ul className="bullet-list">
                {detail.likely_benign_causes.slice(0, 2).map((cause, idx) => (
                  <li key={idx}>{cause}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>

      {/* CICIDS2017 Data Cleaning Audit */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">CICIDS2017 Data Hygiene &amp; Leakage Prevention Audit</h3>
          <span className="status-pill">Dataset: {data.metrics.dataset_kind}</span>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "10px" }}>
          <span className="status-pill">Raw rows: {Number(cleaning.raw_rows ?? 0).toLocaleString()}</span>
          <span className="status-pill">Clean unique rows: {Number(cleaning.clean_unique_rows ?? 0).toLocaleString()}</span>
          <span className="status-pill">Dropped Inf/NaN: {Number(cleaning.dropped_nan_or_inf_rows ?? 0).toLocaleString()}</span>
          <span className="status-pill">Dropped neg-duration: {Number(cleaning.dropped_negative_duration_or_rate_rows ?? 0).toLocaleString()}</span>
          <span className="status-pill">Dropped exact duplicates: {Number(cleaning.dropped_exact_duplicate_rows ?? 0).toLocaleString()}</span>
          <span className="status-pill">Behavioral features kept: {Number(cleaning.final_feature_count ?? 0)}</span>
        </div>
      </div>
    </div>
  );
};
