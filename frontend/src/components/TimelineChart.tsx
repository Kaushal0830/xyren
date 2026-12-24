import React from "react";
import type { TimelineBucket } from "../types";

interface Props {
  buckets: TimelineBucket[];
}

export const TimelineChart: React.FC<Props> = ({ buckets }) => {
  const maxTotal = Math.max(
    8,
    ...buckets.map((b) => b.BENIGN + b.DDoS + b.PortScan + b.BruteForce)
  );
  const visible = buckets.slice(-48);
  const barWidth = 14;
  const gap = 4;
  const chartHeight = 110;
  const width = Math.max(480, visible.length * (barWidth + gap) + 12);

  return (
    <div className="card timeline-card">
      <div className="card-header">
        <h3 className="card-title">Live Flow Traffic Timeline (Chronological Replay)</h3>
        <div className="legend-row">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--color-benign)" }} />
            Benign
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--color-ddos)" }} />
            DDoS
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--color-portscan)" }} />
            PortScan
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--color-bruteforce)" }} />
            BruteForce
          </span>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="empty-state" style={{ padding: "24px 0" }}>
          Press <strong>Play Replay</strong> or <strong>Step Batch</strong> to stream held-out CICIDS2017 flows through the XGBoost detector.
        </div>
      ) : (
        <div style={{ width: "100%", overflowX: "auto" }}>
          <svg
            viewBox={`0 0 ${width} ${chartHeight + 22}`}
            style={{ width: "100%", height: "136px", display: "block" }}
            role="img"
            aria-label="Traffic flow replay stacked bar chart"
          >
            {/* Subtle horizontal guide lines */}
            {[0.25, 0.5, 0.75, 1.0].map((frac) => {
              const y = chartHeight - frac * chartHeight;
              return (
                <line
                  key={frac}
                  x1={0}
                  x2={width}
                  y1={y}
                  y2={y}
                  stroke="#1c2840"
                  strokeDasharray="3 4"
                />
              );
            })}

            {visible.map((bucket, idx) => {
              const x = idx * (barWidth + gap) + 6;
              const segments: Array<{ key: string; count: number; color: string }> = [
                { key: "BENIGN", count: bucket.BENIGN, color: "#10b981" },
                { key: "DDoS", count: bucket.DDoS, color: "#f43f5e" },
                { key: "PortScan", count: bucket.PortScan, color: "#f59e0b" },
                { key: "BruteForce", count: bucket.BruteForce, color: "#a855f7" },
              ];

              let currentY = chartHeight;
              return (
                <g key={bucket.tick}>
                  {segments.map((seg) => {
                    if (seg.count <= 0) return null;
                    const h = (seg.count / maxTotal) * (chartHeight - 6);
                    currentY -= h;
                    return (
                      <rect
                        key={seg.key}
                        x={x}
                        y={currentY}
                        width={barWidth}
                        height={Math.max(2, h)}
                        rx={2}
                        fill={seg.color}
                        opacity={seg.key === "BENIGN" ? 0.55 : 0.95}
                      >
                        <title>{`Tick #${bucket.tick} (${bucket.timestamp}) — ${seg.key}: ${seg.count}`}</title>
                      </rect>
                    );
                  })}
                  {idx % 8 === 0 && (
                    <text
                      x={x}
                      y={chartHeight + 15}
                      fill="#64748b"
                      fontSize="9"
                      fontFamily="monospace"
                    >
                      #{bucket.tick}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      )}
    </div>
  );
};
