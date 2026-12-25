import React, { useState } from "react";
import { Activity } from "lucide-react";
import type { TimelineBucket } from "../types";

interface Props {
  buckets: TimelineBucket[];
}

const SEGMENTS = [
  { key: "BENIGN" as const, label: "Benign", color: "#264e41" },
  { key: "PortScan" as const, label: "PortScan", color: "#d9a520" },
  { key: "BruteForce" as const, label: "BruteForce", color: "#e07a2f" },
  { key: "DDoS" as const, label: "DDoS", color: "#e5484d" },
];

export const TimelineChart: React.FC<Props> = ({ buckets }) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const visible = buckets.slice(-56);
  const maxTotal = Math.max(
    8,
    ...visible.map((b) => b.BENIGN + b.DDoS + b.PortScan + b.BruteForce)
  );
  const peakAlerts = visible.reduce(
    (mx, b) => Math.max(mx, b.DDoS + b.PortScan + b.BruteForce),
    0
  );

  const leftPad = 32;
  const rightPad = 10;
  const topPad = 10;
  const chartHeight = 112;
  const bottomPad = 22;
  const slotWidth = 16;
  const barWidth = 11;
  const totalWidth = Math.max(640, leftPad + visible.length * slotWidth + rightPad);
  const svgHeight = topPad + chartHeight + bottomPad;

  const hovered = hoveredIdx !== null ? visible[hoveredIdx] ?? null : null;
  const yTicks = [0, Math.round(maxTotal / 2), maxTotal];

  return (
    <section className="panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Activity size={14} color="var(--accent-steel)" />
          <h2 className="panel-title">Flow Telemetry Timeline</h2>
          <span className="panel-subtitle">
            {visible.length > 0
              ? `${visible.length} windows · peak ${peakAlerts} alerts/batch`
              : "chronological CICIDS2017 stream"}
          </span>
        </div>

        <div className="chart-legend">
          {SEGMENTS.map((seg) => (
            <span className="legend-item" key={seg.key}>
              <span className="legend-box" style={{ background: seg.color }} />
              {seg.label}
            </span>
          ))}
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="empty-box" style={{ padding: "28px 16px" }}>
          <span>
            Awaiting flow ingestion. Select <strong style={{ color: "var(--text-primary)" }}>Start Replay</strong> or{" "}
            <strong style={{ color: "var(--text-primary)" }}>Step</strong> to score held-out CICIDS2017 traffic.
          </span>
        </div>
      ) : (
        <div className="chart-stage" onMouseLeave={() => setHoveredIdx(null)}>
          {hovered && (
            <div className="chart-tooltip">
              <div className="chart-tooltip-head">
                <span>Window #{hovered.tick}</span>
                <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>
                  {hovered.timestamp.split(" ").pop()}
                </span>
              </div>
              <div className="chart-tooltip-row">
                <span style={{ color: "#f38b8f" }}>DDoS</span>
                <strong>{hovered.DDoS}</strong>
              </div>
              <div className="chart-tooltip-row">
                <span style={{ color: "#f2aa74" }}>BruteForce</span>
                <strong>{hovered.BruteForce}</strong>
              </div>
              <div className="chart-tooltip-row">
                <span style={{ color: "#ebd07a" }}>PortScan</span>
                <strong>{hovered.PortScan}</strong>
              </div>
              <div className="chart-tooltip-row">
                <span style={{ color: "#7ee2b8" }}>Benign</span>
                <strong>{hovered.BENIGN}</strong>
              </div>
            </div>
          )}

          <div style={{ width: "100%", overflowX: "auto" }}>
            <svg
              viewBox={`0 0 ${totalWidth} ${svgHeight}`}
              style={{ width: "100%", height: "144px", display: "block" }}
              role="img"
              aria-label="Chronological network flow telemetry timeline"
            >
              {/* Horizontal Grid & Y-Axis Ticks */}
              {yTicks.map((tickVal) => {
                const y = topPad + chartHeight - (tickVal / maxTotal) * chartHeight;
                return (
                  <g key={tickVal}>
                    <line
                      x1={leftPad}
                      x2={totalWidth - rightPad}
                      y1={y}
                      y2={y}
                      stroke="#1b202b"
                      strokeWidth={1}
                    />
                    <text
                      x={leftPad - 7}
                      y={y + 3}
                      textAnchor="end"
                      fill="#5a6578"
                      fontSize="9"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {tickVal}
                    </text>
                  </g>
                );
              })}

              {/* Stacked Bars */}
              {visible.map((bucket, idx) => {
                const slotX = leftPad + idx * slotWidth;
                const barX = slotX + (slotWidth - barWidth) / 2;
                const isHovered = hoveredIdx === idx;
                const alertSum = bucket.DDoS + bucket.PortScan + bucket.BruteForce;
                let currentY = topPad + chartHeight;

                return (
                  <g
                    key={bucket.tick}
                    onMouseEnter={() => setHoveredIdx(idx)}
                    style={{ cursor: "crosshair" }}
                  >
                    {/* Hover column highlight */}
                    <rect
                      x={slotX}
                      y={topPad}
                      width={slotWidth}
                      height={chartHeight}
                      fill={isHovered ? "rgba(78, 161, 211, 0.08)" : "transparent"}
                    />

                    {SEGMENTS.map((seg) => {
                      const val = bucket[seg.key];
                      if (val <= 0) return null;
                      const h = Math.max(2, (val / maxTotal) * chartHeight);
                      currentY -= h;
                      return (
                        <rect
                          key={seg.key}
                          x={barX}
                          y={currentY}
                          width={barWidth}
                          height={h}
                          rx={1}
                          fill={seg.color}
                          opacity={isHovered ? 1 : seg.key === "BENIGN" ? 0.8 : 0.94}
                        />
                      );
                    })}

                    {/* Subtle anomaly marker dot above attack windows */}
                    {alertSum > 0 && (
                      <circle
                        cx={barX + barWidth / 2}
                        cy={Math.max(topPad + 3, currentY - 4)}
                        r={1.7}
                        fill="#e5484d"
                      />
                    )}

                    {(idx === 0 || idx % 8 === 0 || idx === visible.length - 1) && (
                      <text
                        x={barX + barWidth / 2}
                        y={topPad + chartHeight + 14}
                        textAnchor="middle"
                        fill={isHovered ? "#eef1f6" : "#5a6578"}
                        fontSize="8.5"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        #{bucket.tick}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>
        </div>
      )}
    </section>
  );
};
