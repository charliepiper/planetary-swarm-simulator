"use client";
import { useMemo } from "react";
import type { ReactNode } from "react";
import type { SimFrame, SimSummary, TerrainData } from "@/lib/types";
import { useTokens } from "@/lib/ThemeContext";
import ColumnChart from "./ColumnChart";

interface Props {
  frames: SimFrame[];
  currentFrame: number;
  summary: SimSummary;
  terrain: TerrainData;
}

function DotChart({
  data,
  currentIdx,
  color,
  height = 48,
}: {
  data: number[];
  currentIdx: number;
  color: string;
  height?: number;
}) {
  if (!data.length) return null;
  const MAX = 80;
  let pts = data,
    idx = currentIdx;
  if (data.length > MAX) {
    const step = data.length / MAX;
    pts = Array.from({ length: MAX }, (_, i) => {
      const lo = Math.floor(i * step),
        hi = Math.min(Math.floor((i + 1) * step), data.length);
      let s = 0;
      for (let j = lo; j < hi; j++) s += data[j];
      return s / (hi - lo);
    });
    idx = Math.round((currentIdx / data.length) * MAX);
  }
  const max = Math.max(...pts, 0.001),
    min = Math.min(...pts);
  const range = max - min || 0.001;
  const n = pts.length,
    W = n * 5,
    PAD = 4;
  const avg = pts.slice(0, idx + 1).reduce((s, v) => s + v, 0) / Math.max(idx + 1, 1);
  const avgY = height - PAD - ((avg - min) / range) * (height - PAD * 2);
  return (
    <div style={{ width: "100%", height, overflow: "hidden" }}>
      <svg
        width="100%"
        height="100%"
        viewBox={`0 0 ${W} ${height}`}
        preserveAspectRatio="none"
        style={{ display: "block" }}
      >
        <line
          x1={0}
          y1={avgY}
          x2={W}
          y2={avgY}
          stroke="rgba(255,255,255,0.12)"
          strokeWidth={1}
          strokeDasharray="3 3"
        />
        {pts.map((v, i) => {
          const cx = i * 5 + 2.5;
          const cy = height - PAD - ((v - min) / range) * (height - PAD * 2);
          const isFuture = i > idx;
          return (
            <circle
              key={i}
              cx={cx}
              cy={cy}
              r={isFuture ? 1.5 : 2}
              fill={isFuture ? "rgba(255,255,255,0.1)" : i === idx ? "#fff" : color}
              opacity={isFuture ? 0.6 : 1}
            />
          );
        })}
      </svg>
    </div>
  );
}

function Divider({ color }: { color: string }) {
  return <div style={{ borderTop: `1px solid ${color}`, margin: "10px 0" }} />;
}

function SectionLabel({ children, color }: { children: ReactNode; color: string }) {
  return (
    <div className="font-sans text-xs" style={{ color, marginBottom: 8 }}>
      {children}
    </div>
  );
}

export default function KPIPanel({ frames, currentFrame, summary, terrain }: Props) {
  const { T1, T2, RULE, ACCENT } = useTokens();
  const frame = frames[currentFrame] ?? null;

  const totalSciTargets = terrain.science_targets.length;

  // per-frame science targets visited: use precomputed field if available, otherwise derive from explored grid
  const sciVisitedHistory = useMemo(
    () =>
      frames.map((f) => {
        if (f.sci_visited !== undefined) return f.sci_visited;
        return terrain.science_targets.filter(({ x, y }) => f.explored[y * terrain.width + x] === 1)
          .length;
      }),
    [frames, terrain],
  );

  const activeHistory = useMemo(() => frames.map((f) => f.active_agents), [frames]);
  const effHistory = useMemo(() => frames.map((f) => f.efficiency), [frames]);
  const commHistory = useMemo(() => frames.map((f) => f.comm), [frames]);
  const msgsPerStep = useMemo(
    () =>
      frames.map((f, i) => {
        if (f.msgs_step !== undefined) return f.msgs_step;
        const prev = i > 0 ? frames[i - 1].comm * frames[i - 1].active_agents : 0;
        const curr = f.comm * f.active_agents;
        return Math.max(0, Math.round(curr - prev));
      }),
    [frames],
  );
  const relayQueueNow = useMemo(() => {
    const buf = frame?.relay_buf;
    if (!buf) return 0;
    return buf.reduce((s, [, n]) => s + n, 0);
  }, [frame]);

  const currentSciVisited = sciVisitedHistory[currentFrame] ?? 0;

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
  const neg = (v: number) => (v < 0 ? "—" : `${v}s`);

  return (
    <div className="flex flex-col" style={{ padding: "14px 14px 10px" }}>
      {/* sci Targets Visited */}
      <div className="flex justify-between items-baseline" style={{ marginBottom: 6 }}>
        <SectionLabel color={T2}>Sci. Points Visited</SectionLabel>
        <span className="font-mono" style={{ fontSize: 11, color: "#fde047", marginTop: -8 }}>
          {currentSciVisited}
          <span style={{ color: T2 }}>/{totalSciTargets}</span>
        </span>
      </div>
      <ColumnChart data={sciVisitedHistory} currentIdx={currentFrame} color="#fde047" height={56} />

      <Divider color={RULE} />

      {/* active agents bar chart */}
      <div className="flex justify-between items-baseline" style={{ marginBottom: 6 }}>
        <SectionLabel color={T2}>Active Agents</SectionLabel>
        <span className="font-mono" style={{ fontSize: 12, color: "#f59e0b", marginTop: -8 }}>
          {frame?.active_agents ?? 0}
        </span>
      </div>
      <ColumnChart data={activeHistory} currentIdx={currentFrame} color="#f59e0b" height={56} />

      <Divider color={RULE} />

      {/* eff scatter */}
      <div className="flex justify-between items-baseline" style={{ marginBottom: 6 }}>
        <SectionLabel color={T2}>Efficiency</SectionLabel>
        <span className="font-mono" style={{ fontSize: 11, color: ACCENT, marginTop: -8 }}>
          {(frame?.efficiency ?? 0).toFixed(3)}
        </span>
      </div>
      <DotChart data={effHistory} currentIdx={currentFrame} color={ACCENT} height={48} />

      <Divider color={RULE} />

      {/* comm overhead zoned bars (cumulative msgs/agent) */}
      <div className="flex justify-between items-baseline" style={{ marginBottom: 6 }}>
        <SectionLabel color={T2}>Comm Overhead</SectionLabel>
        <span className="font-mono" style={{ fontSize: 11, color: "#94a3b8", marginTop: -8 }}>
          {(frame?.comm ?? 0).toFixed(3)}
        </span>
      </div>
      <ColumnChart data={commHistory} currentIdx={currentFrame} color="#6366f1" height={44} zoned />

      {/* per step comm  */}
      <div
        className="flex justify-between items-baseline"
        style={{ marginBottom: 6, marginTop: 10 }}
      >
        <SectionLabel color={T2}>Msgs / Step</SectionLabel>
        <span className="font-mono" style={{ fontSize: 11, color: "#a3e635", marginTop: -8 }}>
          {msgsPerStep[currentFrame] ?? 0}
          {relayQueueNow > 0 && (
            <span style={{ color: "#f59e0b", marginLeft: 6 }}>+{relayQueueNow} buf</span>
          )}
        </span>
      </div>
      <ColumnChart data={msgsPerStep} currentIdx={currentFrame} color="#a3e635" height={40} />

      <Divider color={RULE} />

      {/* summary */}
      <SectionLabel color={T2}>Summary</SectionLabel>
      <div>
        {[
          { label: "Final Coverage", value: pct(summary.final_coverage), color: ACCENT },
          { label: "T₈₀", value: neg(summary.time_to_80) },
          { label: "T₉₀", value: neg(summary.time_to_90) },
          { label: "T₉₅", value: neg(summary.time_to_95) },
          { label: "Sci. Return", value: summary.scientific_return.toFixed(2) },
          { label: "Wall Time", value: `${summary.elapsed_seconds.toFixed(1)}s` },
        ].map(({ label, value, color }) => (
          <div
            key={label}
            className="flex justify-between items-baseline py-1"
            style={{ borderBottom: `1px solid ${RULE}` }}
          >
            <span className="font-sans" style={{ fontSize: 11, color: T2 }}>
              {label}
            </span>
            <span className="font-mono" style={{ fontSize: 11, color: color ?? T1 }}>
              {value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
