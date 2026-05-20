"use client";
import { useMemo } from "react";
import type { ReactNode } from "react";
import {
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import type { SimConfig, SimFrame, SimSummary, TerrainData } from "@/lib/types";
import { AGENT_TYPE, AGENT_STATUS } from "@/lib/types";
import { useTokens } from "@/lib/ThemeContext";

const ALGO_LABELS: Record<string, string> = {
  single_rover: "Single Rover",
  greedy_nearest: "Greedy Nearest",
  aco: "Ant Colony",
  market: "Market Auction",
  ares: "ARES",
  hermes: "HERMES",
};
const TERRAIN_LABELS: Record<string, string> = {
  open_plain: "Open Plain",
  rocky_highland: "Rocky Highland",
  crater_complex: "Crater Complex",
};

const TYPE_LABEL: Record<number, string> = {
  [AGENT_TYPE.ROVER]: "Rover",
  [AGENT_TYPE.SCOUT]: "Scout",
  [AGENT_TYPE.RELAY]: "Relay",
};

interface Props {
  config: SimConfig;
  frame: SimFrame | null;
  frames: SimFrame[];
  currentFrame: number;
  summary: SimSummary;
  terrain: TerrainData;
}

function Divider({ color }: { color: string }) {
  return <div style={{ borderTop: `1px solid ${color}`, margin: "10px 0" }} />;
}

function SectionLabel({
  children,
  color,
  marginBottom = 6,
}: {
  children: ReactNode;
  color: string;
  marginBottom?: number;
}) {
  return (
    <div className="font-sans text-xs" style={{ color, marginBottom }}>
      {children}
    </div>
  );
}

export default function InfoPanel({
  config,
  frame,
  frames,
  currentFrame,
  summary,
  terrain,
}: Props) {
  const { T1, T2, T3, RULE, ACCENT, ACCENT_DIM, TOOLTIP_BG, FAILURE } = useTokens();

  const TYPE_COLOR: Record<number, string> = {
    [AGENT_TYPE.ROVER]: ACCENT,
    [AGENT_TYPE.SCOUT]: "#94a3b8",
    [AGENT_TYPE.RELAY]: "#f59e0b",
  };

  const coverage = frame?.coverage ?? 0;
  const coveragePct = (coverage * 100).toFixed(1);
  const currentStep = frame?.step ?? 0;

  const totalSciTargets = terrain.science_targets.length;
  const currentSciVisited = useMemo(() => {
    if (!frame) return 0;
    if (frame.sci_visited !== undefined) return frame.sci_visited;
    return terrain.science_targets.filter(({ x, y }) => frame.explored[y * terrain.width + x] === 1)
      .length;
  }, [frame, terrain]);

  const chartData = useMemo(
    () =>
      frames.map((f, i) => ({
        step: f.step,
        past: i <= currentFrame ? f.coverage : null,
        future: i >= currentFrame ? f.coverage : null,
      })),
    [frames, currentFrame],
  );

  const counts = frame
    ? Object.values(AGENT_TYPE).map((t) => ({
        type: t,
        active: frame.agents.filter((a) => a.type === t && a.status === AGENT_STATUS.ACTIVE).length,
        total: frame.agents.filter((a) => a.type === t).length,
        failed: frame.agents.filter((a) => a.type === t && a.status === AGENT_STATUS.FAILED).length,
      }))
    : null;

  return (
    <div className="flex flex-col" style={{ color: T1, padding: "14px 14px 10px" }}>
      {/* Mission header */}
      <div style={{ marginBottom: 10 }}>
        <div
          className="font-sans font-semibold"
          style={{ fontSize: 14, color: T1, lineHeight: 1.3 }}
        >
          {ALGO_LABELS[config.algorithm] ?? config.algorithm}
        </div>
        <div className="font-sans" style={{ fontSize: 11, color: T2, marginTop: 2 }}>
          {TERRAIN_LABELS[config.terrain_profile] ?? config.terrain_profile}
          &nbsp;·&nbsp;seed&nbsp;<span className="font-mono">{config.seed}</span>
        </div>
      </div>

      <Divider color={RULE} />

      <SectionLabel color={T2}>Coverage</SectionLabel>
      <div className="flex items-end gap-1" style={{ marginBottom: 6 }}>
        <span
          className="font-mono leading-none"
          style={{ fontSize: 44, color: ACCENT, letterSpacing: "-0.03em" }}
        >
          {coveragePct}
        </span>
        <span className="font-mono" style={{ fontSize: 16, color: ACCENT_DIM, marginBottom: 4 }}>
          %
        </span>
        <span className="font-sans ml-auto" style={{ fontSize: 11, color: T2, marginBottom: 6 }}>
          step&nbsp;
          <span className="font-mono" style={{ color: T1 }}>
            {String(currentStep).padStart(3, "0")}
          </span>
          <span style={{ color: T3 }}>&nbsp;/&nbsp;{config.total_steps}</span>
        </span>
      </div>

      {/* progress bar */}
      <div className="w-full rounded" style={{ height: 2, background: T3, marginBottom: 10 }}>
        <div
          className="h-full rounded"
          style={{ width: `${coveragePct}%`, background: ACCENT, transition: "width 0.2s" }}
        />
      </div>

      {/* coverage chart: colored past, dashed grey future */}
      <ResponsiveContainer width="100%" height={160}>
        <ComposedChart data={chartData} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
          <Line
            type="monotone"
            dataKey="future"
            stroke={T2}
            strokeWidth={1}
            strokeDasharray="3 4"
            dot={false}
            connectNulls={false}
            isAnimationActive={false}
            legendType="none"
          />
          <Area
            type="monotone"
            dataKey="past"
            stroke={ACCENT}
            strokeWidth={1.5}
            fill={ACCENT}
            fillOpacity={0.07}
            dot={false}
            connectNulls={false}
            isAnimationActive={false}
            legendType="none"
          />
          <ReferenceLine x={currentStep} stroke={ACCENT} strokeWidth={1} opacity={0.5} />
          <XAxis
            dataKey="step"
            tick={{ fontSize: 9, fill: T2, fontFamily: "var(--font-geist-mono)" }}
            tickLine={false}
            axisLine={false}
            interval="preserveStartEnd"
          />
          <YAxis
            domain={[0, 1]}
            tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
            tick={{ fontSize: 9, fill: T2, fontFamily: "var(--font-geist-mono)" }}
            tickLine={false}
            axisLine={false}
            width={32}
          />
          <Tooltip
            contentStyle={{
              background: TOOLTIP_BG,
              border: `1px solid ${RULE}`,
              borderRadius: 6,
              fontSize: 11,
              fontFamily: "var(--font-geist-mono)",
            }}
            labelStyle={{ color: T2 }}
            itemStyle={{ color: ACCENT }}
            formatter={(v: number | undefined) => [
              v != null ? `${(v * 100).toFixed(1)}%` : "—",
              "coverage",
            ]}
          />
        </ComposedChart>
      </ResponsiveContainer>

      {/* sci targets visited */}
      {totalSciTargets > 0 && (
        <div
          className="flex items-center justify-between"
          style={{ marginTop: 8, marginBottom: 2 }}
        >
          <div>
            <SectionLabel color={T2} marginBottom={3}>
              Sci. Points Visited
            </SectionLabel>
            <div className="flex items-baseline gap-1">
              <span
                className="font-mono leading-none"
                style={{ fontSize: 28, color: "#fde047", letterSpacing: "-0.02em" }}
              >
                {currentSciVisited}
              </span>
              <span className="font-mono" style={{ fontSize: 12, color: T2 }}>
                /{totalSciTargets}
              </span>
            </div>
          </div>
          <div className="flex flex-col items-end gap-1">
            <span className="font-mono" style={{ fontSize: 13, color: "#fde047" }}>
              {totalSciTargets > 0 ? ((currentSciVisited / totalSciTargets) * 100).toFixed(0) : "0"}
              %
            </span>
            <div className="rounded" style={{ width: 80, height: 3, background: T3 }}>
              <div
                className="h-full rounded"
                style={{
                  width: `${totalSciTargets > 0 ? (currentSciVisited / totalSciTargets) * 100 : 0}%`,
                  background: "#fde047",
                  transition: "width 0.2s",
                }}
              />
            </div>
          </div>
        </div>
      )}

      <Divider color={RULE} />

      <SectionLabel color={T2}>Milestones</SectionLabel>
      <div style={{ marginBottom: 10 }}>
        {[
          { label: "T₈₀ — 80% coverage", value: summary.time_to_80 },
          { label: "T₉₀ — 90% coverage", value: summary.time_to_90 },
          { label: "T₉₅ — 95% coverage", value: summary.time_to_95 },
        ].map(({ label, value }) => (
          <div
            key={label}
            className="flex justify-between items-baseline py-1"
            style={{ borderBottom: `1px solid ${RULE}` }}
          >
            <span className="font-sans" style={{ fontSize: 11, color: T2 }}>
              {label}
            </span>
            <span className="font-mono" style={{ fontSize: 11, color: value >= 0 ? T1 : T3 }}>
              {value >= 0 ? `${value}s` : "—"}
            </span>
          </div>
        ))}
      </div>

      <Divider color={RULE} />

      <SectionLabel color={T2}>Agents</SectionLabel>
      {counts && (
        <div className="flex flex-col" style={{ gap: 7, marginBottom: 10 }}>
          {counts.map(({ type, active, total, failed }) => {
            const pct = total > 0 ? (active / total) * 100 : 0;
            return (
              <div key={type}>
                <div className="flex justify-between items-baseline" style={{ marginBottom: 3 }}>
                  <span className="font-sans" style={{ fontSize: 11, color: T2 }}>
                    {TYPE_LABEL[type]}
                  </span>
                  <span
                    className="font-mono"
                    style={{ fontSize: 11, color: failed > 0 ? FAILURE : T1 }}
                  >
                    {active}
                    {failed > 0 && <span style={{ color: FAILURE }}>&thinsp;−{failed}</span>}
                    <span style={{ color: T3 }}>/{total}</span>
                  </span>
                </div>
                <div className="w-full rounded" style={{ height: 2, background: T3 }}>
                  <div
                    className="h-full rounded"
                    style={{
                      width: `${pct}%`,
                      background: failed > 0 ? FAILURE : TYPE_COLOR[type],
                      transition: "width 0.2s",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}

      <Divider color={RULE} />

      {/* footer */}
      <div className="flex justify-between">
        <div>
          <SectionLabel color={T2} marginBottom={2}>
            Fail rate
          </SectionLabel>
          <div
            className="font-mono text-xs"
            style={{ color: config.failure_rate > 0 ? "#f59e0b" : T1 }}
          >
            {(config.failure_rate * 100).toFixed(0)}%
          </div>
        </div>
        <div className="text-right">
          <SectionLabel color={T2} marginBottom={2}>
            Sci. return
          </SectionLabel>
          <div className="font-mono text-xs" style={{ color: T1 }}>
            {summary.scientific_return.toFixed(2)}
          </div>
        </div>
      </div>
    </div>
  );
}
