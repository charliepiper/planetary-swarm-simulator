"use client";
import { useState, useCallback, useRef, useMemo, useEffect } from "react";
import dynamic from "next/dynamic";
import PlaybackControls from "./PlaybackControls";
import KPIPanel from "./KPIPanel";
import InfoPanel from "./InfoPanel";
import Map2D, { computeFirstExplored } from "./Map2D";
import { ThemeContext } from "@/lib/ThemeContext";
import { getTokens, type Theme } from "@/lib/tokens";
import type { SimulationData, SimFrame } from "@/lib/types";
import ExplorationLog from "./ExplorationLog";

const Scene = dynamic(() => import("./Scene"), { ssr: false });

// Resize handle
function ResizeHandle({
  direction,
  accent,
  handle,
  onMouseDown,
}: {
  direction: "col" | "row";
  accent: string;
  handle: string;
  onMouseDown: (e: React.MouseEvent) => void;
}) {
  const [hovered, setHovered] = useState(false);
  const isCol = direction === "col";
  return (
    <div
      style={{
        width: isCol ? 6 : "100%",
        height: isCol ? "100%" : 6,
        flexShrink: 0,
        cursor: isCol ? "col-resize" : "row-resize",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 20,
        pointerEvents: "auto",
        userSelect: "none",
      }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onMouseDown={onMouseDown}
    >
      <div
        style={{
          width: isCol ? (hovered ? 2 : 1) : "100%",
          height: isCol ? "100%" : hovered ? 2 : 1,
          background: hovered ? accent : handle,
          transition: "all 0.15s ease",
          borderRadius: 1,
        }}
      />
    </div>
  );
}

// Rotate view icon
function RotateIcon() {
  return (
    <svg
      width="11"
      height="11"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M13.7 6A6 6 0 1 0 12 11.6" />
      <polyline points="14,3 14,7 10,7" />
    </svg>
  );
}

// Controls hint tooltip — bottom-right of centre area
function ControlsHint({
  gs,
  BORDER,
  T2,
  ACCENT,
  shiftHeld,
}: {
  gs: React.CSSProperties;
  BORDER: string;
  T2: string;
  ACCENT: string;
  shiftHeld: boolean;
}) {
  const [open, setOpen] = useState(false);

  const rows: { icon: string; key: string; action: string; highlight?: boolean }[] = [
    { icon: "⊙", key: "Drag", action: "Pan around", highlight: !shiftHeld },
    { icon: "↻", key: "⇧ + Drag", action: "Rotate view", highlight: shiftHeld },
    { icon: "⊕", key: "Scroll", action: "Zoom in / out" },
    { icon: "↻", key: "Right-drag", action: "Rotate view" },
  ];

  return (
    <div className="absolute bottom-3 right-3" style={{ pointerEvents: "auto" }}>
      {/* Expanded tooltip */}
      {open && (
        <div
          className="absolute bottom-9 right-0 rounded-xl overflow-hidden"
          style={{ ...gs, border: `1px solid ${BORDER}`, minWidth: 210 }}
        >
          <div className="px-3 py-2" style={{ borderBottom: `1px solid ${BORDER}` }}>
            <span
              className="font-sans text-xs"
              style={{ color: T2, letterSpacing: "0.12em", fontSize: 10 }}
            >
              Scene Controls
            </span>
          </div>
          <div className="flex flex-col gap-0 py-1">
            {rows.map((r) => (
              <div
                key={r.key}
                className="flex items-center gap-3 px-3 py-1.5 rounded"
                style={{ background: r.highlight ? `${ACCENT}10` : "transparent" }}
              >
                <span
                  style={{
                    fontSize: 13,
                    color: r.highlight ? ACCENT : T2,
                    opacity: 0.7,
                    minWidth: 14,
                  }}
                >
                  {r.icon}
                </span>
                <kbd
                  className="font-mono rounded px-1.5 py-0.5"
                  style={{
                    fontSize: 10,
                    background: r.highlight ? `${ACCENT}18` : "rgba(255,255,255,0.06)",
                    color: r.highlight ? ACCENT : T2,
                    border: `1px solid ${r.highlight ? ACCENT + "40" : "rgba(255,255,255,0.1)"}`,
                  }}
                >
                  {r.key}
                </kbd>
                <span
                  className="font-sans"
                  style={{ fontSize: 11, color: r.highlight ? ACCENT : T2 }}
                >
                  {r.action}
                </span>
              </div>
            ))}
          </div>
          <div className="px-3 py-2" style={{ borderTop: `1px solid ${BORDER}` }}>
            <span className="font-sans" style={{ fontSize: 10, color: T2, opacity: 0.6 }}>
              Hold{" "}
              <kbd
                className="font-mono px-1 py-0.5 rounded"
                style={{
                  background: "rgba(255,255,255,0.06)",
                  border: `1px solid rgba(255,255,255,0.1)`,
                }}
              >
                ⇧ Shift
              </kbd>{" "}
              to switch to rotate
            </span>
          </div>
        </div>
      )}

      {/* Trigger button */}
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1.5 px-2.5 py-1 rounded-full font-sans text-xs"
        style={{
          ...gs,
          border: `1px solid ${open ? ACCENT + "55" : BORDER}`,
          color: open ? ACCENT : T2,
          cursor: "pointer",
          fontSize: 11,
          transition: "border-color 0.15s, color 0.15s",
        }}
        title="Scene controls"
      >
        <svg
          width="11"
          height="11"
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        >
          <circle cx="8" cy="8" r="6.5" />
          <line x1="8" y1="7" x2="8" y2="11.5" />
          <circle cx="8" cy="5" r="0.6" fill="currentColor" />
        </svg>
        Controls
      </button>
    </div>
  );
}

// Empty state shouldnt really be used anymore
function EmptyState({
  onLoad,
  tokens,
}: {
  onLoad: () => void;
  tokens: ReturnType<typeof getTokens>;
}) {
  const { BG, GLASS, BORDER, T1, T2, ACCENT } = tokens;
  return (
    <div
      className="w-screen h-screen flex flex-col items-center justify-center gap-6"
      style={{ background: BG }}
    >
      <div className="flex flex-col items-center gap-1">
        <div className="flex items-center gap-2">
          <div className="w-1.5 h-1.5 rounded" style={{ background: ACCENT }} />
          <span
            className="font-sans text-xs uppercase"
            style={{ color: T2, letterSpacing: "0.2em" }}
          >
            Swarm Sim
          </span>
        </div>
        <div className="font-sans text-2xl font-medium" style={{ color: T1 }}>
          Mission Visualiser
        </div>
      </div>
      <div
        className="flex flex-col items-center gap-4 p-6 rounded-xl"
        style={{
          background: GLASS,
          backdropFilter: "blur(18px)",
          WebkitBackdropFilter: "blur(18px)",
          border: `1px solid ${BORDER}`,
          minWidth: 340,
        }}
      >
        <p className="font-sans text-xs text-center" style={{ color: T2 }}>
          Export a simulation, then load the JSON here.
        </p>
        <div
          className="w-full p-3 rounded-lg font-mono text-xs"
          style={{ background: BG, border: `1px solid ${BORDER}`, color: ACCENT }}
        >
          python -m experiments.export_viz_data
        </div>
        <button
          onClick={onLoad}
          className="w-full py-2 rounded-lg font-sans text-sm font-medium"
          style={{
            background: "rgba(45,212,191,0.1)",
            border: "1px solid rgba(45,212,191,0.3)",
            color: ACCENT,
            cursor: "pointer",
          }}
        >
          Open JSON file
        </button>
        <p className="font-mono text-xs" style={{ color: T2 }}>
          swarm-visualiser/public/data/latest.json
        </p>
      </div>
    </div>
  );
}

function LegendDot({ color, label, t2 }: { color: string; label: string; t2: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="w-2 h-2 rounded-sm" style={{ background: color }} />
      <span className="font-sans text-xs" style={{ color: t2 }}>
        {label}
      </span>
    </div>
  );
}

// Main dashboard component, holds the whole UI together and manages global state like loaded data and theme.
export default function Dashboard({
  initialData,
  onBack,
}: {
  initialData?: SimulationData | null;
  onBack?: () => void;
}) {
  const [data, setData] = useState<SimulationData | null>(initialData ?? null);
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(5);
  const [theme] = useState<Theme>("dark");
  const [shiftHeld, setShiftHeld] = useState(false);
  const [leftWidth, setLeftWidth] = useState(278);
  const [rightWidth, setRightWidth] = useState(264);
  const [bottomHeight, setBottomHeight] = useState(300);
  const fileRef = useRef<HTMLInputElement>(null);

  const tokens = useMemo(() => getTokens(theme), [theme]);
  const { BG, GLASS, BORDER, T1, T2, T3, ACCENT, HANDLE, HANDLE_ACTIVE } = tokens;

  // track Shift key to set rotate mode and its icon
  useEffect(() => {
    const onDown = (e: KeyboardEvent) => {
      if (e.key === "Shift") setShiftHeld(true);
    };
    const onUp = (e: KeyboardEvent) => {
      if (e.key === "Shift") setShiftHeld(false);
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
    };
  }, []);

  const frame: SimFrame | null = data?.frames[currentFrameIdx] ?? null;

  const firstExplored = useMemo(
    () => (data ? computeFirstExplored(data.frames) : new Int32Array(0)),
    [data],
  );

  const handleFrameChange = useCallback(
    (f: number) => {
      setCurrentFrameIdx(f);
      if (f >= (data?.frames.length ?? 0) - 1) setPlaying(false);
    },
    [data],
  );

  const handleFileLoad = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const parsed = JSON.parse(ev.target?.result as string) as SimulationData;
        setData(parsed);
        setCurrentFrameIdx(0);
        setPlaying(false);
      } catch {
        alert("Invalid simulation JSON file");
      }
    };
    reader.readAsText(file);
  }, []);

  const openFilePicker = () => fileRef.current?.click();

  // resizing stuff
  function startLeftResize(e: React.MouseEvent) {
    e.preventDefault();
    const sx = e.clientX,
      sw = leftWidth;
    const mv = (ev: MouseEvent) => setLeftWidth(Math.max(160, Math.min(520, sw + ev.clientX - sx)));
    const up = () => {
      document.removeEventListener("mousemove", mv);
      document.removeEventListener("mouseup", up);
    };
    document.addEventListener("mousemove", mv);
    document.addEventListener("mouseup", up);
  }
  function startRightResize(e: React.MouseEvent) {
    e.preventDefault();
    const sx = e.clientX,
      sw = rightWidth;
    const mv = (ev: MouseEvent) =>
      setRightWidth(Math.max(160, Math.min(520, sw + sx - ev.clientX)));
    const up = () => {
      document.removeEventListener("mousemove", mv);
      document.removeEventListener("mouseup", up);
    };
    document.addEventListener("mousemove", mv);
    document.addEventListener("mouseup", up);
  }
  function startBottomResize(e: React.MouseEvent) {
    e.preventDefault();
    const sy = e.clientY,
      sh = bottomHeight;
    const mv = (ev: MouseEvent) =>
      setBottomHeight(Math.max(180, Math.min(520, sh + sy - ev.clientY)));
    const up = () => {
      document.removeEventListener("mousemove", mv);
      document.removeEventListener("mouseup", up);
    };
    document.addEventListener("mousemove", mv);
    document.addEventListener("mouseup", up);
  }

  const gs = {
    background: GLASS,
    backdropFilter: "blur(18px)",
    WebkitBackdropFilter: "blur(18px)",
  } as React.CSSProperties;

  // compute the pixel size of the terrain canvas, the map area height is the bototm panel -32px
  const mapAreaH = bottomHeight - 32;
  const mapCellSize = Math.max(1, Math.floor(mapAreaH / 100));
  const mapCanvasW = 100 * mapCellSize + 20; // +20 for horizontal padding

  if (!data) {
    return (
      <ThemeContext.Provider value={tokens}>
        <EmptyState onLoad={openFilePicker} tokens={tokens} />
        <input
          ref={fileRef}
          type="file"
          accept=".json"
          className="hidden"
          onChange={handleFileLoad}
        />
      </ThemeContext.Provider>
    );
  }

  return (
    <ThemeContext.Provider value={tokens}>
      <div className="w-screen h-screen overflow-hidden relative" style={{ background: BG }}>
        {/* 3-D  scene fills background */}
        <div className="absolute inset-0 z-0">
          <Scene data={data} frame={frame} />
        </div>

        {/* glass overlay */}
        <div className="absolute inset-0 z-10 flex flex-col" style={{ pointerEvents: "none" }}>
          {/* top bar */}
          <header
            className="shrink-0 flex items-center justify-between px-4"
            style={{
              ...gs,
              height: 44,
              borderBottom: `1px solid ${BORDER}`,
              pointerEvents: "auto",
            }}
          >
            <div className="flex items-center gap-3">
              {onBack && (
                <button
                  onClick={onBack}
                  className="flex items-center gap-1.5 font-sans text-xs"
                  style={{
                    all: "unset",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    color: T2,
                  }}
                  title="Back to launcher"
                >
                  <svg
                    width="11"
                    height="11"
                    viewBox="0 0 16 16"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M13 8H3M7 4l-4 4 4 4" />
                  </svg>
                </button>
              )}
              <div className="flex items-center gap-1.5">
                <div className="w-1.5 h-1.5 rounded" style={{ background: ACCENT }} />
                <span className="font-sans text-xs" style={{ color: T2 }}>
                  Swarm simulator
                </span>
              </div>
              <span style={{ color: BORDER, fontSize: 10 }}>/</span>
              <span className="font-sans text-xs" style={{ color: T1 }}>
                {data.config.algorithm.replace(/_/g, " ")}
              </span>
              <span style={{ color: BORDER, fontSize: 10 }}>/</span>
              <span className="font-sans text-xs" style={{ color: T2 }}>
                {data.config.terrain_profile.replace(/_/g, " ")}
              </span>
            </div>
            <div className="flex items-center gap-3">
              {frame && (
                <span className="font-mono text-xs" style={{ color: T2 }}>
                  step <span style={{ color: T1 }}>{String(frame.step).padStart(3, "0")}</span>
                  &nbsp;·&nbsp;
                  <span style={{ color: ACCENT }}>{(frame.coverage * 100).toFixed(1)}%</span>
                </span>
              )}
              <button
                onClick={openFilePicker}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-md font-sans text-xs"
                style={{
                  border: `1px solid ${BORDER}`,
                  background: "transparent",
                  color: T2,
                  cursor: "pointer",
                }}
              >
                <svg
                  width="10"
                  height="10"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                >
                  <path d="M6 1v7M3 5l3-4 3 4M1 10h10" />
                </svg>
                Load
              </button>
            </div>
          </header>

          {/* middle row */}
          <div className="flex flex-1 min-h-0">
            {/* left panel */}
            <aside
              className="shrink-0 overflow-y-auto"
              style={{
                ...gs,
                width: leftWidth,
                borderRight: `1px solid ${BORDER}`,
                pointerEvents: "auto",
              }}
            >
              <InfoPanel
                config={data.config}
                frame={frame}
                frames={data.frames}
                currentFrame={currentFrameIdx}
                summary={data.summary}
                terrain={data.terrain}
              />
            </aside>

            <ResizeHandle
              direction="col"
              accent={HANDLE_ACTIVE}
              handle={HANDLE}
              onMouseDown={startLeftResize}
            />

            <div className="flex-1 relative">
              {/* coverage badge */}
              {frame && (
                <div
                  className="absolute bottom-3 left-3 font-mono rounded-md px-2 py-1"
                  style={{
                    ...gs,
                    border: `1px solid ${BORDER}`,
                    color: tokens.ACCENT_DIM,
                    pointerEvents: "none",
                    fontSize: 11,
                  }}
                >
                  {(frame.coverage * 100).toFixed(1)}% explored · {frame.active_agents} active
                </div>
              )}

              {/* rotate-mode badge (visible only while shift held) */}
              <div
                className="absolute top-3 left-1/2"
                style={{
                  transform: "translateX(-50%)",
                  pointerEvents: "none",
                  transition: "opacity 0.18s",
                  opacity: shiftHeld ? 1 : 0,
                }}
              >
                <div
                  className="flex items-center gap-1.5 px-3 py-1 rounded-full font-sans"
                  style={{ ...gs, border: `1px solid ${ACCENT}55`, color: ACCENT, fontSize: 11 }}
                >
                  <RotateIcon />
                  Rotate mode
                </div>
              </div>

              <ControlsHint gs={gs} BORDER={BORDER} T2={T2} ACCENT={ACCENT} shiftHeld={shiftHeld} />
            </div>

            <ResizeHandle
              direction="col"
              accent={HANDLE_ACTIVE}
              handle={HANDLE}
              onMouseDown={startRightResize}
            />

            <aside
              className="shrink-0 flex flex-col min-h-0 overflow-hidden"
              style={{
                ...gs,
                width: rightWidth,
                borderLeft: `1px solid ${BORDER}`,
                pointerEvents: "auto",
              }}
            >
              <div className="shrink-0 overflow-y-auto" style={{ maxHeight: "68%" }}>
                <KPIPanel
                  frames={data.frames}
                  currentFrame={currentFrameIdx}
                  summary={data.summary}
                  terrain={data.terrain}
                />
              </div>
              <div
                className="flex-1 min-h-[160px] overflow-hidden"
                style={{ borderTop: `1px solid ${BORDER}` }}
              >
                <ExplorationLog frames={data.frames} currentStep={frame?.step ?? 0} />
              </div>
            </aside>
          </div>

          <ResizeHandle
            direction="row"
            accent={HANDLE_ACTIVE}
            handle={HANDLE}
            onMouseDown={startBottomResize}
          />

          {/* bottom panel */}
          <footer
            className="shrink-0 flex flex-col overflow-hidden"
            style={{
              ...gs,
              height: bottomHeight,
              borderTop: `1px solid ${BORDER}`,
              pointerEvents: "auto",
            }}
          >
            {/* header */}
            <div
              className="flex items-center justify-between px-3 shrink-0"
              style={{ height: 32, borderBottom: `1px solid ${BORDER}` }}
            >
              <div className="flex items-center gap-4">
                <span className="font-sans text-xs " style={{ color: T2 }}>
                  Terrain Map
                </span>
                <span style={{ color: BORDER, fontSize: 10 }}>/</span>
                <span className="font-sans text-xs " style={{ color: T2 }}>
                  Playback
                </span>
              </div>
              <div className="flex items-center gap-3 flex-wrap">
                {[
                  { color: "#02070c", label: "Fog" },
                  { color: ACCENT, label: "Explored" },
                  { color: "#fb923c", label: "Frontier" },
                  { color: "#ef4444", label: "Radio shadow" },
                  { color: "#fde047", label: "Flagged sci." },
                  { color: "#6b7280", label: "Collected sci." },
                  { color: ACCENT, label: "Rover" },
                  { color: "#c084fc", label: "Scout" },
                  { color: "#f59e0b", label: "Relay" },
                ].map((l) => (
                  <LegendDot key={l.label} color={l.color} label={l.label} t2={T2} />
                ))}
                <div className="flex items-center gap-1" style={{ marginLeft: 4 }}>
                  <div
                    style={{
                      width: 22,
                      height: 2,
                      background:
                        "linear-gradient(to right,#2dd4bf,#a3e635,#fbbf24,#f97316,#ef4444)",
                      borderRadius: 1,
                    }}
                  />
                  <span className="font-sans text-xs" style={{ color: T2 }}>
                    LoS (clear→occluded)
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-1 min-h-0 overflow-hidden">
              {/* map canvas */}
              <div
                className="shrink-0 overflow-hidden"
                style={{ width: mapCanvasW, padding: "6px 10px" }}
              >
                <Map2D
                  terrain={data.terrain}
                  frame={frame}
                  firstExplored={firstExplored}
                  glowWindow={25}
                />
              </div>

              {/* stats */}
              <div
                className="flex flex-col shrink-0 px-4 py-3 gap-3 overflow-y-auto"
                style={{ width: 160, borderLeft: `1px solid ${BORDER}` }}
              >
                <div className="font-sans text-xs" style={{ color: T2 }}>
                  Mission Stats
                </div>

                <div style={{ borderTop: `1px solid ${BORDER}` }} />
                <div className="flex flex-col gap-2">
                  {[
                    {
                      label: "Sci. Return",
                      value: data.summary.scientific_return.toFixed(2),
                      color: "#fde047",
                    },
                    { label: "Comm OH", value: data.summary.comm_overhead.toFixed(3), color: T2 },
                    {
                      label: "Wall Time",
                      value: `${data.summary.elapsed_seconds.toFixed(1)}s`,
                      color: T1,
                    },
                    {
                      label: "Fail Rate",
                      value: `${(data.config.failure_rate * 100).toFixed(0)}%`,
                      color: data.config.failure_rate > 0 ? "#f59e0b" : T1,
                    },
                  ].map(({ label, value, color }) => (
                    <div key={label}>
                      <div
                        style={{
                          fontSize: 10,
                          color: T2,
                          marginBottom: 1,
                          fontFamily: "var(--font-geist-sans)",
                        }}
                      >
                        {label}
                      </div>
                      <div className="font-mono" style={{ fontSize: 13, color }}>
                        {value}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* playback and coverage timeline */}
              <div
                className="flex flex-col flex-1 min-w-0 overflow-hidden"
                style={{ borderLeft: `1px solid ${BORDER}` }}
              >
                {/* controls row */}
                <div className="shrink-0 px-4 py-3" style={{ borderBottom: `1px solid ${BORDER}` }}>
                  <div className="flex items-baseline justify-between mb-2">
                    <span className="font-sans text-xs" style={{ color: T2 }}>
                      Playback
                    </span>
                    {frame && (
                      <span className="font-mono text-xs" style={{ color: T1 }}>
                        {String(frame.step).padStart(3, "0")}
                        <span style={{ color: T3 }}>&nbsp;/&nbsp;{data.config.total_steps}</span>
                      </span>
                    )}
                  </div>
                  <PlaybackControls
                    totalFrames={data.frames.length}
                    currentFrame={currentFrameIdx}
                    playing={playing}
                    speed={speed}
                    onFrameChange={handleFrameChange}
                    onPlayPause={() => setPlaying((p) => !p)}
                    onSpeedChange={setSpeed}
                  />
                </div>

                {/* coverage timeline bars */}
                <div className="flex flex-col flex-1 min-h-0 px-4 py-3 gap-1">
                  <span className="font-sans text-xs" style={{ color: T2, marginBottom: 1 }}>
                    Coverage Timeline
                  </span>
                  <div
                    className="flex-1 min-h-0 relative"
                    style={{ cursor: "crosshair" }}
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const x = e.clientX - rect.left;
                      const idx = Math.round((x / rect.width) * (data.frames.length - 1));
                      handleFrameChange(Math.max(0, Math.min(data.frames.length - 1, idx)));
                    }}
                  >
                    <svg
                      width="100%"
                      height="100%"
                      preserveAspectRatio="none"
                      viewBox={`0 0 ${data.frames.length} 100`}
                      style={{ display: "block" }}
                    >
                      {/* Y gridlines at 25%, 50%, 75% */}
                      {[25, 50, 75].map((pct) => (
                        <line
                          key={pct}
                          x1={0}
                          y1={100 - pct}
                          x2={data.frames.length}
                          y2={100 - pct}
                          stroke={BORDER}
                          strokeWidth={0.4}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                      {/* cverage bars */}
                      {data.frames.map((f, i) => {
                        const h = Math.max(1, f.coverage * 100);
                        const isCurrent = i === currentFrameIdx;
                        const isPast = i < currentFrameIdx;
                        return (
                          <rect
                            key={i}
                            x={i + 0.05}
                            y={100 - h}
                            width={0.9}
                            height={h}
                            fill={isCurrent ? ACCENT : isPast ? `${ACCENT}70` : T3}
                          />
                        );
                      })}
                      {/* player head */}
                      <line
                        x1={currentFrameIdx}
                        y1={0}
                        x2={currentFrameIdx}
                        y2={100}
                        stroke={ACCENT}
                        strokeWidth={0.6}
                        vectorEffect="non-scaling-stroke"
                      />
                    </svg>
                    {/* y-axis labels */}
                    <div
                      className="absolute inset-0 pointer-events-none flex flex-col justify-between pb-0"
                      style={{ fontSize: 9, color: T3, fontFamily: "var(--font-geist-mono)" }}
                    >
                      <span>100%</span>
                      <span
                        style={{
                          marginTop: "auto",
                          transform: "translateY(-50%)",
                          position: "absolute",
                          top: "25%",
                        }}
                      >
                        75%
                      </span>
                      <span
                        style={{ position: "absolute", top: "50%", transform: "translateY(-50%)" }}
                      >
                        50%
                      </span>
                      <span
                        style={{ position: "absolute", top: "75%", transform: "translateY(-50%)" }}
                      >
                        25%
                      </span>
                      <span>0%</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </footer>
        </div>

        <input
          ref={fileRef}
          type="file"
          accept=".json"
          className="hidden"
          onChange={handleFileLoad}
        />
      </div>
    </ThemeContext.Provider>
  );
}
