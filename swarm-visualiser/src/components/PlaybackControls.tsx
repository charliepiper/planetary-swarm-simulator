"use client";
import { useEffect, useRef } from "react";
import { useTokens } from "@/lib/ThemeContext";

interface Props {
  totalFrames: number;
  currentFrame: number;
  playing: boolean;
  speed: number;
  onFrameChange: (f: number) => void;
  onPlayPause: () => void;
  onSpeedChange: (s: number) => void;
}

export default function PlaybackControls({
  totalFrames,
  currentFrame,
  playing,
  speed,
  onFrameChange,
  onPlayPause,
  onSpeedChange,
}: Props) {
  const { T1, T2, T3, ACCENT } = useTokens();
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (playing) {
      intervalRef.current = setInterval(
        () => {
          onFrameChange(Math.min(currentFrame + 1, totalFrames - 1));
        },
        Math.round(1000 / speed),
      );
    } else {
      if (intervalRef.current) clearInterval(intervalRef.current);
    }
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [playing, currentFrame, speed, totalFrames, onFrameChange]);

  const pct = totalFrames > 1 ? (currentFrame / (totalFrames - 1)) * 100 : 0;

  return (
    <div className="flex items-center gap-4 w-full" style={{ color: T1 }}>
      {/* transport */}
      <div className="flex items-center gap-1">
        <IconBtn
          onClick={() => onFrameChange(Math.max(0, currentFrame - 1))}
          label="Step back"
          T2={T2}
        >
          <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor">
            <rect x="0" y="1" width="2" height="10" />
            <polygon points="11,1 11,11 3,6" />
          </svg>
        </IconBtn>

        <button
          onClick={onPlayPause}
          aria-label={playing ? "Pause" : "Play"}
          className="flex items-center justify-center rounded"
          style={{
            width: 28,
            height: 28,
            background: "rgba(45,212,191,0.12)",
            border: "1px solid rgba(45,212,191,0.3)",
            color: ACCENT,
            cursor: "pointer",
          }}
        >
          {playing ? (
            <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
              <rect x="1" y="1" width="3" height="8" />
              <rect x="6" y="1" width="3" height="8" />
            </svg>
          ) : (
            <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
              <polygon points="1,1 9,5 1,9" />
            </svg>
          )}
        </button>

        <IconBtn
          onClick={() => onFrameChange(Math.min(totalFrames - 1, currentFrame + 1))}
          label="Step forward"
          T2={T2}
        >
          <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor">
            <polygon points="1,1 1,11 9,6" />
            <rect x="10" y="1" width="2" height="10" />
          </svg>
        </IconBtn>
      </div>

      {/* step counter */}
      <div className="font-mono text-xs tabular-nums shrink-0" style={{ color: T2 }}>
        <span style={{ color: T1 }}>{String(currentFrame + 1).padStart(3, "0")}</span>
        <span style={{ color: T2 }}>/{totalFrames}</span>
      </div>

      {/* scrubber */}
      <div className="relative flex-1 h-px" style={{ background: T3 }}>
        <div
          className="absolute left-0 top-0 h-full"
          style={{ width: `${pct}%`, background: ACCENT, transition: "width 0.1s" }}
        />
        <div
          className="absolute top-1/2 -translate-y-1/2 w-2 h-2 rounded"
          style={{ left: `${pct}%`, transform: "translate(-50%,-50%)", background: ACCENT }}
        />
        <input
          type="range"
          min={0}
          max={totalFrames - 1}
          value={currentFrame}
          onChange={(e) => onFrameChange(Number(e.target.value))}
          className="absolute inset-0 w-full opacity-0 cursor-pointer"
          style={{ height: "20px", top: "-10px" }}
        />
      </div>

      {/* speed options */}
      <div className="flex items-center gap-1 shrink-0">
        {[1, 5, 15, 30].map((s) => (
          <button
            key={s}
            onClick={() => onSpeedChange(s)}
            className="font-mono text-xs rounded px-1.5 py-0.5"
            style={{
              background: speed === s ? "rgba(45,212,191,0.12)" : "transparent",
              border: `1px solid ${speed === s ? "rgba(45,212,191,0.35)" : T3}`,
              color: speed === s ? ACCENT : T2,
              cursor: "pointer",
            }}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  );
}

function IconBtn({
  onClick,
  label,
  children,
  T2,
}: {
  onClick: () => void;
  label: string;
  children: React.ReactNode;
  T2: string;
}) {
  return (
    <button
      onClick={onClick}
      aria-label={label}
      className="flex items-center justify-center rounded"
      style={{
        width: 24,
        height: 24,
        background: "transparent",
        border: `1px solid ${T2}`,
        color: T2,
        cursor: "pointer",
        opacity: 0.6,
      }}
    >
      {children}
    </button>
  );
}
