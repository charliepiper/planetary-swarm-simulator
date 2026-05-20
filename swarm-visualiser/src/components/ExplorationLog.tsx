"use client";
import { useMemo, useRef, useEffect } from "react";
import {
  CircleDot,
  Info,
  Play,
  RadioTower,
  Sparkles,
  XCircle,
  type LucideIcon,
} from "lucide-react";
import type { SimFrame } from "@/lib/types";
import { AGENT_STATUS } from "@/lib/types";
import { useTokens } from "@/lib/ThemeContext";

export interface LogEvent {
  step: number;
  type: "coverage" | "failure" | "science" | "start" | "info";
  message: string;
}

const EVENT_COLOR: Record<LogEvent["type"], string> = {
  coverage: "#2dd4bf",
  failure: "#f87171",
  science: "#fde047",
  start: "rgba(255,255,255,0.35)",
  info: "rgba(255,255,255,0.22)",
};

const EVENT_ICON: Record<LogEvent["type"], LucideIcon> = {
  coverage: CircleDot,
  failure: XCircle,
  science: Sparkles,
  start: Play,
  info: Info,
};

const TYPE_LABEL: Record<number, string> = { 0: "Rover", 1: "Scout", 2: "Relay" };

export function computeEvents(frames: SimFrame[]): LogEvent[] {
  if (frames.length === 0) return [];
  const events: LogEvent[] = [{ step: 0, type: "start", message: "Simulation started" }];
  const milestones = [0.1, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 1.0];
  const hit = new Set<number>();

  for (let i = 1; i < frames.length; i++) {
    const prev = frames[i - 1],
      curr = frames[i];
    for (const t of milestones) {
      if (!hit.has(t) && prev.coverage < t && curr.coverage >= t) {
        hit.add(t);
        events.push({
          step: curr.step,
          type: "coverage",
          message: `${(t * 100).toFixed(0)}% coverage reached`,
        });
      }
    }
    const prevMap = new Map(prev.agents.map((a) => [a.id, a]));
    for (const agent of curr.agents) {
      const pa = prevMap.get(agent.id);
      if (pa && pa.status !== AGENT_STATUS.FAILED && agent.status === AGENT_STATUS.FAILED) {
        events.push({
          step: curr.step,
          type: "failure",
          message: `${TYPE_LABEL[agent.type] ?? "Agent"} #${agent.id} failed`,
        });
      }
    }
  }
  return events;
}

interface Props {
  frames: SimFrame[];
  currentStep: number;
}

export default function ExplorationLog({ frames, currentStep }: Props) {
  const { T2, CARD_BG } = useTokens();
  const events = useMemo(() => computeEvents(frames), [frames]);
  const visible = useMemo(() => events.filter((e) => e.step <= currentStep), [events, currentStep]);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [visible.length]);

  return (
    <div className="flex flex-col h-full overflow-hidden">
      <div
        className="px-3 shrink-0 flex items-center"
        style={{
          height: 28,
          color: T2,
          fontSize: 10,
          fontFamily: "var(--font-geist-sans)",
        }}
      >
        Event Log
        <span className="ml-auto font-mono" style={{ color: T2, opacity: 0.5, letterSpacing: 0 }}>
          {visible.length}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto" style={{ scrollbarWidth: "none" }}>
        <div className="flex flex-col-reverse px-2 py-2 gap-0.5">
          <div ref={bottomRef} />
          {[...visible].reverse().map((evt, i) => {
            const EventIcon = EVENT_ICON[evt.type] ?? RadioTower;
            return (
              <div
                key={`${evt.step}-${evt.message}-${i}`}
                className="flex items-center gap-2 py-0.5 rounded px-1"
                style={{ background: i === 0 ? CARD_BG : "transparent" }}
              >
                <span
                  className="font-mono shrink-0 tabular-nums"
                  style={{ fontSize: 9, color: T2, opacity: 0.6, minWidth: 22 }}
                >
                  {String(evt.step).padStart(3, "0")}
                </span>
                <span
                  className="shrink-0 flex items-center justify-center"
                  style={{ width: 12, height: 12, color: EVENT_COLOR[evt.type] }}
                >
                  <EventIcon size={11} strokeWidth={1.8} aria-hidden="true" />
                </span>
                <span
                  className="font-sans truncate"
                  style={{ fontSize: 11, color: T2, opacity: 0.85 }}
                >
                  {evt.message}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
