"use client";
import { useRef, useEffect, useState, useMemo } from "react";
import type { TerrainData, SimFrame } from "@/lib/types";
import { AGENT_TYPE, AGENT_STATUS } from "@/lib/types";

// comm radius per agent type
const COMM_RADIUS_2D: Record<number, number> = { 0: 8, 1: 12, 2: 20 };

// terrain class hex colours
const TERRAIN_HEX = [
  "#C2A16C",
  "#9B7B55",
  "#7A5C3A",
  "#A08060",
  "#6B4E35",
  "#8A6040",
  "#B8906A",
  "#2D1A0E",
];

function hexToRgb(h: string): [number, number, number] {
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
}
const TERRAIN_RGB = TERRAIN_HEX.map(hexToRgb);

const AGENT_FILL = {
  [AGENT_TYPE.ROVER]: [45, 212, 191] as [number, number, number],
  [AGENT_TYPE.SCOUT]: [192, 132, 252] as [number, number, number],
  [AGENT_TYPE.RELAY]: [245, 158, 11] as [number, number, number],
};

// Occlusion class -> link colour
const OCC_HEX: Record<number, [number, number, number]> = {
  0: [0x2d, 0xd4, 0xbf], // NONE        — teal
  1: [0xa3, 0xe6, 0x35], // MINOR       — lime
  2: [0xfb, 0xbf, 0x24], // SIGNIFICANT — amber
  3: [0xf9, 0x73, 0x16], // SEVERE      — orange
  4: [0xef, 0x44, 0x44], // TOTAL       — red
};

/** precompute the step each cell was first explored. called once when data loads. */
export function computeFirstExplored(frames: SimFrame[]): Int32Array {
  if (frames.length === 0) return new Int32Array(0);
  const n = frames[0].explored.length;
  const firstAt = new Int32Array(n).fill(-1);
  for (const frame of frames) {
    for (let i = 0; i < frame.explored.length; i++) {
      if (frame.explored[i] && firstAt[i] === -1) firstAt[i] = frame.step;
    }
  }
  return firstAt;
}

interface Props {
  terrain: TerrainData;
  frame: SimFrame | null;
  firstExplored: Int32Array;
  glowWindow?: number;
}

export default function Map2D({ terrain, frame, firstExplored, glowWindow = 25 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [containerSize, setContainerSize] = useState({ w: 400, h: 260 });

  const { width: W, height: H } = terrain;

  const cs = Math.max(1, Math.floor(Math.min(containerSize.w / W, containerSize.h / H)));
  const cw = W * cs;
  const ch = H * cs;

  // track container resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const e = entries[0];
      if (e) {
        setContainerSize({ w: e.contentRect.width, h: e.contentRect.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const terrainImageData = useMemo(() => {
    const imgData = new ImageData(cw, ch);
    const d = imgData.data;
    const occ = terrain.occlusion;
    const occTint = (c: number): number => {
      return c === 2 ? 0.22 : c === 3 ? 0.42 : c === 4 ? 0.7 : 0;
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const tc = terrain.grid[y]?.[x] ?? 0;
        let [r, g, b] = TERRAIN_RGB[tc] ?? [100, 80, 60];
        if (occ) {
          const a = occTint(occ[y * W + x] ?? 0);
          if (a > 0) {
            r = Math.round(r * (1 - a) + 0xa8 * a);
            g = Math.round(g * (1 - a) + 0x55 * a);
            b = Math.round(b * (1 - a) + 0xf7 * a);
          }
        }
        for (let py = 0; py < cs; py++) {
          for (let px = 0; px < cs; px++) {
            const i = ((y * cs + py) * cw + (x * cs + px)) * 4;
            d[i] = r;
            d[i + 1] = g;
            d[i + 2] = b;
            d[i + 3] = 255;
          }
        }
      }
    }
    return imgData;
  }, [terrain, cs, cw, ch, W, H]);

  // Redraw canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // 1. terrain base
    ctx.putImageData(terrainImageData, 0, 0);

    // 1b. fog of war
    if (frame) {
      ctx.fillStyle = "rgba(4,8,14,0.37)";
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (frame.explored[y * W + x]) continue;
          ctx.fillRect(x * cs, y * cs, cs, cs);
        }
      }
    }

    // 2. explored overlay with recency glow
    if (frame) {
      const currentStep = frame.step;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (!frame.explored[idx]) continue;
          const firstStep = firstExplored[idx] ?? 0;
          const age = currentStep - firstStep;
          const freshness = Math.max(0, 1 - age / glowWindow);
          const alpha = (0.14 + freshness * 0.56).toFixed(3);
          ctx.fillStyle = `rgba(45,212,191,${alpha})`;
          ctx.fillRect(x * cs, y * cs, cs, cs);
        }
      }
    }

    // 3.frontier overlay
    if (frame) {
      ctx.fillStyle = "rgba(251,146,60,0.72)";
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (frame.explored[idx]) continue;
          const frontier =
            (x > 0 && frame.explored[idx - 1]) ||
            (x < W - 1 && frame.explored[idx + 1]) ||
            (y > 0 && frame.explored[(y - 1) * W + x]) ||
            (y < H - 1 && frame.explored[(y + 1) * W + x]);
          if (!frontier) continue;
          ctx.fillRect(x * cs, y * cs, cs, cs);
        }
      }
    }

    if (cs >= 3) {
      ctx.strokeStyle = "rgba(255,255,255,0.05)";
      ctx.lineWidth = 0.5;
      for (let x = 0; x <= W; x += 10) {
        ctx.beginPath();
        ctx.moveTo(x * cs, 0);
        ctx.lineTo(x * cs, ch);
        ctx.stroke();
      }
      for (let y = 0; y <= H; y += 10) {
        ctx.beginPath();
        ctx.moveTo(0, y * cs);
        ctx.lineTo(cw, y * cs);
        ctx.stroke();
      }
    }

    // 4. science targets, coloured by state (undiscovered/flagged/collected)
    for (let i = 0; i < terrain.science_targets.length; i++) {
      const st = terrain.science_targets[i];
      const dotSize = Math.max(1, cs - 1);
      const off = Math.floor((cs - dotSize) / 2);
      const stateFromFrame = frame?.sci_states?.[i];
      const visitedFallback = !!frame?.explored[st.y * W + st.x];
      const state = stateFromFrame !== undefined ? stateFromFrame : visitedFallback ? 2 : 0;
      // undiscovered targets stay hidden under fog — skip entirely.
      if (state === 0) continue;
      ctx.fillStyle =
        state === 1
          ? "rgba(253,224,71,0.95)" // flagged — bright gold
          : "rgba(107,114,128,0.85)"; // collected — muted grey
      ctx.fillRect(st.x * cs + off, st.y * cs + off, dotSize, dotSize);
    }

    // 5. communication links
    if (frame && cs >= 2) {
      ctx.lineWidth = 0.85;
      const byId = new Map<number, (typeof frame.agents)[number]>();
      for (const a of frame.agents) byId.set(a.id, a);

      const drawEdge = (
        ax: number,
        ay: number,
        bx: number,
        by: number,
        rgb: [number, number, number],
      ) => {
        ctx.strokeStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.6)`;
        ctx.beginPath();
        ctx.moveTo((ax + 0.5) * cs, (ay + 0.5) * cs);
        ctx.lineTo((bx + 0.5) * cs, (by + 0.5) * cs);
        ctx.stroke();
      };

      if (frame.edges && frame.edges.length > 0) {
        for (let k = 0; k + 2 < frame.edges.length; k += 3) {
          const a = byId.get(frame.edges[k]);
          const b = byId.get(frame.edges[k + 1]);
          if (!a || !b) continue;
          if (a.status !== AGENT_STATUS.ACTIVE || b.status !== AGENT_STATUS.ACTIVE) continue;
          drawEdge(a.x, a.y, b.x, b.y, OCC_HEX[frame.edges[k + 2]] ?? OCC_HEX[0]);
        }
      } else {
        const active = frame.agents.filter((a) => a.status === AGENT_STATUS.ACTIVE);
        for (let i = 0; i < active.length; i++) {
          for (let j = i + 1; j < active.length; j++) {
            const a = active[i];
            const b = active[j];
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const dist = Math.sqrt(dx * dx + dy * dy);
            const effectiveRange = Math.min(
              COMM_RADIUS_2D[a.type] ?? 8,
              COMM_RADIUS_2D[b.type] ?? 8,
            );
            if (dist > effectiveRange) continue;
            const strain = dist / effectiveRange;
            const bucket = strain < 0.25 ? 0 : strain < 0.5 ? 1 : strain < 0.75 ? 2 : 3;
            drawEdge(a.x, a.y, b.x, b.y, OCC_HEX[bucket]);
          }
        }
      }
    }

    // 6. agents, coloured by type and status. drawn last so they appear on top.
    if (frame) {
      for (const agent of frame.agents) {
        const [r, g, b] = AGENT_FILL[agent.type] ?? [45, 212, 191];
        let alpha = 1;
        if (agent.status === AGENT_STATUS.INACTIVE) alpha = 0.55;
        if (agent.status === AGENT_STATUS.FAILED) alpha = 0.2;
        ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`;

        const agentSize = Math.max(cs, 2);
        const cx2 = agent.x * cs + agentSize / 2;
        const cy2 = agent.y * cs + agentSize / 2;

        if (agent.type === AGENT_TYPE.SCOUT) {
          const radius = Math.max(1, agentSize * 0.7);
          ctx.beginPath();
          ctx.arc(cx2, cy2, radius, 0, Math.PI * 2);
          ctx.fill();
          if (agent.status === AGENT_STATUS.ACTIVE) {
            ctx.strokeStyle = `rgba(${r},${g},${b},0.7)`;
            ctx.lineWidth = Math.max(0.5, cs * 0.4);
            ctx.beginPath();
            ctx.arc(cx2, cy2, radius + Math.max(1, cs * 0.6), 0, Math.PI * 2);
            ctx.stroke();
          }
        } else {
          ctx.fillRect(agent.x * cs, agent.y * cs, agentSize, agentSize);
          if (agent.status === AGENT_STATUS.ACTIVE && cs >= 3) {
            ctx.strokeStyle = `rgba(${r},${g},${b},0.9)`;
            ctx.lineWidth = 0.5;
            ctx.strokeRect(
              agent.x * cs + 0.25,
              agent.y * cs + 0.25,
              agentSize - 0.5,
              agentSize - 0.5,
            );
          }
        }
      }
    }
  }, [frame, terrain, firstExplored, glowWindow, cs, cw, ch, W, H, terrainImageData]);

  return (
    <div
      ref={containerRef}
      style={{
        width: "100%",
        height: "100%",
        display: "flex",
        alignItems: "flex-end",
        justifyContent: "flex-start",
      }}
    >
      <canvas
        ref={canvasRef}
        width={cw}
        height={ch}
        style={{ display: "block", imageRendering: "pixelated" }}
      />
    </div>
  );
}
