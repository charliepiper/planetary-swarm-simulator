"use client";
import { useMemo, useRef } from "react";
import * as THREE from "three";
import { AGENT_TYPE, AGENT_STATUS } from "@/lib/types";
import { terrainHeightAt } from "@/lib/terrain";
import type { AgentFrame, SimFrame, TerrainData } from "@/lib/types";

// when the sim did not export per-edge occlusion.
const COMM_RADIUS: Record<number, number> = {
  [AGENT_TYPE.ROVER]: 8,
  [AGENT_TYPE.SCOUT]: 12,
  [AGENT_TYPE.RELAY]: 20,
};

function hexRgb(h: string): [number, number, number] {
  return [
    parseInt(h.slice(1, 3), 16) / 255,
    parseInt(h.slice(3, 5), 16) / 255,
    parseInt(h.slice(5, 7), 16) / 255,
  ];
}

// Colour per graded occlusion class — 0..4. Strong teal means a clean LoS
// link; red means signal is threading a severely occluded path.
const OCC_COLOR: Record<number, [number, number, number]> = {
  0: hexRgb("#2dd4bf"), // NONE
  1: hexRgb("#a3e635"), // MINOR
  2: hexRgb("#fbbf24"), // SIGNIFICANT
  3: hexRgb("#f97316"), // SEVERE
  4: hexRgb("#ef4444"), // TOTAL (shouldn't ever appear HOPEFULLY — edge wouldn't exist)
};

function strainToRgb(strain: number): [number, number, number] {
  if (strain < 0.5) {
    const t = strain * 2;
    return [
      0x2d / 255 + (0xf5 / 255 - 0x2d / 255) * t,
      0xd4 / 255 + (0x9e / 255 - 0xd4 / 255) * t,
      0xbf / 255 + (0x0b / 255 - 0xbf / 255) * t,
    ];
  }
  const t = (strain - 0.5) * 2;
  return [
    0xf5 / 255 + (0xef / 255 - 0xf5 / 255) * t,
    0x9e / 255 + (0x44 / 255 - 0x9e / 255) * t,
    0x0b / 255 + (0x44 / 255 - 0x0b / 255) * t,
  ];
}

interface Props {
  frame: SimFrame;
  terrain: TerrainData;
}

export default function CommLinksLayer({ frame, terrain }: Props) {
  const lineRef = useRef<THREE.LineSegments>(null!);

  const { geometry } = useMemo(() => {
    const positions: number[] = [];
    const colors: number[] = [];

    // faster id lookup, should avoid nested scans when we have many agents.
    const byId = new Map<number, AgentFrame>();
    for (const a of frame.agents) byId.set(a.id, a);

    const addSegment = (a: AgentFrame, b: AgentFrame, rgb: [number, number, number]) => {
      if (a.status !== AGENT_STATUS.ACTIVE || b.status !== AGENT_STATUS.ACTIVE) return;
      const ay = terrainHeightAt(terrain, a.x, a.y) + 0.25;
      const by = terrainHeightAt(terrain, b.x, b.y) + 0.25;
      positions.push(a.x, ay, a.y, b.x, by, b.y);
      colors.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    };

    if (frame.edges && frame.edges.length > 0) {
      for (let i = 0; i + 2 < frame.edges.length; i += 3) {
        const a = byId.get(frame.edges[i]);
        const b = byId.get(frame.edges[i + 1]);
        if (!a || !b) continue;
        const rgb = OCC_COLOR[frame.edges[i + 2]] ?? OCC_COLOR[0];
        addSegment(a, b, rgb);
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
          const effective = Math.min(COMM_RADIUS[a.type] ?? 8, COMM_RADIUS[b.type] ?? 8);
          if (dist > effective) continue;
          addSegment(a, b, strainToRgb(dist / effective));
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    return { geometry: geo };
  }, [frame, terrain]);

  return (
    <lineSegments ref={lineRef} geometry={geometry} renderOrder={-1}>
      <lineBasicMaterial vertexColors transparent opacity={0.45} depthWrite={false} />
    </lineSegments>
  );
}
