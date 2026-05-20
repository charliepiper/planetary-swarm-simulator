"use client";
import { TERRAIN_COLORS_HEX, TERRAIN_LABELS } from "@/lib/terrain";
import { AGENT_TYPE } from "@/lib/types";

const AGENT_SHAPES = [
  { type: AGENT_TYPE.ROVER, label: "Rover", shape: "■", color: "#44ff88" },
  { type: AGENT_TYPE.SCOUT, label: "Scout", shape: "▲", color: "#88aaff" },
  { type: AGENT_TYPE.RELAY, label: "Relay", shape: "●", color: "#ffaa44" },
];

const STATUS_ITEMS = [
  { label: "Active", color: "#44ff88" },
  { label: "Inactive", color: "#ffaa22" },
  { label: "Failed", color: "#ff3333" },
];

export default function Legend() {
  return (
    <div className="flex flex-col gap-3 text-xs" style={{ color: "rgba(255,255,255,0.7)" }}>
      <div>
        <div
          className="mb-1.5 font-medium tracking-wide"
          style={{ color: "rgba(255,255,255,0.35)", fontSize: 10, letterSpacing: "0.1em" }}
        >
          TERRAIN
        </div>
        <div className="grid grid-cols-2 gap-x-4 gap-y-1">
          {TERRAIN_LABELS.map((label, i) => (
            <div key={label} className="flex items-center gap-1.5">
              <span
                className="w-3 h-3 rounded-sm flex-shrink-0"
                style={{ background: TERRAIN_COLORS_HEX[i] }}
              />
              <span style={{ color: "rgba(255,255,255,0.55)", fontSize: 10 }}>{label}</span>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div
          className="mb-1.5 font-medium tracking-wide"
          style={{ color: "rgba(255,255,255,0.35)", fontSize: 10, letterSpacing: "0.1em" }}
        >
          AGENTS
        </div>
        <div className="flex gap-3 flex-wrap">
          {AGENT_SHAPES.map(({ label, shape, color }) => (
            <div key={label} className="flex items-center gap-1">
              <span style={{ color, fontSize: 12 }}>{shape}</span>
              <span style={{ color: "rgba(255,255,255,0.55)", fontSize: 10 }}>{label}</span>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div
          className="mb-1.5 font-medium tracking-wide"
          style={{ color: "rgba(255,255,255,0.35)", fontSize: 10, letterSpacing: "0.1em" }}
        >
          STATUS
        </div>
        <div className="flex gap-3 flex-wrap">
          {STATUS_ITEMS.map(({ label, color }) => (
            <div key={label} className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full flex-shrink-0" style={{ background: color }} />
              <span style={{ color: "rgba(255,255,255,0.55)", fontSize: 10 }}>{label}</span>
            </div>
          ))}
          <div className="flex items-center gap-1">
            <span
              className="w-3 h-1 rounded-full flex-shrink-0"
              style={{ background: "rgba(136,204,255,0.5)" }}
            />
            <span style={{ color: "rgba(255,255,255,0.55)", fontSize: 10 }}>Explored</span>
          </div>
          <div className="flex items-center gap-1">
            <span
              className="w-2 h-2 rounded-full flex-shrink-0"
              style={{ background: "#ffdd44" }}
            />
            <span style={{ color: "rgba(255,255,255,0.55)", fontSize: 10 }}>Science Target</span>
          </div>
        </div>
      </div>
    </div>
  );
}
