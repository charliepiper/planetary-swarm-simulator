export const AGENT_TYPE = { ROVER: 0, SCOUT: 1, RELAY: 2 } as const;
export const AGENT_STATUS = { ACTIVE: 0, INACTIVE: 1, FAILED: 2 } as const;

export interface AgentFrame {
  id: number;
  x: number;
  y: number;
  type: 0 | 1 | 2;
  status: 0 | 1 | 2;
  energy: number;
  energy_budget: number;
}

export interface SimFrame {
  step: number;
  coverage: number;
  comm: number;
  efficiency: number;
  active_agents: number;
  sci_visited?: number; // optional: number of science targets visited so far
  agents: AgentFrame[];
  explored: number[]; // flat row-major 0/1, length = width * height
  edges?: number[];
  msgs_step?: number;
  // Relay buffer depths: [[relay_id, queued_msgs], ...] — only non-empty.
  relay_buf?: [number, number][];
  // Science-target state aligned with terrain.science_targets:
  // 0 = undiscovered, 1 = flagged (sensed, value still present), 2 = collected.
  sci_states?: number[];
}

export interface TerrainData {
  width: number;
  height: number;
  grid: number[][]; // [y][x] TerrainClass int 0-7
  heights: number[]; // flat row-major 0-1 heights, length = width * height
  colors: [number, number, number][]; // flat row-major RGB 0-1
  // Flat row-major per-cell comm occlusion class (0..4), static radio-shadow map.
  occlusion?: number[];
  science_targets: { x: number; y: number; value: number }[];
}

export interface SimConfig {
  algorithm: string;
  terrain_profile: string;
  n_agents: number;
  failure_rate: number;
  seed: number;
  max_steps: number;
  total_steps: number;
}

export interface SimSummary {
  final_coverage: number;
  time_to_80: number;
  time_to_90: number;
  time_to_95: number;
  exploration_eff: number;
  comm_overhead: number;
  scientific_return: number;
  elapsed_seconds: number;
}

export interface SimulationData {
  config: SimConfig;
  terrain: TerrainData;
  frames: SimFrame[];
  summary: SimSummary;
}
