"""
Visualisation Data Exporter

Runs a single simulation and exports a self-contained JSON file that the
Next.js visualiser can consume.

Usage:
    # from the swarm-core/ directory:
    python -m experiments.export_viz_data
    python -m experiments.export_viz_data --algorithm aco --terrain rocky_highland --n-agents 25
    python -m experiments.export_viz_data --output ../swarm-visualiser/public/data/latest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swarm_sim.agents.base import AgentStatus, AgentType
from swarm_sim.simulation.simulator import Simulator
from swarm_sim.terrain.classes import TERRAIN_PROPERTIES, TerrainClass

CORE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = CORE_ROOT.parent
DEFAULT_CONFIG = CORE_ROOT / "config" / "default.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "swarm-visualiser" / "public" / "data" / "latest.json"

# height proxy per terrain class (0–1 scale)
_CLASS_HEIGHT: dict[int, float] = {
    TerrainClass.FLAT_REGOLITH: 0.10,
    TerrainClass.ROCKY_FIELD: 0.28,
    TerrainClass.BOULDER_FIELD: 0.42,
    TerrainClass.MODERATE_SLOPE: 0.55,
    TerrainClass.STEEP_SLOPE: 0.78,
    TerrainClass.CRATER_INTERIOR: 0.04,
    TerrainClass.CRATER_RIM: 0.65,
    TerrainClass.IMPASSABLE: 1.00,
}


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export simulation data for visualiser")
    parser.add_argument(
        "--algorithm",
        default="ares",
        choices=["single_rover", "greedy_nearest", "aco", "market", "ares", "hermes"],
    )
    parser.add_argument(
        "--terrain",
        default="open_plain",
        choices=["open_plain", "rocky_highland", "crater_complex"],
        dest="terrain_profile",
    )
    parser.add_argument("--n-agents", type=int, default=20, dest="n_agents")
    parser.add_argument("--failure-rate", type=float, default=0.0, dest="failure_rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=300, dest="max_steps")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--skip-every",
        type=int,
        default=1,
        dest="skip_every",
        help="Record every N steps (1 = every step, 2 = every other, etc.)",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # frame accumulator
    frames: list[dict] = []
    _terrain_snapshot: dict | None = None

    def on_step(step: int, terrain_map, agents, comm_network) -> None:
        nonlocal _terrain_snapshot

        # capture static terrain once
        if _terrain_snapshot is None:
            grid = terrain_map.terrain_grid()  # (H, W) int8
            H, W = grid.shape
            colors_flat: list[list[float]] = []
            heights_flat: list[float] = []
            occlusion_flat: list[int] = []
            for y in range(H):
                for x in range(W):
                    tc = int(grid[y, x])
                    props = TERRAIN_PROPERTIES[TerrainClass(tc)]
                    r, g, b = _hex_to_rgb01(props.display_color)
                    colors_flat.append([round(r, 4), round(g, 4), round(b, 4)])
                    heights_flat.append(_CLASS_HEIGHT.get(tc, 0.1))
                    occlusion_flat.append(int(props.comm_occlusion))

            science_targets: list[dict] = []
            for y in range(H):
                for x in range(W):
                    cell = terrain_map.cell_at(x, y)
                    if cell.has_science_target:
                        science_targets.append(
                            {"x": x, "y": y, "value": round(float(cell.science_value), 3)}
                        )

            _terrain_snapshot = {
                "width": W,
                "height": H,
                "grid": grid.tolist(),
                "heights": heights_flat,
                "colors": colors_flat,
                "occlusion": occlusion_flat,
                "science_targets": science_targets,
            }

        if step % args.skip_every != 0:
            return

        # explored mask as flat list of 0/1
        H, W = terrain_map.height, terrain_map.width
        explored_flat = [
            1 if terrain_map.cell_at(x, y).explored else 0 for y in range(H) for x in range(W)
        ]

        agent_list = [
            {
                "id": a.id,
                "x": a.x,
                "y": a.y,
                "type": int(a.agent_type),
                "status": int(a.status),
                "energy": round(float(a.energy), 2),
                "energy_budget": round(float(a.energy_budget), 2),
            }
            for a in agents
        ]

        # comm edges with real LoS occlusion class,
        # so the vis can colour links by graded radio shadow instead of
        # re-deriving range on the client.
        active_agents = [a for a in agents if a.status == AgentStatus.ACTIVE]
        edges_flat: list[int] = []
        for i in range(len(active_agents)):
            ai = active_agents[i]
            for j in range(i + 1, len(active_agents)):
                aj = active_agents[j]
                dx = ai.x - aj.x
                dy = ai.y - aj.y
                dist = (dx * dx + dy * dy) ** 0.5
                raw_range = min(ai.comm_radius, aj.comm_radius)
                occ = int(terrain_map.comm_occlusion_between(ai.x, ai.y, aj.x, aj.y))
                scale = (1.0, 0.9, 0.65, 0.35, 0.0)[occ]
                if ai.agent_type == AgentType.RELAY or aj.agent_type == AgentType.RELAY:
                    scale = min(1.0, scale + 0.20)
                if dist <= raw_range * scale:
                    edges_flat.extend((ai.id, aj.id, occ))

        # per-step message count and relay buffer depths from the CommNetwork.
        # _step_messages is set at the start of each update() and incremented
        # through direct + relayed routing — safe to read at the callback.
        msgs_step = int(getattr(comm_network, "_step_messages", 0))
        relay_buf: list[list[int]] = [
            [int(rid), len(buf)]
            for rid, buf in getattr(comm_network, "_relay_buffers", {}).items()
            if len(buf) > 0
        ]

        # science state
        sci_states: list[int] = []
        sci_visited = 0
        for st in _terrain_snapshot["science_targets"]:
            cell = terrain_map.cell_at(st["x"], st["y"])
            if cell.science_discovered and cell.science_value <= 0:
                sci_states.append(2)
                sci_visited += 1
            elif cell.science_discovered:
                sci_states.append(1)
            else:
                sci_states.append(0)

        frames.append(
            {
                "step": step,
                "agents": agent_list,
                "explored": explored_flat,
                "edges": edges_flat,
                "msgs_step": msgs_step,
                "relay_buf": relay_buf,
                "sci_states": sci_states,
                "sci_visited": sci_visited,
            }
        )

    print(
        f"Running simulation: {args.algorithm} / {args.terrain_profile} / "
        f"N={args.n_agents} / f={args.failure_rate} / seed={args.seed}"
    )

    sim = Simulator.from_config(args.config)
    result = sim.run(
        algorithm=args.algorithm,
        terrain_profile=args.terrain_profile,
        n_agents=args.n_agents,
        failure_rate=args.failure_rate,
        seed=args.seed,
        max_steps=args.max_steps,
        on_step_callback=on_step,
    )

    # attatch KPI series to frames
    for i, frame in enumerate(frames):
        idx = frame["step"] - 1  # steps start at 1
        if 0 <= idx < len(result.steps):
            frame["coverage"] = round(result.coverage_series[idx], 4)
            frame["comm"] = round(result.comm_series[idx], 4)
            frame["efficiency"] = round(result.efficiency_series[idx], 4)
            frame["active_agents"] = result.active_agents[idx]
        else:
            frame["coverage"] = 0.0
            frame["comm"] = 0.0
            frame["efficiency"] = 0.0
            frame["active_agents"] = args.n_agents

    output = {
        "config": {
            "algorithm": result.algorithm,
            "terrain_profile": result.terrain_profile,
            "n_agents": result.n_agents,
            "failure_rate": result.failure_rate,
            "seed": result.seed,
            "max_steps": result.max_steps,
            "total_steps": len(result.steps),
        },
        "terrain": _terrain_snapshot or {},
        "frames": frames,
        "summary": {
            "final_coverage": round(result.final_coverage, 4),
            "time_to_80": result.time_to_80,
            "time_to_90": result.time_to_90,
            "time_to_95": result.time_to_95,
            "exploration_eff": round(result.exploration_eff, 4),
            "comm_overhead": round(result.comm_overhead, 4),
            "scientific_return": round(result.scientific_return, 4),
            "elapsed_seconds": round(result.elapsed_seconds, 2),
        },
    }

    with open(out_path, "w") as f:
        json.dump(output, f, separators=(",", ":"))

    size_kb = out_path.stat().st_size / 1024
    print(f"Exported {len(frames)} frames → {out_path}  ({size_kb:.1f} KB)")
    print(
        f"Summary: coverage={result.final_coverage:.1%}  "
        f"t80={result.time_to_80}  t90={result.time_to_90}"
    )


if __name__ == "__main__":
    main()
