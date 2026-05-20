r"""
Swarm factory
instantiate a heterogeneous swarm from config parameters.
"""

from __future__ import annotations

import numpy as np

from ..terrain.map import TerrainMap
from .base import BaseAgent
from .relay import RelayNode
from .rover import GroundRover
from .scout import AerialScout


def create_swarm(
    total_agents: int,
    rover_fraction: float,
    scout_fraction: float,
    relay_fraction: float,
    terrain_map: TerrainMap,
    rover_cfg: dict,
    scout_cfg: dict,
    relay_cfg: dict,
    rng: np.random.Generator,
    recharge_steps: int = 50,
) -> list[BaseAgent]:
    """Create agents, place them on valid spawn cells, and attach belief maps."""
    total = rover_fraction + scout_fraction + relay_fraction
    rf = rover_fraction / total
    sf = scout_fraction / total

    n_rovers = round(total_agents * rf)
    n_scouts = round(total_agents * sf)
    n_relays = total_agents - n_rovers - n_scouts

    # avoid starting ground agents in one-cell pockets.
    ground_cells = [
        (c.x, c.y)
        for c in terrain_map.explorable_cells()
        if c.passable_ground and any(nb.passable_ground for nb in terrain_map.neighbours(c.x, c.y))
    ]
    if len(ground_cells) < total_agents:
        raise ValueError(
            f"Not enough passable cells ({len(ground_cells)}) " f"to spawn {total_agents} agents."
        )

    # Pick a random landing-zone centre, then find all passable cells within
    # an expanding radius until we have enough unique positions for all agents.
    center_idx = rng.integers(0, len(ground_cells))
    cx, cy = ground_cells[center_idx]

    radius = 1
    nearby: list[tuple[int, int]] = []
    while len(nearby) < total_agents:
        nearby = [
            (x, y) for (x, y) in ground_cells if abs(x - cx) <= radius and abs(y - cy) <= radius
        ]
        radius += 1

    # sample without replacement from the landing-zone cells.
    chosen = rng.choice(len(nearby), size=total_agents, replace=False)
    spawn_positions = [nearby[i] for i in chosen]

    agents: list[BaseAgent] = []
    pos_idx = 0

    for i in range(n_rovers):
        x, y = spawn_positions[pos_idx]
        pos_idx += 1
        agents.append(
            GroundRover(
                agent_id=len(agents),
                x=x,
                y=y,
                sensing_radius=rover_cfg["sensing_radius"],
                comm_radius=rover_cfg["comm_radius"],
                energy_budget=rover_cfg["energy_budget"],
                energy_per_step=rover_cfg["energy_per_step"],
                recharge_steps=recharge_steps,
                passive_recharge_rate=rover_cfg.get("passive_recharge_rate", 0.0),
                solar_recharge_rate=rover_cfg.get("solar_recharge_rate", 0.0),
                speed=rover_cfg.get("speed", 1),
            )
        )

    for i in range(n_scouts):
        x, y = spawn_positions[pos_idx]
        pos_idx += 1
        agents.append(
            AerialScout(
                agent_id=len(agents),
                x=x,
                y=y,
                sensing_radius=scout_cfg["sensing_radius"],
                comm_radius=scout_cfg["comm_radius"],
                energy_budget=scout_cfg["energy_budget"],
                energy_per_step=scout_cfg["energy_per_step"],
                recharge_steps=recharge_steps,
                passive_recharge_rate=scout_cfg.get("passive_recharge_rate", 0.0),
                solar_recharge_rate=scout_cfg.get("solar_recharge_rate", 0.0),
                speed=scout_cfg.get("speed", 1),
            )
        )

    for i in range(n_relays):
        x, y = spawn_positions[pos_idx]
        pos_idx += 1
        agents.append(
            RelayNode(
                agent_id=len(agents),
                x=x,
                y=y,
                sensing_radius=relay_cfg["sensing_radius"],
                comm_radius=relay_cfg["comm_radius"],
                energy_budget=relay_cfg["energy_budget"],
                energy_per_step=relay_cfg["energy_per_step"],
                recharge_steps=recharge_steps,
                passive_recharge_rate=relay_cfg.get("passive_recharge_rate", 0.0),
                solar_recharge_rate=relay_cfg.get("solar_recharge_rate", 0.0),
                speed=relay_cfg.get("speed", 0),
            )
        )

    # Give every agent a fresh, empty belief map sized to the terrain.
    for a in agents:
        a.attach_belief(terrain_map)

    return agents
