"""Ant-colony style policy guided by scout pheromone beacons.

Scouts mark useful frontier areas with attraction pheromone. All agents leave a
trail pheromone as they move, so rovers tend to prefer cells that look promising
but have not already been heavily used.
"""

from __future__ import annotations

import numpy as np

from ..agents.base import Action, AgentStatus, AgentType, Message, MessageType
from .base import BasePolicy, PolicyInput, PolicyOutput


class ACOPolicy(BasePolicy):
    name = "aco"

    def __init__(
        self,
        alpha: float = 1.5,
        beta: float = 1.5,
        evap_attract: float = 0.12,
        evap_trail: float = 0.03,
        deposit_scout: float = 2.0,
        deposit_rover: float = 0.5,
        scout_replan_interval: int = 8,  # steps between scout retargeting
    ) -> None:
        self._alpha = alpha
        self._beta = beta
        self._evap_attract = evap_attract
        self._evap_trail = evap_trail
        self._deposit_scout = deposit_scout
        self._deposit_rover = deposit_rover
        self._scout_replan_interval = scout_replan_interval

        self._tau_attract: np.ndarray | None = None
        self._tau_trail: np.ndarray | None = None
        self._terrain_map = None

        # per-scout frontier targets
        self._scout_targets: dict[int, tuple[int, int] | None] = {}
        self._last_scout_replan: int = -scout_replan_interval

    # Setup
    def setup(self, terrain_map, agents, rng) -> None:
        self._terrain_map = terrain_map
        h, w = terrain_map.shape

        # both grids initialised with a small uniform value
        self._tau_attract = np.full((h, w), 0.05, dtype=np.float32)
        self._tau_trail = np.full((h, w), 0.05, dtype=np.float32)

        # zero out impassable cells
        from ..terrain.classes import TerrainClass

        tc_grid = terrain_map.terrain_grid()
        mask = tc_grid == int(TerrainClass.IMPASSABLE)
        self._tau_attract[mask] = 0.0
        self._tau_trail[mask] = 0.0

        self._scout_targets = {a.id: None for a in agents if a.agent_type == AgentType.SCOUT}

    # main control loop
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        assert self._tau_attract is not None and self._tau_trail is not None

        # fold incoming observations into each agent's belief.
        self._merge_all_inboxes(inp.agents)

        # 1. Evaporate both grids
        self._tau_attract *= 1.0 - self._evap_attract
        self._tau_trail *= 1.0 - self._evap_trail

        # 2. Scouts: deposit beacons at unexplored cells in sensing range
        for agent in inp.agents:
            if agent.status == AgentStatus.ACTIVE and agent.agent_type == AgentType.SCOUT:
                self._deposit_scout_beacons(agent, inp.terrain_map)

        # 3. Rovers: deposit trail pheromone at current position
        for agent in inp.agents:
            if agent.status == AgentStatus.ACTIVE and agent.agent_type == AgentType.ROVER:
                self._tau_trail[agent.y, agent.x] = min(
                    10.0,
                    self._tau_trail[agent.y, agent.x] + self._deposit_rover,
                )

        # 4. Relays: absorb and re-broadcast pheromone snapshots
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            for msg in agent.drain_inbox():
                if msg.msg_type == MessageType.PHEROMONE_UPDATE:
                    self._merge_pheromone(msg.payload)

        for agent in inp.agents:
            if agent.status == AgentStatus.ACTIVE and agent.agent_type == AgentType.RELAY:
                snapshot = self._local_pheromone_snapshot(agent)
                msg = Message(
                    sender_id=agent.id,
                    msg_type=MessageType.PHEROMONE_UPDATE,
                    payload=snapshot,
                    timestamp=inp.step,
                )
                agent.send(msg)

        # 5. Scout retargeting
        if inp.step - self._last_scout_replan >= self._scout_replan_interval:
            self._replan_scouts(inp)
            self._last_scout_replan = inp.step

        # 6. Decide actions
        output: PolicyOutput = {}
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            if agent.agent_type == AgentType.RELAY:
                output[agent.id] = self._relay_action(agent, inp, self._terrain_map)
            elif agent.agent_type == AgentType.SCOUT:
                output[agent.id] = self._scout_action(agent, inp)
            else:
                output[agent.id] = self._rover_action(agent, inp)

        # Broadcast observations so beliefs propagate through the comm graph.
        self._emit_all_observations(inp.agents, inp.step)
        return output

    # Scout: fly to high-gain frontier, deposit beacons while moving
    def _replan_scouts(self, inp: PolicyInput) -> None:
        """Assign each scout to the frontier with the highest unexplored gain,
        scored against that scout's own belief (not ground truth)."""
        scouts = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type == AgentType.SCOUT
        ]
        if not scouts:
            return

        assigned: list[tuple[int, int]] = []
        for scout in scouts:
            frontiers = scout.belief.frontier_cells(inp.terrain_map, ground=False)
            if not frontiers:
                continue
            best: tuple[int, int, int] | None = None
            for fx, fy in frontiers:
                if any(abs(fx - px) + abs(fy - py) < 6 for px, py in assigned):
                    continue
                gain = 0
                for dy in range(-4, 5):
                    for dx in range(-4, 5):
                        nx, ny = fx + dx, fy + dy
                        if not inp.terrain_map.in_bounds(nx, ny):
                            continue
                        if scout.belief.is_known(nx, ny):
                            continue
                        if inp.terrain_map.cell_at(nx, ny).is_impassable:
                            continue
                        gain += 1
                if best is None or gain > best[0]:
                    best = (gain, fx, fy)
            if best is not None:
                self._scout_targets[scout.id] = (best[1], best[2])
                assigned.append((best[1], best[2]))

    def _deposit_scout_beacons(self, agent, terrain_map) -> None:
        """Deposit attraction pheromone at the fringe of a scout's own knowledge."""
        r = agent.sensing_radius
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = agent.x + dx, agent.y + dy
                if not terrain_map.in_bounds(nx, ny):
                    continue
                cell = terrain_map.cell_at(nx, ny)
                if cell.is_impassable:
                    continue
                if agent.belief is not None and agent.belief.is_known(nx, ny):
                    continue
                self._tau_attract[ny, nx] = min(
                    10.0,
                    self._tau_attract[ny, nx] + self._deposit_scout,
                )

    def _scout_action(self, agent, inp: PolicyInput) -> Action:
        """Move to assigned frontier; scan at every step. Targets are
        validated against the scout's own belief."""
        target = self._scout_targets.get(agent.id)

        if target is not None and agent.belief.is_known(*target):
            self._scout_targets[agent.id] = None
            target = None

        if target is None:
            frontiers = agent.belief.frontier_cells(inp.terrain_map, ground=False)
            if frontiers:
                best = min(
                    frontiers,
                    key=lambda f: abs(f[0] - agent.x) + abs(f[1] - agent.y),
                )
                target = best
                self._scout_targets[agent.id] = target

        if target is None:
            return Action(do_scan=True)

        if agent.x == target[0] and agent.y == target[1]:
            self._scout_targets[agent.id] = None
            return Action(do_scan=True)

        action = self._step_toward(agent, target[0], target[1], self._terrain_map)
        action.do_scan = True
        return action

    # Rover: follow attraction, avoid trail
    def _rover_action(self, agent, inp: PolicyInput) -> Action:
        """
        Probabilistic move: prefer cells with HIGH attraction (scout beacons)
        and LOW trail (not recently visited), then unexplored cells.
        Collect science at current cell before moving.
        """
        # Collect science at current position before deciding on next move
        cell = inp.terrain_map.cell_at(agent.x, agent.y)
        if cell.has_science_target and cell.science_value > 0:
            return Action(do_analyze=True)

        neighbours = self._terrain_map.neighbours(agent.x, agent.y, include_diagonal=False)
        candidates: list[tuple[object, float]] = []

        for nb in neighbours:
            if not nb.passable_ground:
                continue
            attract = float(self._tau_attract[nb.y, nb.x])
            trail = float(self._tau_trail[nb.y, nb.x])
            # "Unexplored" relative to this rover's belief, a teammate
            # could know the cell, but it is still new to us.
            unknown_to_me = agent.belief is None or not agent.belief.is_known(nb.x, nb.y)
            unexplored_bonus = 2.0 if unknown_to_me else 1.0
            # Score: attraction pull / trail repulsion
            score = (
                (attract + 1e-6) ** self._alpha / (trail + 1e-6) ** self._beta * unexplored_bonus
            )
            candidates.append((nb, score))

        if not candidates:
            return Action.wait()

        scores = np.array([s for _, s in candidates], dtype=np.float64)
        scores /= scores.sum()
        chosen = inp.rng.choice([c for c, _ in candidates], p=scores)  # type: ignore[arg-type]
        return Action.move(chosen.x - agent.x, chosen.y - agent.y)

    # Relay: snapshot and merge pheromone
    def _local_pheromone_snapshot(self, agent) -> dict:
        """Package local attract + trail values within relay's comm radius."""
        r = int(agent.comm_radius // 2)  # sample a fraction of comm range
        snapshot: dict = {"attract": {}, "trail": {}}
        w = self._terrain_map.width
        h = self._terrain_map.height
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = agent.x + dx, agent.y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    snapshot["attract"][(nx, ny)] = float(self._tau_attract[ny, nx])
                    snapshot["trail"][(nx, ny)] = float(self._tau_trail[ny, nx])
        return snapshot

    def _merge_pheromone(self, payload: dict) -> None:
        """Max-merge a received pheromone snapshot (prevents inflation)."""
        w = self._terrain_map.width
        h = self._terrain_map.height
        for (nx, ny), v in payload.get("attract", {}).items():
            if 0 <= nx < w and 0 <= ny < h:
                self._tau_attract[ny, nx] = max(self._tau_attract[ny, nx], float(v) * 0.75)
        for (nx, ny), v in payload.get("trail", {}).items():
            if 0 <= nx < w and 0 <= ny < h:
                self._tau_trail[ny, nx] = max(self._tau_trail[ny, nx], float(v) * 0.75)

    # Visualisation accessors
    def get_attract_grid(self) -> np.ndarray | None:
        return self._tau_attract

    def get_trail_grid(self) -> np.ndarray | None:
        return self._tau_trail

    # Old and should be legacy i think single-grid accessor (visualiser compatibility)
    def get_pheromone_grid(self) -> np.ndarray | None:
        if self._tau_attract is None:
            return None
        return self._tau_attract + self._tau_trail
