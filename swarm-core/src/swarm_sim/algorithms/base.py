"""Common interface and helper methods for coordination policies."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..agents.base import Action
from ..engine.constraint import EngineState

if TYPE_CHECKING:
    from ..agents.base import BaseAgent
    from ..comms.network import CommNetwork
    from ..terrain.map import TerrainMap


@dataclass
class PolicyInput:
    """Read-only snapshot fed to the policy each step."""

    step: int
    agents: list["BaseAgent"]
    terrain_map: "TerrainMap"
    comm_network: "CommNetwork"
    engine_state: EngineState
    rng: np.random.Generator


PolicyOutput = dict[int, Action]


class BasePolicy:
    """Base class for all coordination algorithms."""

    name: str = "base"

    def setup(
        self,
        terrain_map: "TerrainMap",
        agents: list["BaseAgent"],
        rng: np.random.Generator,
    ) -> None:
        """Called once before the simulation loop begins."""
        pass

    def compute(self, inp: PolicyInput) -> PolicyOutput:
        """Return next action for every active agent."""
        raise NotImplementedError

    def on_failure(self, event: "EngineState") -> None:
        """Called when the engine delivers a failure-detection event."""
        pass

    # Belief / message housekeeping
    @staticmethod
    def _merge_all_inboxes(agents: list["BaseAgent"]) -> None:
        """Merge received observation messages into each active agent's belief."""
        from ..agents.base import AgentStatus

        for a in agents:
            if a.status == AgentStatus.ACTIVE:
                a.merge_inbox_observations()

    @staticmethod
    def _emit_all_observations(agents: list["BaseAgent"], step: int) -> None:
        """Queue each active agent's new observations for broadcast."""
        from ..agents.base import AgentStatus

        for a in agents:
            if a.status == AgentStatus.ACTIVE:
                a.emit_observations(step)

    # Per-agent belief queries.
    @staticmethod
    def _belief_frontier_cells(
        agent: "BaseAgent", terrain_map: "TerrainMap", ground: bool = True
    ) -> list[tuple[int, int]]:
        """Frontier cells from this agent's current belief."""
        if agent.belief is None:
            return []
        return agent.belief.frontier_cells(terrain_map, ground=ground)

    @staticmethod
    def _belief_known_science(agent: "BaseAgent") -> list[tuple[int, int, float]]:
        """Uncollected science targets currently in this agent's belief."""
        if agent.belief is None:
            return []
        return list(agent.belief.science_targets())

    @staticmethod
    def _belief_info_gain(
        agent: "BaseAgent",
        cx: int,
        cy: int,
        terrain_map: "TerrainMap",
        radius: int = 4,
    ) -> float:
        """Count nearby explorable cells that this agent has not seen yet."""
        if agent.belief is None:
            return 0.0
        count = 0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = cx + dx, cy + dy
                if not terrain_map.in_bounds(nx, ny):
                    continue
                if agent.belief.is_known(nx, ny):
                    continue
                if terrain_map.cell_at(nx, ny).is_impassable:
                    continue
                count += 1
        return float(count)

    @staticmethod
    def _belief_is_known(agent: "BaseAgent", x: int, y: int) -> bool:
        """True if this specific agent has the cell in its belief."""
        if agent.belief is None:
            return False
        return agent.belief.is_known(x, y)

    # Connectivity scoping (used by team-level signals)
    @staticmethod
    def _connected_component_ids(inp: "PolicyInput", anchor: "BaseAgent") -> set[int]:
        """Return active agents reachable from ``anchor`` through the comm graph."""
        from ..agents.base import AgentStatus

        if anchor.status != AgentStatus.ACTIVE:
            return set()
        visited: set[int] = {anchor.id}
        queue: deque["BaseAgent"] = deque([anchor])
        while queue:
            cur = queue.popleft()
            for nb in inp.comm_network.neighbours_of(cur):
                if nb.status != AgentStatus.ACTIVE:
                    continue
                if nb.id in visited:
                    continue
                visited.add(nb.id)
                queue.append(nb)
        return visited

    @staticmethod
    def _team_belief_union(
        inp: "PolicyInput", member_ids: set[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a belief union for the supplied connected component."""
        from ..agents.base import AgentStatus

        h = inp.terrain_map.height
        w = inp.terrain_map.width
        known = np.zeros((h, w), dtype=bool)
        has_sci = np.zeros((h, w), dtype=bool)
        value = np.zeros((h, w), dtype=np.float32)
        last_seen = np.full((h, w), -1, dtype=np.int32)
        for a in inp.agents:
            if a.id not in member_ids:
                continue
            if a.status == AgentStatus.FAILED or a.belief is None:
                continue
            b = a.belief
            k = b._known
            fresher = k & (b._last_seen > last_seen)
            last_seen = np.where(fresher, b._last_seen, last_seen)
            value = np.where(fresher, b._science_value, value)
            has_sci = np.where(fresher, b._has_science, has_sci)
            known |= k
        return known, has_sci, value

    # Local fallback behaviours
    @staticmethod
    def _belief_fallback_target(agent: "BaseAgent", inp: "PolicyInput") -> "tuple[int, int] | None":
        """Pick the nearest known frontier when no better task is available."""
        from ..agents.base import AgentType

        if agent.belief is None:
            return None
        ground = agent.agent_type != AgentType.SCOUT
        frontiers = agent.belief.frontier_cells(inp.terrain_map, ground=ground)
        if not frontiers:
            return None
        return min(
            frontiers,
            key=lambda f: abs(f[0] - agent.x) + abs(f[1] - agent.y),
        )

    @classmethod
    def _local_return_to_contact(
        cls,
        agent: "BaseAgent",
        inp: "PolicyInput",
        terrain_map: "TerrainMap",
    ) -> Action:
        """
        Return-to-contact behaviour for disconnected mobile agents.

        The agent moves toward a nearby active peer if it can see one. If not,
        it falls back to its own nearest frontier and finally waits.
        """
        from ..agents.base import AgentStatus

        if agent.id not in inp.engine_state.disconnected_agent_ids:
            return Action.wait()

        # Drift toward the closest active peer inside short visual range.
        candidates: list[tuple[int, int]] = []
        sense_r = max(1, agent.sensing_radius * 4)
        for peer in inp.agents:
            if peer.id == agent.id:
                continue
            if peer.status != AgentStatus.ACTIVE:
                continue
            dx = peer.x - agent.x
            dy = peer.y - agent.y
            if dx * dx + dy * dy <= sense_r * sense_r:
                candidates.append((peer.x, peer.y))

        if candidates:
            tx, ty = min(
                candidates,
                key=lambda p: abs(p[0] - agent.x) + abs(p[1] - agent.y),
            )
            return cls._step_toward(agent, tx, ty, terrain_map)

        fallback = cls._belief_fallback_target(agent, inp)
        if fallback is not None:
            return cls._step_toward(agent, fallback[0], fallback[1], terrain_map)
        return Action.wait()

    # Shared navigation helpers (available to all subclasses)
    @staticmethod
    def _a_star(
        start_x: int,
        start_y: int,
        goal_x: int,
        goal_y: int,
        terrain_map: "TerrainMap",
        ground_agent: bool = True,
    ) -> list[tuple[int, int]] | None:
        """
        A* path planning with terrain traversal cost as the edge weight.
        Returns ordered list of (x, y) cells from start (exclusive) to goal
        (inclusive), or None if no path exists.
        """
        import heapq

        if start_x == goal_x and start_y == goal_y:
            return []

        def h(x: int, y: int) -> float:
            return abs(x - goal_x) + abs(y - goal_y)  # Manhattan heuristic

        open_set: list[tuple[float, int, int]] = []
        heapq.heappush(open_set, (h(start_x, start_y), start_x, start_y))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {(start_x, start_y): 0.0}

        while open_set:
            _, cx, cy = heapq.heappop(open_set)

            if cx == goal_x and cy == goal_y:
                path: list[tuple[int, int]] = []
                node = (cx, cy)
                while node != (start_x, start_y):
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path

            for nb in terrain_map.neighbours(cx, cy):
                if ground_agent and not nb.passable_ground:
                    continue
                if not ground_agent and not nb.passable_air:
                    continue
                new_g = g_score[(cx, cy)] + nb.traversal_cost
                if new_g < g_score.get((nb.x, nb.y), float("inf")):
                    g_score[(nb.x, nb.y)] = new_g
                    came_from[(nb.x, nb.y)] = (cx, cy)
                    f = new_g + h(nb.x, nb.y)
                    heapq.heappush(open_set, (f, nb.x, nb.y))

        return None  # no path found

    @staticmethod
    def _step_toward(
        agent: "BaseAgent",
        goal_x: int,
        goal_y: int,
        terrain_map: "TerrainMap",
        paths_cache: dict[tuple, list[tuple[int, int]]] | None = None,
    ) -> Action:
        """Return a single-step Action moving the agent toward goal."""
        from ..agents.base import AgentType

        ground = agent.agent_type != AgentType.SCOUT
        key = (agent.x, agent.y, goal_x, goal_y, ground)

        if paths_cache is not None and key in paths_cache:
            path = paths_cache[key]
        else:
            path = BasePolicy._a_star(agent.x, agent.y, goal_x, goal_y, terrain_map, ground)
            if paths_cache is not None and path is not None:
                paths_cache[key] = path

        if not path:
            return Action.wait()

        next_x, next_y = path[0]
        return Action.move(next_x - agent.x, next_y - agent.y)

    @staticmethod
    def _random_move(
        agent: "BaseAgent", terrain_map: "TerrainMap", rng: np.random.Generator
    ) -> Action:
        """Return a random valid move, or wait if none exist."""
        from ..agents.base import AgentType

        candidates = [
            c
            for c in terrain_map.neighbours(agent.x, agent.y)
            if (agent.agent_type == AgentType.SCOUT or c.passable_ground)
        ]
        if not candidates:
            return Action.wait()
        chosen = rng.choice(candidates)  # type: ignore[arg-type]
        return Action.move(chosen.x - agent.x, chosen.y - agent.y)

    # Relay-positioning helpers (decentralised, each relay decides locally)
    @staticmethod
    def _find_relay_target_local(
        relay: "BaseAgent",
        inp: "PolicyInput",
    ) -> tuple[int | None, int | None]:
        """
        Pick a local target for a relay.

        Relays look for nearby active peers that are visible but not connected,
        then move toward the midpoint of that communication gap.
        """
        from ..agents.base import AgentStatus, AgentType

        connected_ids = {nb.id for nb in inp.comm_network.neighbours_of(relay)}
        # Look for peers the relay can see but not talk to.
        scan_r = relay.comm_radius * 2
        gap_peers: list["BaseAgent"] = []
        for peer in inp.agents:
            if peer.id == relay.id:
                continue
            if peer.status != AgentStatus.ACTIVE:
                continue
            if peer.agent_type == AgentType.RELAY:
                continue
            if peer.id in connected_ids:
                continue
            dx = peer.x - relay.x
            dy = peer.y - relay.y
            if dx * dx + dy * dy <= scan_r * scan_r:
                gap_peers.append(peer)

        if not gap_peers:
            # If there is no obvious gap, stretch toward the farthest neighbour.
            connected_peers = [
                nb
                for nb in inp.comm_network.neighbours_of(relay)
                if nb.agent_type != AgentType.RELAY
            ]
            if not connected_peers:
                return None, None
            farthest = max(
                connected_peers,
                key=lambda p: (p.x - relay.x) ** 2 + (p.y - relay.y) ** 2,
            )
            return farthest.x, farthest.y

        nearest_gap = min(
            gap_peers,
            key=lambda p: abs(p.x - relay.x) + abs(p.y - relay.y),
        )

        # Bridging midpoint between this relay and the gap peer; if there
        # is also a connected peer to anchor against, prefer the midpoint
        # of (gap_peer, anchor) so the relay sits between them.
        anchor_pool = [
            nb for nb in inp.comm_network.neighbours_of(relay) if nb.agent_type != AgentType.RELAY
        ]
        if anchor_pool:
            anchor = min(
                anchor_pool,
                key=lambda p: (p.x - nearest_gap.x) ** 2 + (p.y - nearest_gap.y) ** 2,
            )
            gx = (nearest_gap.x + anchor.x) // 2
            gy = (nearest_gap.y + anchor.y) // 2
        else:
            gx = (nearest_gap.x + relay.x) // 2
            gy = (nearest_gap.y + relay.y) // 2

        gx = max(0, min(gx, inp.terrain_map.width - 1))
        gy = max(0, min(gy, inp.terrain_map.height - 1))
        return gx, gy

    @classmethod
    def _relay_action(
        cls,
        relay: "BaseAgent",
        inp: "PolicyInput",
        terrain_map: "TerrainMap",
        paths_cache: dict | None = None,
    ) -> Action:
        """Choose the relay's next local movement action."""
        gx, gy = cls._find_relay_target_local(relay, inp)
        if gx is None or (relay.x == gx and relay.y == gy):
            return Action.wait()
        return cls._step_toward(relay, gx, gy, terrain_map, paths_cache)
