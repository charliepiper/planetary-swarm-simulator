"""Single-rover boustrophedon baseline."""

from __future__ import annotations

from ..agents.base import Action, AgentStatus, AgentType
from .base import BasePolicy, PolicyInput, PolicyOutput


class SingleRoverPolicy(BasePolicy):
    name = "single_rover"

    # Fraction of sensing_radius used as waypoint spacing.
    _SPACING_FRACTION: float = 1.0

    def setup(self, terrain_map, agents, rng) -> None:
        self._terrain_map = terrain_map
        rovers = [a for a in agents if a.agent_type == AgentType.ROVER]
        self._active_id: int | None = rovers[0].id if rovers else None

        sensing_radius = getattr(rovers[0], "sensing_radius", 3) if rovers else 3
        self._waypoints = self._build_boustrophedon(terrain_map, sensing_radius)
        self._wp_index: int = 0
        self._path_cache: dict = {}

    # Boustrophedon waypoint generation
    @staticmethod
    def _build_boustrophedon(terrain_map, sensing_radius: int) -> list[tuple[int, int]]:
        """
        Return an ordered list of (x, y) waypoints in boustrophedon order.

        Rows are spaced ``sensing_radius`` cells apart so the rover's sensor
        disc covers each strip.  Within each row, waypoints are placed every
        ``sensing_radius`` columns.  Impassable cells are skipped; the rover
        uses A* to navigate around obstacles between consecutive waypoints.
        """
        step = max(1, sensing_radius)
        width = terrain_map.width
        height = terrain_map.height
        waypoints: list[tuple[int, int]] = []

        row_idx = 0
        for y in range(0, height, step):
            x_coords = range(0, width, step)
            if row_idx % 2 == 1:
                x_coords = reversed(x_coords)
            for x in x_coords:
                cell = terrain_map.cell_at(x, y)
                if cell.passable_ground:
                    waypoints.append((x, y))
            row_idx += 1

        return waypoints

    # per-step decision
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        # The lone rover still folds its own sensed observations into a belief map.
        self._merge_all_inboxes(inp.agents)

        output: PolicyOutput = {}

        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue

            # all non-active agents wait - single-rover means only one agent works.
            if agent.id != self._active_id:
                output[agent.id] = Action.wait()
                continue

            # opportunistic science collection: if the rover is standing on
            # a science cell, analyse it before progressing along the lawnmower.
            here = inp.terrain_map.cell_at(agent.x, agent.y)
            if here.has_science_target and here.science_value > 0:
                output[agent.id] = Action(do_analyze=True)
                self._path_cache.clear()
                continue

            # Divert to the nearest believed science target before continuing
            # the lawnmower sweep.
            if agent.belief is not None:
                nearest_sci = self._nearest_believed_science(agent, inp.terrain_map)
                if nearest_sci is not None:
                    output[agent.id] = self._step_toward(
                        agent, nearest_sci[0], nearest_sci[1], inp.terrain_map, self._path_cache
                    )
                    continue

            # advance waypoint index when the rover reaches the current target
            while self._wp_index < len(self._waypoints):
                gx, gy = self._waypoints[self._wp_index]
                if agent.x == gx and agent.y == gy:
                    self._wp_index += 1
                    self._path_cache.clear()
                    continue

                # check reachability; skip unreachable waypoints immediately
                path = self._a_star(agent.x, agent.y, gx, gy, inp.terrain_map, ground_agent=True)
                if path is None:
                    self._wp_index += 1
                    self._path_cache.clear()
                    continue

                # valid waypoint, then step toward it
                output[agent.id] = self._step_toward(
                    agent, gx, gy, inp.terrain_map, self._path_cache
                )
                break
            else:
                # all waypoints visited - coverage complete, rover waits
                output[agent.id] = Action.wait()

        self._emit_all_observations(inp.agents, inp.step)
        return output

    # Belief-local nearest-science lookup
    @staticmethod
    def _nearest_believed_science(agent, terrain_map) -> tuple[int, int] | None:
        """Return (x, y) of the nearest known-uncollected science target in
        the agent's belief, reachable over ground terrain. None if the
        belief has no uncollected science or no reachable target."""
        if agent.belief is None:
            return None
        targets = [
            (x, y)
            for x, y, v in agent.belief.science_targets()
            if v > 0 and not (x == agent.x and y == agent.y)
        ]
        if not targets:
            return None

        best: tuple[int, int] | None = None
        best_cost = float("inf")
        for tx, ty in targets:
            cell = terrain_map.cell_at(tx, ty)
            if not cell.passable_ground:
                continue
            # manhattan distance is a cheap filter to keep the A* count low.
            md = abs(tx - agent.x) + abs(ty - agent.y)
            if md >= best_cost:
                continue
            path = BasePolicy._a_star(agent.x, agent.y, tx, ty, terrain_map, ground_agent=True)
            if path is None:
                continue
            if len(path) < best_cost:
                best_cost = len(path)
                best = (tx, ty)
        return best
