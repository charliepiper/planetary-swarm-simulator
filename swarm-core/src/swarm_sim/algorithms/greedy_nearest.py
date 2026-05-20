"""Simple multi-agent greedy baseline.

Rovers go to their nearest known science target, scouts look for useful
frontiers, and relays use the shared communication-gap behaviour.
"""

from __future__ import annotations

import heapq

from ..agents.base import Action, AgentStatus, AgentType
from .base import BasePolicy, PolicyInput, PolicyOutput


class GreedyNearestPolicy(BasePolicy):
    name = "greedy_nearest"

    _SCOUT_REPLAN: int = 10
    _SCOUT_MIN_SEP: int = 5

    def setup(self, terrain_map, agents, rng) -> None:
        self._terrain_map = terrain_map
        self._rover_targets: dict[int, tuple[int, int] | None] = {
            a.id: None for a in agents if a.agent_type == AgentType.ROVER
        }
        self._scout_targets: dict[int, tuple[int, int] | None] = {
            a.id: None for a in agents if a.agent_type == AgentType.SCOUT
        }
        self._path_cache: dict = {}
        self._last_scout_replan: int = -self._SCOUT_REPLAN

    # Main loop
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        # Fold incoming observations into each agent's belief before planning.
        for agent in inp.agents:
            if agent.status == AgentStatus.ACTIVE:
                agent.merge_inbox_observations()
                agent.drain_inbox()  # discard other message types

        if inp.step - self._last_scout_replan >= self._SCOUT_REPLAN:
            self._replan_scouts(inp)
            self._last_scout_replan = inp.step

        output: PolicyOutput = {}
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            if agent.agent_type == AgentType.ROVER:
                output[agent.id] = self._rover_step(agent, inp)
            elif agent.agent_type == AgentType.SCOUT:
                output[agent.id] = self._scout_step(agent, inp)
            else:  # RELAY
                output[agent.id] = self._relay_action(agent, inp, self._terrain_map)

            # broadcast this agent's new observations for peers to merge.
            agent.emit_observations(inp.step)

        return output

    def on_failure(self, event) -> None:
        for fe in event.pending_failure_events:
            for fid in fe.failed_agent_ids:
                self._rover_targets.pop(fid, None)
                self._scout_targets.pop(fid, None)
        self._path_cache.clear()

    # Rover: greedy science collection, then frontier fallback.
    def _rover_step(self, agent, inp) -> Action:
        belief = agent.belief
        cell = inp.terrain_map.cell_at(agent.x, agent.y)

        # Collect science at current cell. The engine also handles this via
        # _execute_analyze, but doing it here lets it immediately push a
        # "collected" observation so teammates stop racing for it.
        if cell.has_science_target and cell.science_value > 0:
            agent.science_collected += cell.science_value
            cell.science_value = 0.0
            obs = belief.mark_collected(agent.x, agent.y, inp.step)
            agent._pending_observations.append(obs)
            self._rover_targets[agent.id] = None
            self._path_cache.clear()

        # Validate current target against the belief (not  the ground truth).
        target = self._rover_targets.get(agent.id)
        if target is not None:
            if not (belief.has_science(*target) and belief.science_value(*target) > 0):
                target = None
                self._rover_targets[agent.id] = None

        if target is None:
            target = self._nearest_believed_science(agent)
            self._rover_targets[agent.id] = target

        if target is None:
            target = self._nearest_believed_frontier(agent, inp.terrain_map, ground=True)

        if target is None:
            return Action.wait()

        return self._step_toward(agent, target[0], target[1], self._terrain_map, self._path_cache)

    def _nearest_believed_science(self, agent) -> tuple[int, int] | None:
        targets = {
            (x, y)
            for x, y, v in agent.belief.science_targets()
            if not (x == agent.x and y == agent.y)
        }
        if not targets:
            return None
        return _dijkstra_nearest(agent.x, agent.y, targets, self._terrain_map, ground=True)

    def _nearest_believed_frontier(
        self, agent, terrain_map, ground: bool
    ) -> tuple[int, int] | None:
        frontiers = agent.belief.frontier_cells(terrain_map, ground=ground)
        if not frontiers:
            return None
        return _dijkstra_nearest(agent.x, agent.y, set(frontiers), terrain_map, ground=ground)

    # Scout: belief-local frontier recon
    def _replan_scouts(self, inp) -> None:
        scouts = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type == AgentType.SCOUT
        ]
        if not scouts:
            return

        assigned_positions: list[tuple[int, int]] = []
        for scout in scouts:
            frontiers = scout.belief.frontier_cells(inp.terrain_map, ground=False)
            if not frontiers:
                self._scout_targets[scout.id] = None
                continue

            # Score each frontier by count of still-unknown passable cells in r=4.
            best: tuple[float, int, int] | None = None
            for fx, fy in frontiers:
                too_close = any(
                    abs(fx - px) + abs(fy - py) < self._SCOUT_MIN_SEP
                    for px, py in assigned_positions
                )
                if too_close:
                    continue
                gain = 0.0
                for dy in range(-4, 5):
                    for dx in range(-4, 5):
                        nx, ny = fx + dx, fy + dy
                        if not inp.terrain_map.in_bounds(nx, ny):
                            continue
                        if scout.belief.is_known(nx, ny):
                            continue
                        if inp.terrain_map.cell_at(nx, ny).is_impassable:
                            continue
                        gain += 1.0
                if best is None or gain > best[0]:
                    best = (gain, fx, fy)

            if best is not None:
                self._scout_targets[scout.id] = (best[1], best[2])
                assigned_positions.append((best[1], best[2]))
            else:
                self._scout_targets[scout.id] = None

    def _scout_step(self, agent, inp) -> Action:
        target = self._scout_targets.get(agent.id)
        belief = agent.belief

        # Invalidate target when it is now known in belief.
        if target is not None and belief.is_known(*target):
            self._scout_targets[agent.id] = None
            target = None

        if target is None:
            target = self._nearest_believed_frontier(agent, inp.terrain_map, ground=False)
            self._scout_targets[agent.id] = target

        if target is None:
            return Action(do_scan=True)

        if agent.x == target[0] and agent.y == target[1]:
            self._scout_targets[agent.id] = None
            return Action(do_scan=True)

        action = self._step_toward(agent, target[0], target[1], self._terrain_map, self._path_cache)
        action.do_scan = True
        return action


# Dijkstra over known-passable terrain
def _dijkstra_nearest(
    sx: int,
    sy: int,
    targets: set[tuple[int, int]],
    terrain_map,
    ground: bool = True,
) -> tuple[int, int] | None:
    dist: dict[tuple[int, int], float] = {(sx, sy): 0.0}
    heap: list[tuple[float, int, int]] = [(0.0, sx, sy)]
    remaining = set(targets)

    while heap and remaining:
        d, cx, cy = heapq.heappop(heap)
        if d > dist.get((cx, cy), float("inf")):
            continue
        if (cx, cy) in remaining:
            return (cx, cy)
        for nb in terrain_map.neighbours(cx, cy):
            if ground and not nb.passable_ground:
                continue
            if not ground and not nb.passable_air:
                continue
            new_d = d + nb.traversal_cost
            if new_d < dist.get((nb.x, nb.y), float("inf")):
                dist[(nb.x, nb.y)] = new_d
                heapq.heappush(heap, (new_d, nb.x, nb.y))

    return None
