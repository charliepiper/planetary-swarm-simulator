"""Role-aware market policy.

Science tasks are auctioned to rovers, frontier tasks can go to scouts or
rovers, and relays keep using the shared communication-gap behaviour. Auctions
run separately inside each connected component of the communication graph.
"""

from __future__ import annotations

import numpy as np

from ..agents.base import Action, AgentStatus, AgentType, Message, MessageType
from .base import BasePolicy, PolicyInput, PolicyOutput


class MarketBasedPolicy(BasePolicy):
    name = "market"

    def __init__(
        self,
        reauction_interval: int = 25,
        exclusion_radius: int = 6,
    ) -> None:
        self._reauction_interval = reauction_interval
        self._exclusion_radius = exclusion_radius
        self._assignments: dict[int, tuple[int, int] | None] = {}
        # per-agent record of released targets seen via TASK_RELEASE.
        self._released_seen: dict[int, set[tuple[int, int]]] = {}
        self._last_auction: int = -reauction_interval
        self._terrain_map = None

    def setup(self, terrain_map, agents, rng) -> None:
        self._terrain_map = terrain_map
        self._assignments = {a.id: None for a in agents}
        self._released_seen = {a.id: set() for a in agents}

    # Main loop
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        self._merge_all_inboxes(inp.agents)

        # Process TASK_RELEASE messages: drop my assignment if it was
        # released, and remember which positions were released so the
        # next auction in my component knows the slot is free.
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            seen = self._released_seen.setdefault(agent.id, set())
            for msg in agent.drain_inbox():
                if msg.msg_type != MessageType.TASK_RELEASE:
                    continue
                pos_raw = msg.payload.get("pos")
                if not pos_raw:
                    continue
                pos_t = (int(pos_raw[0]), int(pos_raw[1]))
                seen.add(pos_t)
                if self._assignments.get(agent.id) == pos_t and msg.sender_id != agent.id:
                    self._assignments[agent.id] = None

        needs_auction = (
            inp.step - self._last_auction >= self._reauction_interval
            or inp.engine_state.reallocation_triggered
        )
        if needs_auction:
            self._run_auction(inp)
            self._last_auction = inp.step

        output: PolicyOutput = {}
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            if agent.agent_type == AgentType.RELAY:
                output[agent.id] = self._relay_action(agent, inp, self._terrain_map)
            else:
                output[agent.id] = self._execute_assignment(agent, inp)

        self._emit_all_observations(inp.agents, inp.step)
        return output

    def on_failure(self, event) -> None:
        for fe in event.pending_failure_events:
            for fid in fe.failed_agent_ids:
                self._assignments.pop(fid, None)
                self._released_seen.pop(fid, None)

    # Auction per connected component.
    def _run_auction(self, inp: PolicyInput) -> None:
        """Partition the swarm by comm-graph connectivity and run one
        independent auction per component.  Each component sees only its
        own members' beliefs."""
        active_mobile = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type != AgentType.RELAY
        ]

        # Reset all mobile assignments.
        for a in active_mobile:
            self._assignments[a.id] = None

        components = self._partition_components(active_mobile, inp)
        for member_ids in components:
            self._auction_component(member_ids, inp)

    def _partition_components(
        self,
        active_mobile: list,
        inp: PolicyInput,
    ) -> list[set[int]]:
        """Greedy traversal of agent IDs into connected components."""
        unseen = {a.id for a in active_mobile}
        components: list[set[int]] = []
        id_to_agent = {a.id: a for a in active_mobile}
        while unseen:
            seed_id = next(iter(unseen))
            comp = self._connected_component_ids(inp, id_to_agent[seed_id])
            comp_mobile = comp & unseen
            if comp_mobile:
                components.append(comp_mobile)
                unseen -= comp_mobile
            else:
                components.append({seed_id})
                unseen.discard(seed_id)
        return components

    def _auction_component(
        self,
        member_ids: set[int],
        inp: PolicyInput,
    ) -> None:
        """Run one greedy sequential auction for a single LCC.

        Tasks come from the union of beliefs of `member_ids`. Bids come from
        each member's own position, energy, and local belief.
        """
        if not member_ids:
            return

        # aggregate beliefs across the component (LCC-scoped, decentralised).
        known, has_sci, sci_value = self._team_belief_union(inp, member_ids)

        members = [a for a in inp.agents if a.id in member_ids]
        rovers = [a for a in members if a.agent_type == AgentType.ROVER]
        scouts = [a for a in members if a.agent_type == AgentType.SCOUT]

        # --- Build task lists from the component union ---
        # science tasks: any cell the component believes still holds science.
        science_tasks: list[tuple[int, int, float]] = []
        ys, xs = np.where(has_sci & (sci_value > 0))
        for y, x in zip(ys.tolist(), xs.tolist()):
            science_tasks.append((int(x), int(y), float(sci_value[y, x])))

        # frontier tasks: unknown-to-component cells adjacent to known cells,
        # filtered to ground-passable terrain.
        frontier_tasks = self._component_frontiers(known, inp)
        sci_positions = {(x, y) for x, y, _ in science_tasks}
        frontier_tasks = [(x, y) for (x, y) in frontier_tasks if (x, y) not in sci_positions]

        # drop any task the component has heard a TASK_RELEASE for in the
        # current planning window - useful for rapidly-changing science cells.
        released = set()
        for aid in member_ids:
            released |= self._released_seen.get(aid, set())
        # released positions become re-biddable, so we DON'T exclude them;
        # we just clear the per-agent log so it doesn't grow unbounded.
        for aid in member_ids:
            self._released_seen[aid] = set()

        claimed: set[tuple[int, int]] = set()
        assigned_zones: list[tuple[int, int]] = []

        # Phase 1: Science -> rovers
        unassigned_rovers = list(rovers)
        for sx, sy, sval in sorted(science_tasks, key=lambda t: -t[2]):
            if not unassigned_rovers:
                break
            best_rover, best_u = None, -1.0
            for rover in unassigned_rovers:
                u = self._science_utility(rover, sx, sy, sval)
                if u > best_u:
                    best_u = u
                    best_rover = rover
            if best_rover is not None and best_u > 0:
                self._assignments[best_rover.id] = (sx, sy)
                claimed.add((sx, sy))
                assigned_zones.append((sx, sy))
                unassigned_rovers.remove(best_rover)

        # Phase 2: Frontiers -> scouts (priority) + remaining rovers
        exploration_agents = scouts + unassigned_rovers
        for agent in sorted(exploration_agents, key=lambda a: -a.energy):
            if not frontier_tasks:
                break
            best_f, best_u = None, -1.0
            for fx, fy in frontier_tasks:
                if (fx, fy) in claimed:
                    continue
                u = self._frontier_utility(agent, fx, fy, known, inp.terrain_map)
                for zx, zy in assigned_zones:
                    if abs(fx - zx) + abs(fy - zy) < self._exclusion_radius:
                        u *= 0.25
                        break
                if u > best_u:
                    best_u = u
                    best_f = (fx, fy)
            if best_f is not None and best_u > 0:
                self._assignments[agent.id] = best_f
                claimed.add(best_f)
                assigned_zones.append(best_f)

    @staticmethod
    def _component_frontiers(
        known: np.ndarray,
        inp: PolicyInput,
    ) -> list[tuple[int, int]]:
        """Frontier cells from the component's union belief: unknown cells
        adjacent to known cells, ground-passable."""
        h, w = known.shape
        frontiers: list[tuple[int, int]] = []
        for y in range(h):
            for x in range(w):
                if known[y, x]:
                    continue
                cell = inp.terrain_map.cell_at(x, y)
                if not cell.passable_ground:
                    continue
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and known[ny, nx]:
                        frontiers.append((x, y))
                        break
        return frontiers

    # Utility functions
    @staticmethod
    def _science_utility(rover, sx: int, sy: int, sci_val: float) -> float:
        dist = max(np.sqrt((rover.x - sx) ** 2 + (rover.y - sy) ** 2), 1.0)
        energy_ratio = rover.energy / rover.energy_budget
        return (sci_val * 3.0 * energy_ratio) / dist

    def _frontier_utility(
        self,
        agent,
        fx: int,
        fy: int,
        component_known: np.ndarray,
        terrain_map,
    ) -> float:
        """Bid using info gain scored against the component's union belief
        (not against any individual agent and not against ground truth)."""
        info_gain = self._component_info_gain(fx, fy, component_known, terrain_map)
        dist = max(np.sqrt((agent.x - fx) ** 2 + (agent.y - fy) ** 2), 1.0)
        energy_ratio = agent.energy / agent.energy_budget
        speed_bonus = 3.0 if agent.agent_type == AgentType.SCOUT else 1.5
        return (info_gain * speed_bonus * energy_ratio) / dist

    @staticmethod
    def _component_info_gain(
        cx: int,
        cy: int,
        component_known: np.ndarray,
        terrain_map,
    ) -> float:
        """Count unknown-to-component, non-impassable cells within radius 4."""
        r = 4
        h, w = component_known.shape
        count = 0
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if component_known[ny, nx]:
                    continue
                if terrain_map.cell_at(nx, ny).is_impassable:
                    continue
                count += 1
        return float(count)

    # Execution
    def _execute_assignment(self, agent, inp: PolicyInput) -> Action:
        # decentralised return-to-contact for disconnected mobile agents.
        if agent.id in inp.engine_state.disconnected_agent_ids:
            return self._local_return_to_contact(agent, inp, self._terrain_map)

        # opportunistic science pickup: rover knows its own cell directly.
        if agent.agent_type == AgentType.ROVER:
            here = inp.terrain_map.cell_at(agent.x, agent.y)
            if here.has_science_target and here.science_value > 0:
                return Action(do_analyze=True)

        target = self._assignments.get(agent.id)

        if target is None:
            fallback = self._belief_fallback_target(agent, inp)
            if fallback is not None:
                return self._step_toward(agent, fallback[0], fallback[1], self._terrain_map)
            return self._random_move(agent, self._terrain_map, inp.rng)

        tx, ty = target
        if not inp.terrain_map.in_bounds(tx, ty):
            self._assignments[agent.id] = None
            return Action.wait()

        # Belief-side checks: if the cell is collected or fully explored, drop
        # the assignment and broadcast a release.
        if agent.belief is not None and agent.belief.is_known(tx, ty):
            if agent.agent_type == AgentType.ROVER and not agent.belief.has_science(tx, ty):
                # sci already collected (or never present) - release.
                self._assignments[agent.id] = None
                self._release_task(agent, target, inp.step)
                return self._random_move(agent, self._terrain_map, inp.rng)
            if agent.agent_type == AgentType.SCOUT:
                self._assignments[agent.id] = None
                self._release_task(agent, target, inp.step)
                return self._random_move(agent, self._terrain_map, inp.rng)

        # arrived at target.
        if agent.x == tx and agent.y == ty:
            if agent.agent_type == AgentType.ROVER:
                here = inp.terrain_map.cell_at(tx, ty)
                if here.has_science_target and here.science_value > 0:
                    return Action(do_analyze=True)
                self._assignments[agent.id] = None
                self._release_task(agent, target, inp.step)
                return Action.wait()
            if agent.agent_type == AgentType.SCOUT:
                self._assignments[agent.id] = None
                self._broadcast_science_in_belief(agent, inp)
                return Action(do_scan=True)
            self._assignments[agent.id] = None
            return Action.wait()

        action = self._step_toward(agent, tx, ty, self._terrain_map)
        if agent.agent_type == AgentType.SCOUT:
            action.do_scan = True
            self._broadcast_science_in_belief(agent, inp)
        return action

    def _release_task(self, agent, pos: tuple[int, int], step: int) -> None:
        msg = Message(
            sender_id=agent.id,
            msg_type=MessageType.TASK_RELEASE,
            payload={"pos": list(pos)},
            timestamp=step,
        )
        agent.send(msg)

    def _broadcast_science_in_belief(self, agent, inp: PolicyInput) -> None:
        """Scout: emit FRONTIER_REPORT for science targets currently held in
        ITS OWN belief within sensing range - no ground-truth peek."""
        if agent.belief is None:
            return
        r = agent.sensing_radius
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = agent.x + dx, agent.y + dy
                if not inp.terrain_map.in_bounds(nx, ny):
                    continue
                if not agent.belief.is_known(nx, ny):
                    continue
                if not agent.belief.has_science(nx, ny):
                    continue
                sci_val = agent.belief.science_value(nx, ny)
                if sci_val <= 0:
                    continue
                msg = Message(
                    sender_id=agent.id,
                    msg_type=MessageType.FRONTIER_REPORT,
                    payload={"pos": [nx, ny], "science": sci_val},
                    timestamp=inp.step,
                )
                agent.send(msg)
