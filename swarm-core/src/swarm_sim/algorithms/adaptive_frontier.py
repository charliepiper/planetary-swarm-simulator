"""Shared frontier-planning code used by ARES and HERMES.

This class is not registered as a standalone algorithm. It handles the common
work of merging observations, choosing local frontier targets, moving along
cached paths, and broadcasting task claims.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..agents.base import (
    Action,
    AgentStatus,
    AgentType,
    Message,
    MessageType,
)
from ..terrain.map import TerrainMap
from .base import BasePolicy, PolicyInput, PolicyOutput

# default utility weights used by the shared frontier scorer.
_W_INFO = 2.0
_W_COST = 1.5
_W_TEAM = 1.0
_W_SCI = 10.0
_W_CROWD = 1.2

_MAX_COST_NORM = 400.0
# Radius around a heard peer target inside which the crowding penalty applies.
# Frontiers farther than this are considered "elsewhere".
_CROWD_RADIUS = 4
# After this many steps a science target may be re-advertised.
# This handles newly-joined peers that did not hear the original broadcast.
_REBROADCAST_INTERVAL = 120
# Per-agent tabu horizon for targets that A* could not reach.  This prevents
# a rover from reselecting the same impossible cell every replan while still
# allowing a later retry after the map/connectivity state has changed.
_BLOCKED_TARGET_TTL = 180
# Limit expensive reachability checks in local fallback mode.
_FALLBACK_REACHABILITY_BUDGET = 48


@dataclass
class _FrontierRecord:
    """Temporary scoring information for one agent."""

    x: int
    y: int
    info_gain: float = 0.0
    science_value: float = 0.0
    is_aerial_only: bool = False


class AdaptiveFrontierPolicy(BasePolicy):
    """Terrain-aware, heterogeneous, fault-tolerant frontier exploration."""

    name = "adaptive_frontier"

    def __init__(
        self,
        replan_interval: int = 15,
        max_crowding: int = 2,
    ) -> None:
        self._replan_interval = replan_interval
        self._max_crowding = max_crowding

        self._assignments: dict[int, tuple[int, int] | None] = {}
        # Heard claims per agent: agent_id -> {peer_id: (tx, ty, step)}.
        self._heard_claims: dict[int, dict[int, tuple[int, int, int]]] = {}
        # Persistent science-target registry per agent.
        # Survives replans so explored-but-uncollected cells stay candidates.
        self._known_science: dict[int, dict[tuple[int, int], float]] = {}

        self._last_replan: int = -replan_interval
        self._path_cache: dict[tuple, list] = {}
        self._terrain_map: TerrainMap | None = None
        # Per-agent path buffer: agent_id -> (assigned_goal, remaining_steps)
        self._agent_paths: dict[int, tuple[tuple[int, int], list[tuple[int, int]]]] = {}

        # Utility weights as instance attributes so subclasses can override.
        self._w_info = _W_INFO
        self._w_cost = _W_COST
        self._w_team = _W_TEAM
        self._w_sci = _W_SCI
        self._w_crowd = _W_CROWD

        # Avoids re-broadcasting the
        # same FRONTIER_REPORT every scan tick.  Positions are re-advertised
        # only after _REBROADCAST_INTERVAL steps, so information still
        # propagates to newly-reachable peers.
        self._reported_science: dict[int, dict[tuple[int, int], int]] = {}
        # Per-agent last TASK_CLAIM target - only re-broadcast when target
        # changes, not every replan.
        self._last_claim: dict[int, tuple[int, int] | None] = {}
        # OBSERVATION emit cadence (overridden by subclasses).  Emits only on
        # steps where (step % cadence == 0) OR when pending > emit_threshold.
        self._obs_emit_cadence: int = 1
        self._obs_emit_threshold: int = 0
        # Per-agent temporary blacklist for unreachable targets.
        self._blocked_targets: dict[int, dict[tuple[int, int], int]] = {}
        # One-tick reservation table used to avoid same-cell path pile-ups.
        self._reserved_next_positions: set[tuple[int, int]] = set()

    # Setup
    def setup(self, terrain_map: TerrainMap, agents, rng) -> None:
        self._terrain_map = terrain_map
        self._assignments = {a.id: None for a in agents}
        self._heard_claims = {a.id: {} for a in agents}
        self._known_science = {a.id: {} for a in agents}
        self._reported_science = {a.id: {} for a in agents}
        self._last_claim = {a.id: None for a in agents}
        self._blocked_targets = {a.id: {} for a in agents}
        self._reserved_next_positions = set()
        self._rng = rng

    # Main loop
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        assert self._terrain_map is not None

        # Fold observations into beliefs using each agent's local view.
        self._merge_all_inboxes(inp.agents)

        # Process FRONTIER_REPORT and TASK_CLAIM inbox messages.
        self._consume_messages(inp)

        # replanning is per-agent - periodic OR triggered by failure event.
        replan = (
            inp.step - self._last_replan >= self._replan_interval
            or inp.engine_state.reallocation_triggered
        )
        if replan:
            self._path_cache.clear()
            self._agent_paths.clear()
            self._replan_per_agent(inp)
            self._last_replan = inp.step

        output: PolicyOutput = {}
        self._reserved_next_positions = set()
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            action = self._execute(agent, inp)
            output[agent.id] = self._deconflict_action(agent, action, inp)

        # broadcast each agent's new observations so they propagate next tick.
        self._emit_observations_throttled(inp.agents, inp.step)

        return output

    def _emit_observations_throttled(self, agents, step: int) -> None:
        """Emit OBSERVATION messages at a reduced cadence to cut bandwidth.

        When `_obs_emit_cadence > 1`, each agent emits only every `cadence`
        steps UNLESS its pending observation queue exceeds
        `_obs_emit_threshold` - a safety valve so a scout that just
        discovered many cells doesn't hold them until the next slot.
        """
        from ..agents.base import AgentStatus

        cadence = max(1, int(self._obs_emit_cadence))
        thresh = int(self._obs_emit_threshold)
        if cadence == 1:
            self._emit_all_observations(agents, step)
            return
        for a in agents:
            if a.status != AgentStatus.ACTIVE:
                continue
            pending = len(getattr(a, "_pending_observations", []))
            if pending == 0:
                continue
            if (step % cadence) == (a.id % cadence) or pending >= thresh:
                a.emit_observations(step)

    def on_failure(self, event) -> None:
        for fe in event.pending_failure_events:
            for fid in fe.failed_agent_ids:
                self._assignments.pop(fid, None)
                self._heard_claims.pop(fid, None)
                self._known_science.pop(fid, None)
                self._reported_science.pop(fid, None)
                self._last_claim.pop(fid, None)
                self._blocked_targets.pop(fid, None)
        self._path_cache.clear()

    # Message processing
    def _consume_messages(self, inp: PolicyInput) -> None:
        """Each agent drains its own inbox and populates ITS OWN heard-claim
        and known-science registries.  Information that did not arrive over
        the comm graph (e.g. messages that were dropped because the agent was
        out of range) is simply not present here."""
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            if agent.id not in self._heard_claims:
                self._heard_claims[agent.id] = {}
            if agent.id not in self._known_science:
                self._known_science[agent.id] = {}

            heard = self._heard_claims[agent.id]
            sci_reg = self._known_science[agent.id]

            for msg in agent.drain_inbox():
                msg_type = msg.msg_type
                payload = msg.payload
                if msg_type == MessageType.RELAY_FORWARD:
                    try:
                        msg_type = MessageType(payload.get("original_type"))
                    except (TypeError, ValueError):
                        continue

                if msg_type == MessageType.FRONTIER_REPORT:
                    pos_raw = payload.get("pos")
                    sci = payload.get("science", 0.0)
                    if pos_raw is None:
                        continue
                    pos_key = (int(pos_raw[0]), int(pos_raw[1]))
                    if sci > 0:
                        sci_reg[pos_key] = float(sci)
                    else:
                        # science=0 -> completion signal: a peer has reached
                        # or collected this target.  Prune so this agent
                        # stops routing toward it.
                        sci_reg.pop(pos_key, None)
                        # also drop any heard TASK_CLAIM on that cell so
                        # the crowding term updates immediately.
                        for pid, (px, py, _) in list(heard.items()):
                            if (px, py) == pos_key:
                                heard.pop(pid, None)
                elif msg_type == MessageType.TASK_CLAIM:
                    pos_raw = payload.get("pos")
                    if pos_raw is not None:
                        heard[msg.sender_id] = (int(pos_raw[0]), int(pos_raw[1]), inp.step)

            # expire stale claims that no longer match (sender dropped target)
            cutoff = inp.step - self._replan_interval * 3
            stale = [pid for pid, (_, _, t) in heard.items() if t < cutoff]
            for pid in stale:
                heard.pop(pid, None)

            # drop science targets the agent now believes have been collected.
            if agent.belief is not None:
                # First import any uncollected targets learned through raw
                # OBSERVATION gossip; relying only on FRONTIER_REPORT leaves
                # rovers blind to science that arrived via the belief layer.
                for x, y, val in agent.belief.science_targets():
                    if val > 0:
                        sci_reg[(x, y)] = float(val)

                stale_sci = [
                    pos
                    for pos in sci_reg
                    if agent.belief.is_known(*pos)
                    and (
                        not agent.belief.has_science(*pos)
                        or agent.belief.science_value(*pos) <= 0.0
                    )
                ]
                for pos in stale_sci:
                    sci_reg.pop(pos, None)

    # Replanning, per-agent local decisions
    def _replan_per_agent(self, inp: PolicyInput) -> None:
        """Each active mobile agent picks its own target from its own belief.

        Order: prioritise the highest-energy agents first so they get first
        pick of high-value targets.  Within a single replan tick this order
        is local to the policy script - peer commitments materialise via
        TASK_CLAIM messages broadcast at the end of this method (visible to
        peers next tick, modelling realistic comms latency).
        """
        active_mobile = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type != AgentType.RELAY
        ]
        # sort by energy so highest-energy agents commit first.
        active_mobile.sort(key=lambda a: -a.energy)

        # Reset committed targets for active mobile agents.
        for a in active_mobile:
            self._assignments[a.id] = None

        # each agent reads from this only for crowding within the same tick;
        # the persistent ``_heard_claims`` reflects cross-tick comm.
        tick_claims: dict[int, tuple[int, int]] = {}

        for agent in active_mobile:
            target = self._best_frontier_for(agent, inp, tick_claims)
            self._assignments[agent.id] = target
            if target is not None:
                tick_claims[agent.id] = target
                self._broadcast_claim(agent, target, inp.step)
                # scouts also publish FRONTIER_REPORT for any newly chosen
                # target so rovers can be re-routed at next tick.
                if agent.agent_type == AgentType.SCOUT:
                    self._emit_frontier_report(agent, target, inp)

    def _best_frontier_for(
        self,
        agent,
        inp: PolicyInput,
        tick_claims: dict[int, tuple[int, int]],
    ) -> tuple[int, int] | None:
        """Per-agent best frontier from this agent's local belief, scored
        with the inherited utility function."""
        if agent.belief is None:
            return None

        # 1) build candidate set from agent's own belief.
        candidates: list[_FrontierRecord] = []
        ground = agent.agent_type != AgentType.SCOUT
        frontier_positions = self._belief_frontier_cells(agent, inp.terrain_map, ground=ground)
        # tag aerial-only frontiers (those bordering impassable terrain).
        for x, y in frontier_positions:
            if self._is_target_blocked(agent.id, (x, y), inp.step):
                continue
            neighbours = inp.terrain_map.neighbours(x, y)
            aerial_only = any(nb.is_impassable for nb in neighbours)
            if aerial_only and agent.agent_type != AgentType.SCOUT:
                continue
            ig = self._compute_info_gain_local(agent, x, y, inp.terrain_map)
            sci_val = agent.belief.science_value(x, y) if agent.belief.has_science(x, y) else 0.0
            candidates.append(
                _FrontierRecord(
                    x=x,
                    y=y,
                    info_gain=ig,
                    science_value=sci_val,
                    is_aerial_only=aerial_only,
                )
            )

        # 2) add explored-but-uncollected science targets the agent has
        #    cached locally (from FRONTIER_REPORT messages or own scans).
        agent_sci_reg = self._known_science.get(agent.id, {})
        for pos, sci_val in list(agent_sci_reg.items()):
            x, y = pos
            if sci_val <= 0:
                continue
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            if not inp.terrain_map.in_bounds(x, y):
                continue
            if any(c.x == x and c.y == y for c in candidates):
                continue
            candidates.append(
                _FrontierRecord(
                    x=x,
                    y=y,
                    info_gain=0.0,
                    science_value=sci_val,
                    is_aerial_only=False,
                )
            )

        # 3) score and pick the best, respecting crowding from heard peers.
        best_pos = None
        best_score = -float("inf")
        peer_claims = list(self._heard_claims.get(agent.id, {}).values())
        peer_claim_positions = [(p[0], p[1]) for p in peer_claims]
        peer_claim_positions += [t for aid, t in tick_claims.items() if aid != agent.id]

        for fr in candidates:
            pos = (fr.x, fr.y)
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            # a discovered science cell should be owned by exactly one rover.
            # Neighbourhood crowding still handles nearby distinct cells.
            if fr.science_value > 0 and pos in peer_claim_positions:
                continue
            if self._is_crowded(fr.x, fr.y, peer_claim_positions):
                continue
            score = self._utility(agent, fr, inp, peer_claims)
            if score > best_score:
                best_score = score
                best_pos = (fr.x, fr.y)
        return best_pos

    def _is_crowded(
        self,
        fx: int,
        fy: int,
        peer_claim_positions: list[tuple[int, int]],
    ) -> bool:
        """True if too many peers are heading to this cell's neighbourhood."""
        nearby = sum(
            1 for px, py in peer_claim_positions if abs(px - fx) + abs(py - fy) <= _CROWD_RADIUS
        )
        return nearby >= self._max_crowding

    # Utility
    def _utility(
        self,
        agent,
        fr: _FrontierRecord,
        inp: PolicyInput,
        peer_claims: list[tuple[int, int, int]],
    ) -> float:
        """Multi-objective utility for an agent considering a frontier.

        Cost is a terrain-weighted Euclidean proxy (cheap during scoring);
        actual movement uses A*.  Team bonus uses heard peer claims.
        """
        dx = abs(agent.x - fr.x)
        dy = abs(agent.y - fr.y)
        euclid = float(np.sqrt(dx * dx + dy * dy))

        mid_x = (agent.x + fr.x) // 2
        mid_y = (agent.y + fr.y) // 2
        if inp.terrain_map.in_bounds(mid_x, mid_y):
            mid_tc = inp.terrain_map.cell_at(mid_x, mid_y).traversal_cost
            if mid_tc == float("inf"):
                return -float("inf")
            terrain_weight = mid_tc
        else:
            terrain_weight = 1.0

        raw_cost = euclid * terrain_weight
        norm_cost = min(raw_cost / _MAX_COST_NORM, 1.0)

        team_bonus = self._team_bonus(agent, fr, peer_claims)
        crowd_count = sum(
            1 for px, py, _ in peer_claims if abs(px - fr.x) + abs(py - fr.y) <= _CROWD_RADIUS
        )

        # scouts cannot analyse, drop science weight from their utility if they have it.
        sci_weight = 0.0 if agent.agent_type == AgentType.SCOUT else self._w_sci

        score = (
            self._w_info * fr.info_gain
            - self._w_cost * norm_cost
            + self._w_team * team_bonus
            + sci_weight * fr.science_value
            - self._w_crowd * crowd_count
        )
        energy_ratio = agent.energy / agent.energy_budget
        return score * (0.5 + 0.5 * energy_ratio)

    def _team_bonus(
        self,
        agent,
        fr: _FrontierRecord,
        peer_claims: list[tuple[int, int, int]],
    ) -> float:
        """Score adjustment based on nearby task claims heard by this agent."""
        co_targeters = [
            pid
            for pid, (px, py, _) in self._heard_claims.get(agent.id, {}).items()
            if abs(px - fr.x) + abs(py - fr.y) <= _CROWD_RADIUS
        ]
        if not co_targeters:
            if agent.agent_type == AgentType.SCOUT:
                return 1.5  # uncontested -> scouts lead
            return 0.0
        # cannot tell agent type from heard messages alone - neutral bonus.
        if agent.agent_type == AgentType.ROVER:
            return 0.5
        return -0.5

    # message broadcasting
    def _broadcast_claim(self, agent, pos: tuple[int, int], step: int) -> None:
        # Dedup: only re-broadcast when the claim changes.  Peers retain the
        # last claim they heard, so repeating it produces no new information.
        prev = self._last_claim.get(agent.id)
        if prev == pos:
            return
        self._last_claim[agent.id] = pos
        msg = Message(
            sender_id=agent.id,
            msg_type=MessageType.TASK_CLAIM,
            payload={"pos": [pos[0], pos[1]]},
            timestamp=step,
        )
        agent.send(msg)

    def _broadcast_science_complete(
        self,
        agent,
        pos: tuple[int, int],
        step: int,
    ) -> None:
        """Emit a FRONTIER_REPORT carrying science=0 as a completion signal.

        Peers receiving this prune `pos` from their `_known_science`
        registry (see `_consume_messages`).  Sent opportunistically when a
        rover analyzes a science cell or arrives at a stale target - the
        one-time cost is offset many times over by peers that no longer
        re-plan paths toward an already-collected target.
        """
        msg = Message(
            sender_id=agent.id,
            msg_type=MessageType.FRONTIER_REPORT,
            payload={
                "pos": [pos[0], pos[1]],
                "quality": 0.0,
                "science": 0.0,
            },
            timestamp=step,
        )
        agent.send(msg)

    def _emit_frontier_report(self, scout, pos: tuple[int, int], inp: PolicyInput) -> None:
        if scout.belief is None:
            return
        sci = (
            scout.belief.science_value(pos[0], pos[1])
            if scout.belief.has_science(pos[0], pos[1])
            else 0.0
        )
        # Dedup: if this scout already reported this target recently, skip.
        if sci > 0 and not self._should_report_science(scout.id, pos, inp.step):
            return
        ig = self._compute_info_gain_local(scout, pos[0], pos[1], inp.terrain_map)
        msg = Message(
            sender_id=scout.id,
            msg_type=MessageType.FRONTIER_REPORT,
            payload={
                "pos": [pos[0], pos[1]],
                "quality": ig,
                "science": sci,
            },
            timestamp=inp.step,
        )
        scout.send(msg)
        if sci > 0:
            self._reported_science.setdefault(scout.id, {})[pos] = inp.step

    def _should_report_science(
        self,
        scout_id: int,
        pos: tuple[int, int],
        step: int,
    ) -> bool:
        """True if this scout has not reported `pos` within the last
        _REBROADCAST_INTERVAL steps."""
        seen = self._reported_science.setdefault(scout_id, {})
        last = seen.get(pos)
        return last is None or (step - last) >= _REBROADCAST_INTERVAL

    # exec
    def _execute(self, agent, inp: PolicyInput) -> Action:
        assert self._terrain_map is not None

        # disconnect agents try to move back toward local contact.
        if (
            agent.id in inp.engine_state.disconnected_agent_ids
            and agent.agent_type != AgentType.RELAY
        ):
            return self._local_return_to_contact(agent, inp, self._terrain_map)

        if agent.agent_type == AgentType.RELAY:
            return self._relay_action(agent, inp, self._terrain_map)

        # opportunistic science pickup - the rover knows its own cell.
        if agent.agent_type == AgentType.ROVER:
            here = inp.terrain_map.cell_at(agent.x, agent.y)
            if here.has_science_target and here.science_value > 0:
                self._agent_paths.pop(agent.id, None)
                # broadcast a completion signal (science=0) so peers prune
                # this target from their _known_science immediately rather
                # than chasing a cell that is about to be collected.  Also
                # scrub our own registry so we don't re-pick it.
                self._broadcast_science_complete(agent, (agent.x, agent.y), inp.step)
                self._known_science.get(agent.id, {}).pop((agent.x, agent.y), None)
                return Action(do_analyze=True)

        target = self._assignments.get(agent.id)

        if target is None:
            target = self._reachable_fallback_target(agent, inp)
            if target is not None:
                return self._step_toward(agent, target[0], target[1], self._terrain_map)
            return self._random_move(agent, self._terrain_map, inp.rng)

        tx, ty = target
        if not inp.terrain_map.in_bounds(tx, ty):
            self._assignments[agent.id] = None
            self._agent_paths.pop(agent.id, None)
            return Action.wait()

        # belief-side check: scout releases if belief says cell is now known.
        if agent.agent_type == AgentType.SCOUT and self._belief_is_known(agent, tx, ty):
            self._assignments[agent.id] = None
            self._agent_paths.pop(agent.id, None)
            return self._random_move(agent, self._terrain_map, inp.rng)

        if agent.x == tx and agent.y == ty:
            self._agent_paths.pop(agent.id, None)
            if agent.agent_type == AgentType.ROVER:
                here = inp.terrain_map.cell_at(tx, ty)
                if here.has_science_target and here.science_value > 0:
                    self._broadcast_science_complete(agent, (tx, ty), inp.step)
                    self._known_science.get(agent.id, {}).pop((tx, ty), None)
                    return Action(do_analyze=True)
                # reach target but no science here
                # (stale intel from a FRONTIER_REPORT) stop routing here.
                self._broadcast_science_complete(agent, (tx, ty), inp.step)
                self._known_science.get(agent.id, {}).pop((tx, ty), None)
                self._assignments[agent.id] = None
                return Action.wait()
            if agent.agent_type == AgentType.SCOUT:
                self._report_science_in_range(agent, inp)
                self._assignments[agent.id] = None
                return Action(do_scan=True)
            return Action.wait()

        action = self._next_step_cached(agent, tx, ty, inp.terrain_map, inp.step)
        if agent.agent_type == AgentType.SCOUT:
            action.do_scan = True
            self._report_science_in_range(agent, inp)
        return action

    def _next_step_cached(
        self, agent, goal_x: int, goal_y: int, terrain_map, step: int
    ) -> "Action":
        from ..agents.base import AgentType

        goal = (goal_x, goal_y)
        cached = self._agent_paths.get(agent.id)

        if cached is not None and cached[0] == goal and cached[1]:
            path = cached[1]
        else:
            ground = agent.agent_type != AgentType.SCOUT
            path = self._a_star(agent.x, agent.y, goal_x, goal_y, terrain_map, ground)
            if not path:
                self._mark_target_blocked(agent.id, goal, step)
                self._assignments[agent.id] = None
                if self._last_claim.get(agent.id) == goal:
                    self._last_claim[agent.id] = None
                self._agent_paths.pop(agent.id, None)
                return Action.wait()
            self._agent_paths[agent.id] = (goal, path)

        next_x, next_y = path[0]
        self._agent_paths[agent.id] = (goal, path[1:])
        return Action.move(next_x - agent.x, next_y - agent.y)

    def _is_target_blocked(
        self,
        agent_id: int,
        pos: tuple[int, int],
        step: int,
    ) -> bool:
        blocked = self._blocked_targets.setdefault(agent_id, {})
        until = blocked.get(pos)
        if until is None:
            return False
        if until < step:
            blocked.pop(pos, None)
            return False
        return True

    def _mark_target_blocked(
        self,
        agent_id: int,
        pos: tuple[int, int],
        step: int,
    ) -> None:
        self._blocked_targets.setdefault(agent_id, {})[pos] = step + _BLOCKED_TARGET_TTL

    def _reachable_fallback_target(
        self,
        agent,
        inp: PolicyInput,
    ) -> tuple[int, int] | None:
        """Nearest belief frontier with a confirmed local path.

        The base fallback is cheap, but for ARES/HERMES a
        cheap nearest-frontier fallback is exactly where many rovers collapse
        onto the same unreachable or already-owned cell.  This bounded A*
        check keeps fallback movement useful without turning every tick into
        an all-frontiers search.
        """
        if agent.belief is None:
            return None
        ground = agent.agent_type != AgentType.SCOUT
        frontiers = agent.belief.frontier_cells(inp.terrain_map, ground=ground)
        if not frontiers:
            return None
        frontiers.sort(key=lambda f: abs(f[0] - agent.x) + abs(f[1] - agent.y))
        for fx, fy in frontiers[:_FALLBACK_REACHABILITY_BUDGET]:
            pos = (fx, fy)
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            path = self._a_star(agent.x, agent.y, fx, fy, inp.terrain_map, ground)
            if path is not None:
                return pos
            self._mark_target_blocked(agent.id, pos, inp.step)
        return None

    def _deconflict_action(
        self,
        agent,
        action: Action,
        inp: PolicyInput,
    ) -> Action:
        """Reserve next cells to reduce same-cell rover/scout pile-ups."""
        if not action.is_move():
            self._reserved_next_positions.add((agent.x, agent.y))
            return action

        nx, ny = agent.x + action.dx, agent.y + action.dy
        occupied = {
            (a.x, a.y) for a in inp.agents if a.id != agent.id and a.status == AgentStatus.ACTIVE
        }
        if (nx, ny) not in occupied and (nx, ny) not in self._reserved_next_positions:
            self._reserved_next_positions.add((nx, ny))
            return action

        goal = self._assignments.get(agent.id)
        candidates = []
        for nb in inp.terrain_map.neighbours(agent.x, agent.y):
            if agent.agent_type != AgentType.SCOUT and not nb.passable_ground:
                continue
            pos = (nb.x, nb.y)
            if pos in occupied or pos in self._reserved_next_positions:
                continue
            if goal is None:
                dist_score = 0.0
            else:
                dist_score = -float(abs(nb.x - goal[0]) + abs(nb.y - goal[1]))
            info = self._compute_info_gain_local(agent, nb.x, nb.y, inp.terrain_map)
            peer_sep = min(
                (
                    abs(nb.x - a.x) + abs(nb.y - a.y)
                    for a in inp.agents
                    if a.id != agent.id and a.status == AgentStatus.ACTIVE
                ),
                default=0,
            )
            candidates.append((dist_score + 0.05 * info + 0.01 * peer_sep, nb))

        if not candidates:
            self._reserved_next_positions.add((agent.x, agent.y))
            return Action(do_scan=action.do_scan, do_analyze=action.do_analyze)

        _, chosen = max(candidates, key=lambda item: item[0])
        self._agent_paths.pop(agent.id, None)
        self._reserved_next_positions.add((chosen.x, chosen.y))
        return Action(
            dx=chosen.x - agent.x,
            dy=chosen.y - agent.y,
            do_scan=action.do_scan,
            do_analyze=action.do_analyze,
        )

    # Helpers
    def _report_science_in_range(self, scout, inp: PolicyInput) -> None:
        """Emit a FRONTIER_REPORT for every science target the scout's belief
        currently holds within sensing range.  Belief-scoped - the scout
        only reports what it personally knows about.

        Dedup: a given (scout, target) pair is broadcast at most once per
        _REBROADCAST_INTERVAL steps.  Collected targets are purged from the
        dedup registry so rediscovery is reported.
        """
        if scout.belief is None:
            return
        reported = self._reported_science.setdefault(scout.id, {})
        # Prune entries for targets the scout now believes collected.
        stale = [
            p for p in reported if scout.belief.is_known(*p) and not scout.belief.has_science(*p)
        ]
        for p in stale:
            reported.pop(p, None)

        r = scout.sensing_radius
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = scout.x + dx, scout.y + dy
                if not inp.terrain_map.in_bounds(nx, ny):
                    continue
                if not scout.belief.is_known(nx, ny):
                    continue
                if not scout.belief.has_science(nx, ny):
                    continue
                sci_val = scout.belief.science_value(nx, ny)
                if sci_val <= 0:
                    continue
                pos = (nx, ny)
                if not self._should_report_science(scout.id, pos, inp.step):
                    continue
                msg = Message(
                    sender_id=scout.id,
                    msg_type=MessageType.FRONTIER_REPORT,
                    payload={
                        "pos": [nx, ny],
                        "quality": 0.0,
                        "science": sci_val,
                    },
                    timestamp=inp.step,
                )
                scout.send(msg)
                reported[pos] = inp.step

    def _compute_info_gain_local(self, agent, cx: int, cy: int, terrain_map: TerrainMap) -> float:
        """Information gain from THIS agent's perspective - counts cells
        within radius 4 that this agent does not yet know about."""
        return self._belief_info_gain(agent, cx, cy, terrain_map, radius=4)

    # Backwards-compatible alias for subclasses (entropy bonus etc.).
    def _compute_info_gain(self, cx: int, cy: int, terrain_map: TerrainMap) -> float:
        """Deprecated: ground-truth-free version requires an agent.
        Kept for API compatibility but returns 0 - subclasses should call
        ``_compute_info_gain_local(agent, ...)`` instead."""
        return 0.0

    def get_assignments(self) -> dict[int, tuple[int, int] | None]:
        """Bookkeeping accessor for visualisation only."""
        return dict(self._assignments)
