"""ARES policy.

ARES-v3: Adaptive Relay-backed Ergodic Search.


ARES-v3: coordination model:

* Role-separated polar sectors are recomputed for active rovers and scouts.
  Each role receives bearings distributed around the landing centroid. This
  gives every mobile agent a persistent outward search lane and prevents all
  rovers from competing for the same local frontier.
* Frontier scoring is belief-local, but the candidate set now includes
  sector probe waypoints. These are passable cells farther along the agent's
  assigned bearing, so rovers and scouts deliberately push the explored region
  outward instead of only playing around at the closest frontier around spawn.
* Territories are very soft. A rover receives a bonus inside its sector but is not
  forbidden from leaving it for science, obstacle avoidance, or fault recovery.
* Science allocation is performed per connected component, not from the single
  component containing the highest-energy rover. This avoids starving isolated
  but still connected subteams after relays or scouts split the graph.
* Relays are very usefulk. They station near the farthest and most
  information-rich scout/rover corridors, close enough for the low-range mobile
  endpoint to talk to them while relay-to-relay links provide the backhaul.
* Target selection combines information gain, sector progress, peer separation,
  soft connectivity risk, urgency-weighted science value, and terrain cost.
  The result is explicitly tuned for the dissertation KPIs: coverage,
  scientific return, communication robustness, and fault tolerance.

The design is inspired by recent multi-robot exploration work: dynamic
Voronoi/load-balanced informative planning, frontier-led swarming, intermittent
rendezvous under communication limits, and connectivity-aware relay trees. The
code intentionally stays deterministic and explainable rather than introducing
an opaque learned controller.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..agents.base import (
    Action,
    AgentStatus,
    AgentType,
    Message,
    MessageType,
)
from ..terrain.map import TerrainMap
from .adaptive_frontier import (
    _MAX_COST_NORM,
    AdaptiveFrontierPolicy,
    _FrontierRecord,
)
from .base import PolicyInput, PolicyOutput

# mission phases from team belief coverage.
_PHASE_EXPLORE_END = 0.55
_PHASE_COLLECT_END = 0.88

# phase-specific utility weights: information, terrain cost, team behaviour,
# science, and crowding. ARES adds sector/radial/relay terms in _utility().
_PHASE_WEIGHTS: dict[str, dict[str, float]] = {
    "EXPLORE": {"info": 2.4, "cost": 1.3, "team": 0.7, "sci": 18.0, "crowd": 1.4},
    "COLLECT": {"info": 1.3, "cost": 1.5, "team": 0.8, "sci": 46.0, "crowd": 1.1},
    "SWEEP": {"info": 0.4, "cost": 1.7, "team": 0.4, "sci": 120.0, "crowd": 0.7},
}

_SCIENCE_ABS_BONUS = 45.0
_URGENCY_KAPPA = 2.5

# replamnning triggers.
_CHANGE_THRESHOLD = 0.22
_CHANGE_MIN_DELTA = 8

# candidate generation and anti-clumping.
_MAX_FRONTIER_CANDIDATES = 260
_MAX_PROBE_CANDIDATES = 18
_PROBE_RADIAL_STEP = 8.0
_PROBE_ANGLE_OFFSETS = (0.0, -0.32, 0.32, -0.64, 0.64)
_CLAIM_RADIUS = 7
_DUPLICATE_RADIUS = 2
_SCOUT_CROWD_WEIGHT = 2.0
_TARGET_SEP = 10.0

# utility terms added on top of the inherited frontier score.
_SECTOR_WEIGHT_EXPLORE = 28.0
_RADIAL_WEIGHT_EXPLORE = 36.0
_TERRITORY_BONUS = 8.0
_SPREAD_WEIGHT = 9.0
_CONNECTIVITY_PENALTY = 14.0

# local science detours.
_DETOUR_R = 2

# scout-to-rover science recruitment.
_RECRUIT_K = 4

# relay planning.
_RELAY_REPLAN_INTERVAL = 5
_RELAY_ENDPOINT_FRAC = 0.72
_RELAY_HOME_RADIUS = 14.0
_LEADER_ANGLE_SEP = 0.55


class ARESPolicy(AdaptiveFrontierPolicy):
    """Sector-dispersed frontier exploration with active relay support."""

    name = "ares"

    def __init__(
        self,
        replan_interval: int = 10,
        change_threshold: float = _CHANGE_THRESHOLD,
        urgency_kappa: float = _URGENCY_KAPPA,
    ) -> None:
        # ARES handles crowding through sector lanes and claim penalties.
        super().__init__(replan_interval=replan_interval, max_crowding=999)
        self._change_threshold = change_threshold
        self._urgency_kappa = urgency_kappa

        self._phase: str = "EXPLORE"
        self._science_discovery_step: dict[int, dict[tuple[int, int], int]] = {}
        self._last_frontier_set: frozenset[tuple[int, int]] = frozenset()

        # Soft sector ownership for visualisation and scoring.
        self._territory: dict[tuple[int, int], int] = {}
        self._sector_angles: dict[int, float] = {}
        self._sector_offset: float = 0.0
        self._home: tuple[float, float] = (0.0, 0.0)
        self._max_radius: float = 1.0

        self._auction_assignment: dict[int, tuple[int, int]] = {}
        self._relay_targets: dict[int, tuple[int, int]] = {}
        self._last_relay_plan: int = -_RELAY_REPLAN_INTERVAL

    # Setup / failure handling
    def setup(self, terrain_map: TerrainMap, agents, rng) -> None:
        super().setup(terrain_map, agents, rng)
        self._science_discovery_step = {a.id: {} for a in agents}
        self._last_frontier_set = frozenset()
        self._territory.clear()
        self._sector_angles.clear()
        self._auction_assignment = {}
        self._relay_targets = {}
        self._last_relay_plan = -_RELAY_REPLAN_INTERVAL

        mobile = [a for a in agents if a.agent_type != AgentType.RELAY]
        if mobile:
            self._home = (
                float(sum(a.x for a in mobile)) / len(mobile),
                float(sum(a.y for a in mobile)) / len(mobile),
            )
        else:
            self._home = (terrain_map.width / 2.0, terrain_map.height / 2.0)
        self._max_radius = max(
            math.hypot(self._home[0], self._home[1]),
            math.hypot(terrain_map.width - 1 - self._home[0], self._home[1]),
            math.hypot(self._home[0], terrain_map.height - 1 - self._home[1]),
            math.hypot(
                terrain_map.width - 1 - self._home[0],
                terrain_map.height - 1 - self._home[1],
            ),
            1.0,
        )
        self._sector_offset = float(rng.uniform(0.0, 2.0 * math.pi))
        self._apply_phase_weights("EXPLORE")

    def on_failure(self, event) -> None:
        # Preserve discovered science from failed agents before the base class
        # removes their registries.
        salvaged: dict[tuple[int, int], float] = {}
        failed_ids: set[int] = set()
        for fe in event.pending_failure_events:
            for fid in fe.failed_agent_ids:
                failed_ids.add(fid)
                for pos, val in self._known_science.get(fid, {}).items():
                    if val > salvaged.get(pos, 0.0):
                        salvaged[pos] = val

        super().on_failure(event)

        for fid in failed_ids:
            self._science_discovery_step.pop(fid, None)
            self._auction_assignment.pop(fid, None)
            self._relay_targets.pop(fid, None)

        if salvaged:
            for reg in self._known_science.values():
                for pos, val in salvaged.items():
                    reg.setdefault(pos, val)

        self._path_cache.clear()
        self._agent_paths.clear()

    # Main loop
    def compute(self, inp: PolicyInput) -> PolicyOutput:
        assert self._terrain_map is not None

        self._merge_all_inboxes(inp.agents)
        self._consume_messages(inp)
        self._track_discoveries(inp)

        active_mobile = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type != AgentType.RELAY
        ]
        self._refresh_sector_angles(active_mobile)

        new_phase = self._determine_phase(inp, active_mobile)
        if new_phase != self._phase:
            self._phase = new_phase
            self._apply_phase_weights(new_phase)

        current_fp = self._team_frontier_fingerprint(inp, active_mobile)
        sym_diff = len(self._last_frontier_set ^ current_fp)
        jaccard_trigger = (
            sym_diff >= _CHANGE_MIN_DELTA
            and self._jaccard_distance(self._last_frontier_set, current_fp)
            >= self._change_threshold
        )
        replan = (
            inp.step - self._last_replan >= self._replan_interval
            or inp.engine_state.reallocation_triggered
            or jaccard_trigger
        )

        if replan:
            self._path_cache.clear()
            self._agent_paths.clear()
            self._territory = self._compute_sector_territories(active_mobile, inp.terrain_map)
            self._auction_assignment = self._science_ssi_auction(active_mobile, inp)
            self._replan_per_agent(inp)
            self._last_replan = inp.step
            self._last_frontier_set = current_fp

        # agents often finish a local frontier before the next global replan.
        # Refill those idle slots immediately so rovers do not drift on the
        # weak nearest-frontier fallback for several steps.
        self._fill_idle_assignments(inp)

        if (
            inp.step - self._last_relay_plan >= _RELAY_REPLAN_INTERVAL
            or inp.engine_state.reallocation_triggered
            or replan
        ):
            self._relay_targets = self._plan_relay_targets(inp)
            self._last_relay_plan = inp.step

        output: PolicyOutput = {}
        self._reserved_next_positions = set()
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            action = self._execute_with_detour(agent, inp)
            output[agent.id] = self._deconflict_action(agent, action, inp)

        self._emit_observations_throttled(inp.agents, inp.step)
        return output

    # mission phase and belief tracking
    def _determine_phase(self, inp: PolicyInput, active_mobile: list) -> str:
        if not active_mobile:
            return self._phase
        member_ids = {a.id for a in active_mobile}
        known, _, _ = self._team_belief_union(inp, member_ids)
        cov = float(known.sum()) / max(inp.terrain_map.n_explorable, 1)
        if cov < _PHASE_EXPLORE_END:
            return "EXPLORE"
        if cov < _PHASE_COLLECT_END:
            return "COLLECT"
        return "SWEEP"

    def _apply_phase_weights(self, phase: str) -> None:
        w = _PHASE_WEIGHTS[phase]
        self._w_info = w["info"]
        self._w_cost = w["cost"]
        self._w_team = w["team"]
        self._w_sci = w["sci"]
        self._w_crowd = w["crowd"]

    def _track_discoveries(self, inp: PolicyInput) -> None:
        for agent in inp.agents:
            if agent.status != AgentStatus.ACTIVE:
                continue
            disc = self._science_discovery_step.setdefault(agent.id, {})
            sci_reg = self._known_science.get(agent.id, {})
            for pos in sci_reg:
                disc.setdefault(pos, inp.step)
            stale = [pos for pos in disc if pos not in sci_reg]
            for pos in stale:
                disc.pop(pos, None)

    def _team_frontier_fingerprint(
        self,
        inp: PolicyInput,
        active_mobile: list,
    ) -> frozenset[tuple[int, int]]:
        fp: set[tuple[int, int]] = set()
        for agent in active_mobile:
            if agent.belief is None:
                continue
            ground = agent.agent_type != AgentType.SCOUT
            fp.update(agent.belief.frontier_cells(inp.terrain_map, ground=ground))
        return frozenset(fp)

    # Sector model
    def _refresh_sector_angles(self, active_mobile: list) -> None:
        rovers = sorted(
            [a for a in active_mobile if a.agent_type == AgentType.ROVER],
            key=lambda a: a.id,
        )
        scouts = sorted(
            [a for a in active_mobile if a.agent_type == AgentType.SCOUT],
            key=lambda a: a.id,
        )

        angles: dict[int, float] = {}
        if rovers:
            for i, agent in enumerate(rovers):
                angles[agent.id] = self._wrap_angle(
                    self._sector_offset + 2.0 * math.pi * i / len(rovers)
                )
        if scouts:
            scout_offset = self._sector_offset + (math.pi / max(len(scouts), 1))
            for i, agent in enumerate(scouts):
                angles[agent.id] = self._wrap_angle(scout_offset + 2.0 * math.pi * i / len(scouts))
        self._sector_angles = angles

    def _home_distance(self, x: int | float, y: int | float) -> float:
        return math.hypot(float(x) - self._home[0], float(y) - self._home[1])

    def _bearing_from_home(self, x: int | float, y: int | float) -> float:
        return math.atan2(float(y) - self._home[1], float(x) - self._home[0])

    def _sector_alignment(self, agent, x: int, y: int) -> float:
        angle = self._sector_angles.get(agent.id)
        if angle is None:
            return 0.5
        diff = abs(self._angle_diff(angle, self._bearing_from_home(x, y)))
        return max(0.0, math.cos(diff))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + 2.0 * math.pi) % (2.0 * math.pi)

    @staticmethod
    def _angle_diff(a: float, b: float) -> float:
        return math.atan2(math.sin(a - b), math.cos(a - b))

    # Science allocation
    def _science_ssi_auction(
        self,
        active_mobile: list,
        inp: PolicyInput,
    ) -> dict[int, tuple[int, int]]:
        """Sequential single-item auction, scoped per connected component."""
        components = self._active_components(inp)
        assignment: dict[int, tuple[int, int]] = {}

        for comp_ids in components:
            rovers = [
                a for a in active_mobile if a.agent_type == AgentType.ROVER and a.id in comp_ids
            ]
            if not rovers:
                continue

            targets: dict[tuple[int, int], float] = {}
            for aid in comp_ids:
                for pos, val in self._known_science.get(aid, {}).items():
                    if val <= 0 or not inp.terrain_map.in_bounds(*pos):
                        continue
                    cell = inp.terrain_map.cell_at(*pos)
                    if not cell.passable_ground:
                        continue
                    if not (cell.has_science_target and cell.science_value > 0.0):
                        continue
                    targets[pos] = max(targets.get(pos, 0.0), float(val))
            if not targets:
                continue

            target_disc = self._component_discovery_times(comp_ids, targets, inp.step)
            remaining_rovers = {r.id: r for r in rovers}
            remaining_targets = dict(targets)

            while remaining_rovers and remaining_targets:
                best_bid = -float("inf")
                best_r: int | None = None
                best_t: tuple[int, int] | None = None

                for rover in remaining_rovers.values():
                    for tpos, tval in remaining_targets.items():
                        if self._is_target_blocked(rover.id, tpos, inp.step):
                            continue
                        dist = abs(rover.x - tpos[0]) + abs(rover.y - tpos[1])
                        t_d = target_disc.get(tpos, inp.step)
                        urgency = 1.0 + self._urgency_kappa * (inp.step - t_d) / max(inp.step, 1)
                        sector = 0.5 + 0.5 * self._sector_alignment(rover, tpos[0], tpos[1])
                        bid = (tval * urgency * sector) / (1.0 + dist)
                        if bid > best_bid:
                            best_bid = bid
                            best_r = rover.id
                            best_t = tpos

                if best_r is None or best_t is None:
                    break
                assignment[best_r] = best_t
                remaining_rovers.pop(best_r, None)
                remaining_targets.pop(best_t, None)

        return assignment

    def _component_discovery_times(
        self,
        comp_ids: set[int],
        targets: dict[tuple[int, int], float],
        step: int,
    ) -> dict[tuple[int, int], int]:
        disc_times: dict[tuple[int, int], int] = {}
        for aid in comp_ids:
            for pos, t in self._science_discovery_step.get(aid, {}).items():
                if pos in targets:
                    prev = disc_times.get(pos)
                    if prev is None or t < prev:
                        disc_times[pos] = t
        for pos in targets:
            disc_times.setdefault(pos, step)
        return disc_times

    def _active_components(self, inp: PolicyInput) -> list[set[int]]:
        active = [a for a in inp.agents if a.status == AgentStatus.ACTIVE]
        by_id = {a.id: a for a in active}
        visited: set[int] = set()
        components: list[set[int]] = []

        for agent in active:
            if agent.id in visited:
                continue
            comp: set[int] = set()
            queue: deque[int] = deque([agent.id])
            visited.add(agent.id)
            while queue:
                cur_id = queue.popleft()
                comp.add(cur_id)
                cur = by_id[cur_id]
                for nb in inp.comm_network.neighbours_of(cur):
                    if nb.id not in by_id or nb.id in visited:
                        continue
                    visited.add(nb.id)
                    queue.append(nb.id)
            components.append(comp)
        return components

    # Candidate generation and selection
    def _best_frontier_for(
        self,
        agent,
        inp: PolicyInput,
        tick_claims: dict[int, tuple[int, int]],
    ) -> tuple[int, int] | None:
        if agent.agent_type == AgentType.ROVER and agent.id in self._auction_assignment:
            assigned = self._auction_assignment[agent.id]
            if self._science_available(inp, assigned) and not self._is_target_blocked(
                agent.id, assigned, inp.step
            ):
                return assigned

        if agent.belief is None:
            return None

        candidates = self._build_candidates(agent, inp)
        if not candidates:
            return None

        peer_claims = list(self._heard_claims.get(agent.id, {}).values())
        peer_claim_positions = [(x, y) for x, y, _ in peer_claims]
        peer_claim_positions.extend(
            target for aid, target in tick_claims.items() if aid != agent.id
        )
        peer_claim_positions.extend(
            target
            for aid, target in self._assignments.items()
            if aid != agent.id and target is not None
        )

        if agent.agent_type == AgentType.ROVER:
            sci_pos = self._best_science_candidate(agent, candidates, peer_claim_positions, inp)
            if sci_pos is not None:
                return sci_pos

        best_pos = None
        best_score = -float("inf")
        for fr in candidates:
            pos = (fr.x, fr.y)
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            if fr.science_value <= 0 and self._is_duplicate_claim(
                pos, peer_claim_positions, _DUPLICATE_RADIUS
            ):
                continue
            score = self._utility(agent, fr, inp, peer_claims)
            score -= self._claim_penalty(pos, peer_claim_positions)
            if score > best_score:
                best_score = score
                best_pos = pos

        if best_pos is None:
            fallback = self._sector_probe_targets(agent, inp, limit=4)
            if fallback:
                return fallback[0]
        return best_pos

    def _fill_idle_assignments(self, inp: PolicyInput) -> None:
        active_mobile = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type != AgentType.RELAY
        ]
        active_mobile.sort(key=lambda a: -a.energy)

        tick_claims = {
            aid: target for aid, target in self._assignments.items() if target is not None
        }
        for agent in active_mobile:
            if self._assignments.get(agent.id) is not None:
                continue
            target = self._best_frontier_for(agent, inp, tick_claims)
            if target is None:
                continue
            self._assignments[agent.id] = target
            tick_claims[agent.id] = target
            self._broadcast_claim(agent, target, inp.step)
            if agent.agent_type == AgentType.SCOUT:
                self._emit_frontier_report(agent, target, inp)

    def _build_candidates(self, agent, inp: PolicyInput) -> list[_FrontierRecord]:
        ground = agent.agent_type != AgentType.SCOUT
        frontier_positions = self._belief_frontier_cells(agent, inp.terrain_map, ground=ground)
        frontier_positions = self._select_frontier_subset(agent, frontier_positions, inp)

        candidates: list[_FrontierRecord] = []
        seen: set[tuple[int, int]] = set()

        for x, y in frontier_positions:
            pos = (x, y)
            if pos in seen or self._is_target_blocked(agent.id, pos, inp.step):
                continue
            neighbours = inp.terrain_map.neighbours(x, y)
            aerial_only = any(nb.is_impassable for nb in neighbours)
            if aerial_only and agent.agent_type != AgentType.SCOUT:
                continue
            sci_val = agent.belief.science_value(x, y) if agent.belief.has_science(x, y) else 0.0
            ig = self._compute_info_gain_local(agent, x, y, inp.terrain_map)
            candidates.append(
                _FrontierRecord(
                    x=x,
                    y=y,
                    info_gain=ig,
                    science_value=sci_val,
                    is_aerial_only=aerial_only,
                )
            )
            seen.add(pos)

        # Persist explored but uncollected science as good candidates.
        sci_reg = self._known_science.get(agent.id, {})
        stale_sci: list[tuple[int, int]] = []
        for pos, sci_val in list(sci_reg.items()):
            x, y = pos
            if sci_val <= 0 or pos in seen:
                continue
            if not self._science_available(inp, pos):
                stale_sci.append(pos)
                continue
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            if not inp.terrain_map.in_bounds(x, y):
                continue
            if (
                agent.agent_type == AgentType.ROVER
                and not inp.terrain_map.cell_at(x, y).passable_ground
            ):
                continue
            candidates.append(
                _FrontierRecord(
                    x=x,
                    y=y,
                    info_gain=0.0,
                    science_value=float(sci_val),
                    is_aerial_only=False,
                )
            )
            seen.add(pos)
        for pos in stale_sci:
            sci_reg.pop(pos, None)

        if self._phase != "SWEEP":
            for pos in self._sector_probe_targets(agent, inp, limit=_MAX_PROBE_CANDIDATES):
                if pos in seen:
                    continue
                x, y = pos
                if self._is_target_blocked(agent.id, pos, inp.step):
                    continue
                ig = self._compute_info_gain_local(agent, x, y, inp.terrain_map)
                if ig <= 0.0 and agent.belief.is_known(x, y):
                    continue
                candidates.append(
                    _FrontierRecord(
                        x=x,
                        y=y,
                        info_gain=ig,
                        science_value=0.0,
                        is_aerial_only=False,
                    )
                )
                seen.add(pos)

        return candidates

    def _select_frontier_subset(
        self,
        agent,
        frontiers: list[tuple[int, int]],
        inp: PolicyInput,
    ) -> list[tuple[int, int]]:
        if len(frontiers) <= _MAX_FRONTIER_CANDIDATES:
            return frontiers

        cur_r = self._home_distance(agent.x, agent.y)

        def key(pos: tuple[int, int]) -> float:
            x, y = pos
            radial = self._home_distance(x, y) / self._max_radius
            progress = max(0.0, self._home_distance(x, y) - cur_r) / self._max_radius
            sector = self._sector_alignment(agent, x, y)
            local = 1.0 / (1.0 + abs(agent.x - x) + abs(agent.y - y))
            known_bonus = 0.0
            if agent.belief is not None and agent.belief.has_science(x, y):
                known_bonus = 2.0
            return 2.2 * sector + 1.2 * radial + 1.5 * progress + local + known_bonus

        frontiers.sort(key=key, reverse=True)
        return frontiers[:_MAX_FRONTIER_CANDIDATES]

    def _sector_probe_targets(
        self,
        agent,
        inp: PolicyInput,
        limit: int,
    ) -> list[tuple[int, int]]:
        angle = self._sector_angles.get(agent.id)
        if angle is None:
            return []

        ground = agent.agent_type != AgentType.SCOUT
        terrain_map = inp.terrain_map
        targets: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()

        cur_r = self._home_distance(agent.x, agent.y)
        start_r = max(cur_r + _PROBE_RADIAL_STEP, _RELAY_HOME_RADIUS)
        max_r = self._max_radius + _PROBE_RADIAL_STEP
        radii = np.arange(start_r, max_r, _PROBE_RADIAL_STEP)

        for radius in radii:
            for angle_offset in _PROBE_ANGLE_OFFSETS:
                theta = angle + angle_offset
                x = int(round(self._home[0] + radius * math.cos(theta)))
                y = int(round(self._home[1] + radius * math.sin(theta)))
                pos = self._nearest_passable(x, y, terrain_map, ground=ground, search_radius=6)
                if pos is None or pos in seen:
                    continue
                if agent.belief is not None and agent.belief.is_known(*pos):
                    ig = self._compute_info_gain_local(agent, pos[0], pos[1], terrain_map)
                    if ig <= 0.0:
                        continue
                targets.append(pos)
                seen.add(pos)
                if len(targets) >= limit:
                    return targets

        # Fallback scan: useful when the assigned bearing points out of bounds
        # or into a large impassable region.
        if len(targets) < limit:
            for pos in self._best_sector_cells_by_scan(agent, terrain_map, ground):
                if pos in seen:
                    continue
                targets.append(pos)
                seen.add(pos)
                if len(targets) >= limit:
                    break
        return targets

    def _nearest_passable(
        self,
        x: int,
        y: int,
        terrain_map: TerrainMap,
        ground: bool,
        search_radius: int,
    ) -> tuple[int, int] | None:
        best: tuple[int, int] | None = None
        best_d = float("inf")
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                nx, ny = x + dx, y + dy
                if not terrain_map.in_bounds(nx, ny):
                    continue
                cell = terrain_map.cell_at(nx, ny)
                if ground and not cell.passable_ground:
                    continue
                if not ground and not cell.passable_air:
                    continue
                d = abs(dx) + abs(dy)
                if d < best_d:
                    best_d = d
                    best = (nx, ny)
        return best

    def _best_sector_cells_by_scan(
        self,
        agent,
        terrain_map: TerrainMap,
        ground: bool,
    ) -> list[tuple[int, int]]:
        scored: list[tuple[float, tuple[int, int]]] = []
        for y in range(terrain_map.height):
            for x in range(terrain_map.width):
                cell = terrain_map.cell_at(x, y)
                if ground and not cell.passable_ground:
                    continue
                if not ground and not cell.passable_air:
                    continue
                if agent.belief is not None and agent.belief.is_known(x, y):
                    continue
                sector = self._sector_alignment(agent, x, y)
                radial = self._home_distance(x, y) / self._max_radius
                dist = abs(agent.x - x) + abs(agent.y - y)
                score = 3.0 * sector + radial - 0.003 * dist
                scored.append((score, (x, y)))
        scored.sort(reverse=True)
        return [pos for _, pos in scored[:_MAX_PROBE_CANDIDATES]]

    def _best_science_candidate(
        self,
        agent,
        candidates: list[_FrontierRecord],
        peer_claim_positions: list[tuple[int, int]],
        inp: PolicyInput,
    ) -> tuple[int, int] | None:
        best_pos = None
        best_score = -float("inf")
        for fr in candidates:
            if fr.science_value <= 0:
                continue
            pos = (fr.x, fr.y)
            if self._is_target_blocked(agent.id, pos, inp.step):
                continue
            if not self._science_available(inp, pos):
                continue
            if self._is_duplicate_claim(pos, peer_claim_positions, 0):
                continue
            dist = abs(agent.x - fr.x) + abs(agent.y - fr.y)
            disc = self._science_discovery_step.get(agent.id, {})
            t_d = disc.get(pos, inp.step)
            urgency = 1.0 + self._urgency_kappa * (inp.step - t_d) / max(inp.step, 1)
            sector = 0.6 + 0.4 * self._sector_alignment(agent, fr.x, fr.y)
            score = (fr.science_value * urgency * sector) / (1.0 + dist)
            if score > best_score:
                best_score = score
                best_pos = pos
        return best_pos

    @staticmethod
    def _science_available(inp: PolicyInput, pos: tuple[int, int]) -> bool:
        if not inp.terrain_map.in_bounds(*pos):
            return False
        cell = inp.terrain_map.cell_at(*pos)
        return bool(cell.has_science_target and cell.science_value > 0.0)

    def _utility(
        self,
        agent,
        fr: _FrontierRecord,
        inp: PolicyInput,
        peer_claims: list[tuple[int, int, int]],
    ) -> float:
        dx = abs(agent.x - fr.x)
        dy = abs(agent.y - fr.y)
        euclid = float(math.sqrt(dx * dx + dy * dy))

        mid_x = (agent.x + fr.x) // 2
        mid_y = (agent.y + fr.y) // 2
        if inp.terrain_map.in_bounds(mid_x, mid_y):
            mid_tc = inp.terrain_map.cell_at(mid_x, mid_y).traversal_cost
            if mid_tc == float("inf"):
                return -float("inf")
            terrain_weight = mid_tc
        else:
            terrain_weight = 1.0
        norm_cost = min(euclid * terrain_weight / _MAX_COST_NORM, 1.0)

        pos = (fr.x, fr.y)
        target_r = self._home_distance(fr.x, fr.y)
        current_r = self._home_distance(agent.x, agent.y)
        radial_progress = max(0.0, target_r - current_r) / self._max_radius
        radial_abs = target_r / self._max_radius
        sector = self._sector_alignment(agent, fr.x, fr.y)

        phase_radial = 1.0
        phase_sector = 1.0
        if self._phase == "COLLECT":
            phase_radial = 0.55
            phase_sector = 0.75
        elif self._phase == "SWEEP":
            phase_radial = 0.10
            phase_sector = 0.20

        team_bonus = self._team_bonus(agent, fr, peer_claims)
        crowd_count = sum(
            1 for px, py, _ in peer_claims if abs(px - fr.x) + abs(py - fr.y) <= _CLAIM_RADIUS
        )

        if agent.agent_type != AgentType.SCOUT and fr.science_value > 0:
            disc = self._science_discovery_step.get(agent.id, {})
            t_d = disc.get(pos, inp.step)
            urgency = 1.0 + self._urgency_kappa * (inp.step - t_d) / max(inp.step, 1)
            sci_term = self._w_sci * urgency * fr.science_value + _SCIENCE_ABS_BONUS
        else:
            sci_term = 0.0

        score = (
            self._w_info * fr.info_gain
            - self._w_cost * norm_cost
            + self._w_team * team_bonus
            + sci_term
            - self._w_crowd * crowd_count
            + phase_sector * _SECTOR_WEIGHT_EXPLORE * sector
            + phase_radial * _RADIAL_WEIGHT_EXPLORE * (0.65 * radial_progress + 0.35 * radial_abs)
            + self._spread_bonus(agent, fr, inp)
            - self._connectivity_risk(agent, fr, inp)
        )
        if self._in_territory(agent, fr.x, fr.y):
            score += _TERRITORY_BONUS * phase_sector
        if agent.agent_type == AgentType.SCOUT:
            score -= _SCOUT_CROWD_WEIGHT * crowd_count

        energy_ratio = agent.energy / max(agent.energy_budget, 1.0)
        return score * (0.45 + 0.55 * energy_ratio)

    def _spread_bonus(self, agent, fr: _FrontierRecord, inp: PolicyInput) -> float:
        nearest = min(
            (
                abs(fr.x - peer.x) + abs(fr.y - peer.y)
                for peer in inp.agents
                if peer.id != agent.id
                and peer.status == AgentStatus.ACTIVE
                and peer.agent_type == agent.agent_type
            ),
            default=_TARGET_SEP,
        )
        return _SPREAD_WEIGHT * min(nearest / _TARGET_SEP, 1.0)

    def _connectivity_risk(
        self,
        agent,
        fr: _FrontierRecord,
        inp: PolicyInput,
    ) -> float:
        # Soft penalty only. ARES still lets scouts open distant frontiers,
        # but rovers prefer targets near relay-supported corridors.
        if agent.agent_type == AgentType.SCOUT:
            threshold = max(agent.comm_radius * 2.5, 24.0)
        else:
            threshold = max(agent.comm_radius * 2.0, 16.0)

        support_points: list[tuple[int, int]] = []
        support_points.extend(
            (r.x, r.y)
            for r in inp.agents
            if r.status == AgentStatus.ACTIVE and r.agent_type == AgentType.RELAY
        )
        support_points.extend(self._relay_targets.values())
        support_points.append((int(round(self._home[0])), int(round(self._home[1]))))

        nearest = min(
            (abs(fr.x - x) + abs(fr.y - y) for x, y in support_points),
            default=threshold,
        )
        if nearest <= threshold:
            return 0.0
        excess = min((nearest - threshold) / threshold, 2.0)
        return _CONNECTIVITY_PENALTY * excess

    @staticmethod
    def _is_duplicate_claim(
        pos: tuple[int, int],
        peer_claim_positions: list[tuple[int, int]],
        radius: int,
    ) -> bool:
        return any(abs(pos[0] - px) + abs(pos[1] - py) <= radius for px, py in peer_claim_positions)

    @staticmethod
    def _claim_penalty(
        pos: tuple[int, int],
        peer_claim_positions: list[tuple[int, int]],
    ) -> float:
        penalty = 0.0
        for px, py in peer_claim_positions:
            d = abs(pos[0] - px) + abs(pos[1] - py)
            if d <= _CLAIM_RADIUS:
                penalty += 12.0 * (1.0 - d / max(_CLAIM_RADIUS, 1))
        return penalty

    # Execution with opportunistic science detours
    def _execute_with_detour(self, agent, inp: PolicyInput) -> Action:
        if agent.agent_type != AgentType.ROVER or agent.status != AgentStatus.ACTIVE:
            return self._execute(agent, inp)

        detour = self._find_detour(agent, inp)
        if detour is None:
            return self._execute(agent, inp)

        self._assignments[agent.id] = detour
        self._agent_paths.pop(agent.id, None)
        self._broadcast_claim(agent, detour, inp.step)
        return self._execute(agent, inp)

    def _find_detour(self, agent, inp: PolicyInput) -> tuple[int, int] | None:
        sci_reg = self._known_science.get(agent.id, {})
        if not sci_reg:
            return None
        current_goal = self._assignments.get(agent.id)
        best: tuple[float, tuple[int, int]] | None = None
        for pos, val in sci_reg.items():
            if val <= 0 or self._is_target_blocked(agent.id, pos, inp.step):
                continue
            d = abs(agent.x - pos[0]) + abs(agent.y - pos[1])
            if d == 0 or d > _DETOUR_R:
                continue
            if current_goal == pos:
                return None
            score = val / max(d, 1)
            if best is None or score > best[0]:
                best = (score, pos)
        return best[1] if best else None

    # Scout reports
    def _emit_frontier_report(
        self,
        scout,
        pos: tuple[int, int],
        inp: PolicyInput,
    ) -> None:
        if scout.belief is None:
            return
        sci = (
            scout.belief.science_value(pos[0], pos[1])
            if scout.belief.has_science(pos[0], pos[1])
            else 0.0
        )
        if sci <= 0:
            super()._emit_frontier_report(scout, pos, inp)
            return

        ig = self._compute_info_gain_local(scout, pos[0], pos[1], inp.terrain_map)
        busy_ids: set[int] = set()
        for aid, target in self._assignments.items():
            if target is None:
                continue
            rover_sci = self._known_science.get(aid, {})
            if rover_sci.get(target, 0.0) > 0.0:
                busy_ids.add(aid)

        candidates = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE
            and a.agent_type == AgentType.ROVER
            and a.id not in busy_ids
        ]
        if not candidates:
            super()._emit_frontier_report(scout, pos, inp)
            return

        candidates.sort(
            key=lambda r: (
                abs(r.x - pos[0]) + abs(r.y - pos[1]),
                -self._sector_alignment(r, pos[0], pos[1]),
            )
        )
        for rover in candidates[:_RECRUIT_K]:
            scout.send(
                Message(
                    sender_id=scout.id,
                    msg_type=MessageType.FRONTIER_REPORT,
                    payload={
                        "pos": [pos[0], pos[1]],
                        "quality": ig,
                        "science": sci,
                    },
                    receiver_id=rover.id,
                    timestamp=inp.step,
                )
            )

    # Relay planning
    def _plan_relay_targets(self, inp: PolicyInput) -> dict[int, tuple[int, int]]:
        relays = sorted(
            [
                a
                for a in inp.agents
                if a.status == AgentStatus.ACTIVE and a.agent_type == AgentType.RELAY
            ],
            key=lambda a: a.id,
        )
        if not relays:
            return {}

        mobile = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type != AgentType.RELAY
        ]
        if not mobile:
            return {}

        leaders = self._select_relay_leaders(mobile, inp, len(relays))
        if not leaders:
            return self._relay_home_ring(relays, inp.terrain_map)

        targets: dict[int, tuple[int, int]] = {}
        leader_counts: dict[int, int] = {}
        for idx, relay in enumerate(relays):
            leader = leaders[idx % len(leaders)]
            rank = leader_counts.get(leader.id, 0)
            leader_counts[leader.id] = rank + 1
            target = self._relay_support_point(relay, leader, rank, inp)
            targets[relay.id] = target
        return targets

    def _select_relay_leaders(
        self,
        mobile: list,
        inp: PolicyInput,
        n_relays: int,
    ) -> list:
        scored = []
        for agent in mobile:
            goal = self._assignments.get(agent.id)
            gx, gy = goal if goal is not None else (agent.x, agent.y)
            far = self._home_distance(gx, gy)
            pending = len(getattr(agent, "_pending_observations", []))
            disconnect = inp.engine_state.steps_disconnected.get(agent.id, 0)
            role_bonus = 12.0 if agent.agent_type == AgentType.SCOUT else 0.0
            score = far + 0.10 * pending + 0.35 * disconnect + role_bonus
            if far < _RELAY_HOME_RADIUS and disconnect == 0:
                score *= 0.2
            scored.append((score, agent))
        scored.sort(key=lambda item: item[0], reverse=True)

        leaders = []
        leader_angles: list[float] = []
        for score, agent in scored:
            if score <= 0:
                continue
            angle = self._bearing_from_home(agent.x, agent.y)
            if len(leaders) < n_relays:
                if all(abs(self._angle_diff(angle, a)) >= _LEADER_ANGLE_SEP for a in leader_angles):
                    leaders.append(agent)
                    leader_angles.append(angle)
        if not leaders and scored:
            leaders.append(scored[0][1])
        while len(leaders) < min(n_relays, len(scored)):
            candidate = scored[len(leaders)][1]
            if candidate not in leaders:
                leaders.append(candidate)
            else:
                break
        return leaders

    def _relay_support_point(
        self,
        relay,
        leader,
        rank: int,
        inp: PolicyInput,
    ) -> tuple[int, int]:
        lx, ly = float(leader.x), float(leader.y)
        hx, hy = self._home
        vx, vy = hx - lx, hy - ly
        dist = max(math.hypot(vx, vy), 1.0)
        ux, uy = vx / dist, vy / dist

        endpoint_range = max(2.0, min(leader.comm_radius, relay.comm_radius))
        # rank 0 sits near the endpoint; additional relays for the same leader
        # step backward along the corridor to form a sparse relay tree.
        offset = endpoint_range * _RELAY_ENDPOINT_FRAC + rank * relay.comm_radius * 0.55
        tx = int(round(lx + ux * min(offset, dist)))
        ty = int(round(ly + uy * min(offset, dist)))
        pos = self._nearest_passable(tx, ty, inp.terrain_map, ground=True, search_radius=8)
        if pos is not None:
            return pos
        return relay.x, relay.y

    def _relay_home_ring(
        self,
        relays: list,
        terrain_map: TerrainMap,
    ) -> dict[int, tuple[int, int]]:
        targets: dict[int, tuple[int, int]] = {}
        for idx, relay in enumerate(relays):
            theta = self._sector_offset + 2.0 * math.pi * idx / max(len(relays), 1)
            tx = int(round(self._home[0] + _RELAY_HOME_RADIUS * math.cos(theta)))
            ty = int(round(self._home[1] + _RELAY_HOME_RADIUS * math.sin(theta)))
            pos = self._nearest_passable(tx, ty, terrain_map, ground=True, search_radius=8)
            targets[relay.id] = pos if pos is not None else (relay.x, relay.y)
        return targets

    def _relay_action(
        self,
        relay,
        inp: PolicyInput,
        terrain_map: TerrainMap,
        paths_cache: dict | None = None,
    ) -> Action:
        target = self._relay_targets.get(relay.id)
        if target is None:
            return super()._relay_action(relay, inp, terrain_map, paths_cache)
        if (relay.x, relay.y) == target:
            return Action.wait()
        return self._step_toward(relay, target[0], target[1], terrain_map, paths_cache)

    # Soft territory visualisation / scoring
    def _compute_sector_territories(
        self,
        active_mobile: list,
        terrain_map: TerrainMap,
    ) -> dict[tuple[int, int], int]:
        rovers = [
            a
            for a in active_mobile
            if a.agent_type == AgentType.ROVER and a.id in self._sector_angles
        ]
        if not rovers:
            return {}

        territory: dict[tuple[int, int], int] = {}
        for y in range(terrain_map.height):
            for x in range(terrain_map.width):
                cell = terrain_map.cell_at(x, y)
                if not cell.passable_ground:
                    continue
                best_owner = None
                best_score = -float("inf")
                for rover in rovers:
                    sector = self._sector_alignment(rover, x, y)
                    dist = abs(rover.x - x) + abs(rover.y - y)
                    score = 3.0 * sector - 0.002 * dist
                    if score > best_score:
                        best_score = score
                        best_owner = rover.id
                if best_owner is not None:
                    territory[(x, y)] = best_owner
        return territory

    def _in_territory(self, agent, x: int, y: int) -> bool:
        if agent.agent_type == AgentType.SCOUT:
            return True
        if not self._territory:
            return True
        owner = self._territory.get((x, y))
        return owner is None or owner == agent.id

    @staticmethod
    def _jaccard_distance(
        set_a: frozenset[tuple[int, int]],
        set_b: frozenset[tuple[int, int]],
    ) -> float:
        if not set_a and not set_b:
            return 0.0
        union = set_a | set_b
        intersection = set_a & set_b
        return 1.0 - len(intersection) / len(union)

    # Visualisation accessors
    def get_territory(self) -> dict[tuple[int, int], int]:
        return dict(self._territory)

    def get_phase(self) -> str:
        return self._phase

    def get_auction_assignment(self) -> dict[int, tuple[int, int]]:
        return dict(self._auction_assignment)

    def get_relay_targets(self) -> dict[int, tuple[int, int]]:
        return dict(self._relay_targets)
