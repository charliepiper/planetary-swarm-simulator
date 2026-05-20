"""HERMES policy.

HERMES-v3: Hybrid Exploration, Relay-Mesh, and Science learning.

HERMES-v3 is deliberately implemented as a
state-of-the-art hybrid rather than a black-box learner:

* The tactical layer is the robust ARES sector/probe/science-auction planner.
  This gives every rover and scout an outward search lane, persistent
  frontier probes, per-component science allocation, opportunistic science
  detours, and active relay movement.
* A lightweight tabular Q-learning macro-controller runs online during each
  mission. Its state bins coverage, science progress, connected-component
  health, relay support, and failure pressure. Its actions are high-level
  operating modes: EXPAND, SCIENCE, RELAY, RECOVER, and SWEEP.
* The reward is KPI-shaped: positive reward for faster coverage, collected
  science, relay support, and connected largest components; negative reward
  for energy loss and communication collapse. Threshold bonuses teach the
  controller that reaching 80/90/95% coverage quickly matters, not merely
  ending near 100%.
* Relays are promoted from passive gap fillers to planned backhaul assets.
  They select high-value leaders by frontier distance, pending observations,
  disconnection streak, science load, and lack of relay support, then form
  sparse support points behind those leaders so scout discoveries can flow
  back to rovers.
* Fault recovery is an explicit mode. When the LCC, relay coverage, or
  disconnected-agent counters deteriorate, HERMES shifts weights toward
  connected corridors and science already inside supported components rather
  than letting isolated scouts pull the team apart.

The design draws on recent swarm-robotics findings: frontier-led swarming for
coverage with cohesion, communication-efficient Q-learning that shares only
compact frontier/Q signals, self-healing relay-chain ideas, and online
partition/load-balancing concepts for informative multi-robot exploration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..agents.base import AgentStatus, AgentType
from ..terrain.map import TerrainMap
from .ares import ARESPolicy
from .base import PolicyInput

_MODES = ("EXPAND", "SCIENCE", "RELAY", "RECOVER", "SWEEP")
_N_MODES = len(_MODES)

_PHASES = ("EXPLORE", "COLLECT", "SWEEP", "RECOVER")
_PHASE_TO_IDX = {name: i for i, name in enumerate(_PHASES)}

# mission phase cut-offs. These mirror ARES but HERMES can override into
# RECOVER whenever connectivity degrades.
_PHASE_EXPLORE_END = 0.55
_PHASE_COLLECT_END = 0.88

# absolute utility weights applied to the inherited ARES tactical scorer.
# order = information, terrain cost, team/cohesion, science, crowding.
_PHASE_MODE_WEIGHTS: dict[str, dict[str, tuple[float, float, float, float, float]]] = {
    "EXPLORE": {
        "EXPAND": (3.0, 1.10, 0.70, 24.0, 1.35),
        "SCIENCE": (1.6, 1.20, 0.75, 72.0, 0.95),
        "RELAY": (2.1, 1.05, 1.45, 38.0, 1.15),
        "RECOVER": (1.6, 0.95, 1.90, 46.0, 0.95),
        "SWEEP": (1.0, 1.20, 0.60, 92.0, 0.75),
    },
    "COLLECT": {
        "EXPAND": (2.1, 1.25, 0.70, 42.0, 1.20),
        "SCIENCE": (1.0, 1.25, 0.80, 118.0, 0.75),
        "RELAY": (1.6, 1.05, 1.55, 68.0, 0.95),
        "RECOVER": (1.2, 0.95, 2.05, 78.0, 0.80),
        "SWEEP": (0.7, 1.35, 0.55, 150.0, 0.55),
    },
    "SWEEP": {
        "EXPAND": (0.8, 1.40, 0.45, 90.0, 0.80),
        "SCIENCE": (0.4, 1.35, 0.60, 170.0, 0.45),
        "RELAY": (0.7, 1.10, 1.45, 122.0, 0.65),
        "RECOVER": (0.7, 0.95, 2.00, 128.0, 0.55),
        "SWEEP": (0.3, 1.55, 0.35, 210.0, 0.35),
    },
    "RECOVER": {
        "EXPAND": (1.2, 1.00, 1.45, 36.0, 1.10),
        "SCIENCE": (0.9, 1.05, 1.55, 88.0, 0.80),
        "RELAY": (1.4, 0.90, 2.30, 60.0, 0.90),
        "RECOVER": (1.1, 0.85, 2.70, 72.0, 0.70),
        "SWEEP": (0.5, 1.15, 1.55, 130.0, 0.50),
    },
}

# phase priors keep early choices sensible while the Q table is still empty.
# order follows _MODES.
_MODE_PRIOR: dict[str, np.ndarray] = {
    "EXPLORE": np.array([0.62, 0.12, 0.12, 0.06, 0.08], dtype=np.float64),
    "COLLECT": np.array([0.18, 0.50, 0.14, 0.06, 0.12], dtype=np.float64),
    "SWEEP": np.array([0.04, 0.44, 0.06, 0.04, 0.42], dtype=np.float64),
    "RECOVER": np.array([0.10, 0.18, 0.38, 0.28, 0.06], dtype=np.float64),
}

_QL_ALPHA = 0.32
_QL_GAMMA = 0.82
_EPS_START = 0.18
_EPS_MIN = 0.04
_EPS_TAU = 500.0
_Q_BLEND_TAU = 620.0
_SOFTMAX_TEMP_START = 1.10
_SOFTMAX_TEMP_MIN = 0.18
_REWARD_CLIP = 8.0

# Extra HERMES utility shaping layered on top of ARES.
_EXPAND_RADIAL_BONUS = 28.0
_EXPAND_SECTOR_BONUS = 18.0
_SCIENCE_MODE_BONUS = 90.0
_RELAY_SUPPORT_BONUS = 18.0
_RECOVERY_SUPPORT_BONUS = 24.0
_SWEEP_SCIENCE_BONUS = 120.0

# Relay leader and chain tuning.
_RELAY_UNSUPPORTED_BONUS = 26.0
_RELAY_PENDING_WEIGHT = 0.12
_RELAY_DISCONNECT_WEIGHT = 0.85
_RELAY_SCIENCE_BONUS = 14.0
_RELAY_GOAL_BLEND = 0.30
_RELAY_CHAIN_SPACING_FRAC = 0.46
_RELAY_ENDPOINT_FRAC = 0.78
_LEADER_ANGLE_SEP = 0.48


@dataclass(frozen=True)
class _MissionMetrics:
    coverage: float
    science: float
    lcc: float
    relay: float
    energy: float
    failures: float
    disconnected: float


class HERMESPolicy(ARESPolicy):
    """ARES tactical planner with an online Q-learning mission controller."""

    name = "hermes"

    def __init__(
        self,
        replan_interval: int = 8,
        learning_rate: float = _QL_ALPHA,
        discount: float = _QL_GAMMA,
    ) -> None:
        super().__init__(replan_interval=replan_interval)
        self._learning_rate = learning_rate
        self._discount = discount

        self._mode_idx: int = 0
        self._mode_distribution = np.ones(_N_MODES, dtype=np.float64) / _N_MODES
        self._mode_plays = np.zeros(_N_MODES, dtype=np.int32)
        self._q_table: dict[tuple[int, int, int, int, int, int], np.ndarray] = {}

        self._prev_state: tuple[int, int, int, int, int, int] | None = None
        self._prev_mode: int | None = None
        self._prev_metrics: _MissionMetrics | None = None
        self._last_reward: float = 0.0
        self._total_science: float = 1.0

    # Setup / failure handling
    def setup(self, terrain_map: TerrainMap, agents, rng) -> None:
        self._q_table = {}
        self._prev_state = None
        self._prev_mode = None
        self._prev_metrics = None
        self._mode_idx = 0
        self._mode_distribution = np.ones(_N_MODES, dtype=np.float64) / _N_MODES
        self._mode_plays = np.zeros(_N_MODES, dtype=np.int32)
        self._last_reward = 0.0
        self._total_science = max(
            sum(
                terrain_map.cell_at(x, y).science_value
                for x in range(terrain_map.width)
                for y in range(terrain_map.height)
                if terrain_map.cell_at(x, y).has_science_target
            ),
            1.0,
        )
        super().setup(terrain_map, agents, rng)
        self._apply_phase_weights("EXPLORE")

    def on_failure(self, event) -> None:
        super().on_failure(event)
        # A failure changes the transition model abruptly. Keep learned values,
        # but force the next decision to be made from the fresh post-failure
        # state rather than assigning the shock to the previous mode.
        self._prev_state = None
        self._prev_mode = None
        self._prev_metrics = None
        self._mode_idx = _MODES.index("RECOVER")

    # Main loop
    def compute(self, inp: PolicyInput):
        metrics = self._measure(inp)
        phase = self._phase_from_metrics(inp, metrics)

        if self._prev_state is not None and self._prev_mode is not None:
            self._update_q(metrics, inp)

        state = self._state_key(phase, metrics)
        self._mode_idx, self._mode_distribution = self._select_mode(state, phase, inp)
        self._mode_plays[self._mode_idx] += 1
        self._phase = phase
        self._apply_phase_weights(phase)

        output = super().compute(inp)

        # Cache the state/action that will be scored on the next tick after
        # the simulator applies this policy output.
        self._prev_state = state
        self._prev_mode = self._mode_idx
        self._prev_metrics = metrics
        return output

    # Mission phase and Q-learning
    def _determine_phase(self, inp: PolicyInput, active_mobile: list) -> str:
        return self._phase_from_metrics(inp, self._measure(inp))

    def _phase_from_metrics(self, inp: PolicyInput, metrics: _MissionMetrics) -> str:
        if metrics.disconnected > 0.0 or metrics.lcc < 0.32 or metrics.relay < 0.22:
            return "RECOVER"
        if metrics.coverage < _PHASE_EXPLORE_END:
            return "EXPLORE"
        if metrics.coverage < _PHASE_COLLECT_END:
            return "COLLECT"
        return "SWEEP"

    def _apply_phase_weights(self, phase: str) -> None:
        phase = phase if phase in _PHASE_MODE_WEIGHTS else "EXPLORE"
        mode = _MODES[self._mode_idx]
        w_info, w_cost, w_team, w_sci, w_crowd = _PHASE_MODE_WEIGHTS[phase][mode]
        self._w_info = float(w_info)
        self._w_cost = float(w_cost)
        self._w_team = float(w_team)
        self._w_sci = float(w_sci)
        self._w_crowd = float(w_crowd)

    def _measure(self, inp: PolicyInput) -> _MissionMetrics:
        active = [a for a in inp.agents if a.status == AgentStatus.ACTIVE]
        mobile = [a for a in active if a.agent_type != AgentType.RELAY]

        coverage = float(inp.terrain_map.coverage_fraction())
        science = (
            float(sum(a.science_collected for a in inp.agents)) / self._total_science
            if self._total_science > 0.0
            else 1.0
        )
        science = float(np.clip(science, 0.0, 1.0))

        if active:
            components = self._active_components(inp)
            lcc = max((len(c) for c in components), default=0) / len(active)
            energy = float(np.mean([a.energy / max(a.energy_budget, 1.0) for a in active]))
        else:
            lcc = 0.0
            energy = 0.0

        relay = self._relay_support_fraction(inp, mobile)
        failures = sum(1 for a in inp.agents if a.status == AgentStatus.FAILED)
        failure_frac = failures / max(len(inp.agents), 1)
        disconnected = (
            len(inp.engine_state.disconnected_agent_ids) / max(len(active), 1) if active else 0.0
        )
        return _MissionMetrics(
            coverage=coverage,
            science=science,
            lcc=float(lcc),
            relay=float(relay),
            energy=float(energy),
            failures=float(failure_frac),
            disconnected=float(disconnected),
        )

    def _relay_support_fraction(self, inp: PolicyInput, mobile: list) -> float:
        if not mobile:
            return 1.0
        relays = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type == AgentType.RELAY
        ]
        if not relays:
            return 0.0

        covered = 0
        relay_ids = {r.id for r in relays}
        for agent in mobile:
            if any(nb.id in relay_ids for nb in inp.comm_network.neighbours_of(agent)):
                covered += 1
                continue
            # fall back to Euclidean proximity for relays that will become
            # neighbours after the next communication update.
            for relay in relays:
                dx = agent.x - relay.x
                dy = agent.y - relay.y
                if dx * dx + dy * dy <= min(agent.comm_radius, relay.comm_radius) ** 2:
                    covered += 1
                    break
        return covered / len(mobile)

    def _state_key(
        self,
        phase: str,
        metrics: _MissionMetrics,
    ) -> tuple[int, int, int, int, int, int]:
        cov_bin = min(int(metrics.coverage * 5.0), 4)
        sci_bin = min(int(metrics.science * 4.0), 3)
        lcc_bin = 0 if metrics.lcc < 0.40 else (1 if metrics.lcc < 0.72 else 2)
        relay_bin = 0 if metrics.relay < 0.30 else (1 if metrics.relay < 0.65 else 2)
        pressure_bin = 1 if (metrics.failures > 0.0 or metrics.disconnected > 0.0) else 0
        return (
            _PHASE_TO_IDX.get(phase, _PHASE_TO_IDX["EXPLORE"]),
            cov_bin,
            sci_bin,
            lcc_bin,
            relay_bin,
            pressure_bin,
        )

    def _q_values(self, state: tuple[int, int, int, int, int, int]) -> np.ndarray:
        vals = self._q_table.get(state)
        if vals is None:
            vals = np.zeros(_N_MODES, dtype=np.float64)
            self._q_table[state] = vals
        return vals

    def _select_mode(
        self,
        state: tuple[int, int, int, int, int, int],
        phase: str,
        inp: PolicyInput,
    ) -> tuple[int, np.ndarray]:
        q = self._q_values(state)
        prior = _MODE_PRIOR.get(phase, _MODE_PRIOR["EXPLORE"]).copy()
        prior /= prior.sum()

        eps = _EPS_MIN + (_EPS_START - _EPS_MIN) * math.exp(-inp.step / _EPS_TAU)
        temp = max(
            _SOFTMAX_TEMP_MIN,
            _SOFTMAX_TEMP_START * math.exp(-inp.step / (1.6 * _EPS_TAU)),
        )
        shifted = (q - q.max()) / temp
        q_policy = np.exp(shifted)
        q_policy /= q_policy.sum()

        q_blend = 1.0 - math.exp(-inp.step / _Q_BLEND_TAU)
        learned = (1.0 - eps) * q_policy + eps / _N_MODES
        dist = (1.0 - q_blend) * prior + q_blend * learned

        # Hard safety gates: recovery and relay modes should win immediately
        # during communication collapse even if the Q table has not learned it.
        if phase == "RECOVER":
            dist[_MODES.index("RELAY")] += 0.12
            dist[_MODES.index("RECOVER")] += 0.18
        if state[4] == 0:
            dist[_MODES.index("RELAY")] += 0.04
        dist = np.clip(dist, 1e-6, None)
        dist /= dist.sum()

        mode_idx = int(inp.rng.choice(_N_MODES, p=dist))
        return mode_idx, dist

    def _update_q(self, metrics: _MissionMetrics, inp: PolicyInput) -> None:
        assert self._prev_state is not None
        assert self._prev_mode is not None
        assert self._prev_metrics is not None

        phase = self._phase_from_metrics(inp, metrics)
        next_state = self._state_key(phase, metrics)
        q_prev = self._q_values(self._prev_state)
        q_next = self._q_values(next_state)
        reward = self._reward(self._prev_metrics, metrics)
        reward = float(np.clip(reward, -_REWARD_CLIP, _REWARD_CLIP))
        self._last_reward = reward

        old = q_prev[self._prev_mode]
        target = reward + self._discount * float(np.max(q_next))
        q_prev[self._prev_mode] = old + self._learning_rate * (target - old)

    @staticmethod
    def _reward(prev: _MissionMetrics, curr: _MissionMetrics) -> float:
        d_cov = curr.coverage - prev.coverage
        d_sci = curr.science - prev.science
        d_lcc = curr.lcc - prev.lcc
        d_relay = curr.relay - prev.relay
        d_energy_loss = max(0.0, prev.energy - curr.energy)

        reward = 230.0 * d_cov + 170.0 * d_sci + 20.0 * d_lcc + 10.0 * d_relay - 7.0 * d_energy_loss
        for threshold in (0.80, 0.90, 0.95):
            if prev.coverage < threshold <= curr.coverage:
                reward += 2.5
        if curr.lcc < 0.50:
            reward -= 1.8
        if curr.relay < 0.45:
            reward -= 1.2
        return reward

    # Tactical utility shaping
    def _utility(self, agent, fr, inp: PolicyInput, peer_claims) -> float:
        base = super()._utility(agent, fr, inp, peer_claims)
        if not math.isfinite(base):
            return base

        mode = _MODES[self._mode_idx]
        target_r = self._home_distance(fr.x, fr.y)
        current_r = self._home_distance(agent.x, agent.y)
        radial_progress = max(0.0, target_r - current_r) / max(self._max_radius, 1.0)
        radial_abs = target_r / max(self._max_radius, 1.0)
        sector = self._sector_alignment(agent, fr.x, fr.y)
        connectivity_risk = self._connectivity_risk(agent, fr, inp)
        relay_support = self._relay_corridor_support(fr.x, fr.y, inp)
        dist = abs(agent.x - fr.x) + abs(agent.y - fr.y)

        bonus = 0.0
        if mode == "EXPAND":
            bonus += _EXPAND_RADIAL_BONUS * (0.65 * radial_progress + 0.35 * radial_abs)
            bonus += _EXPAND_SECTOR_BONUS * sector
        elif mode == "SCIENCE":
            if agent.agent_type == AgentType.ROVER and fr.science_value > 0:
                bonus += _SCIENCE_MODE_BONUS * fr.science_value / (1.0 + 0.08 * dist)
            bonus -= 0.35 * connectivity_risk
        elif mode == "RELAY":
            bonus += _RELAY_SUPPORT_BONUS * relay_support
            bonus -= 0.85 * connectivity_risk
            bonus += 8.0 * sector
        elif mode == "RECOVER":
            bonus += _RECOVERY_SUPPORT_BONUS * relay_support
            bonus -= 1.25 * connectivity_risk
            if fr.science_value > 0 and relay_support > 0.0:
                bonus += 35.0 * fr.science_value / (1.0 + 0.10 * dist)
        elif mode == "SWEEP":
            if agent.agent_type == AgentType.ROVER and fr.science_value > 0:
                bonus += _SWEEP_SCIENCE_BONUS * fr.science_value / (1.0 + 0.05 * dist)
            bonus -= 8.0 * radial_progress

        energy_ratio = agent.energy / max(agent.energy_budget, 1.0)
        return base + bonus * (0.45 + 0.55 * energy_ratio)

    def _relay_corridor_support(self, x: int, y: int, inp: PolicyInput) -> float:
        support_points: list[tuple[int, int]] = []
        support_points.extend(
            (r.x, r.y)
            for r in inp.agents
            if r.status == AgentStatus.ACTIVE and r.agent_type == AgentType.RELAY
        )
        support_points.extend(self._relay_targets.values())
        if not support_points:
            return 0.0
        nearest = min(abs(x - sx) + abs(y - sy) for sx, sy in support_points)
        radius = 32.0
        return max(0.0, 1.0 - nearest / radius)

    # Relay planning
    def _select_relay_leaders(
        self,
        mobile: list,
        inp: PolicyInput,
        n_relays: int,
    ) -> list:
        relays = [
            a
            for a in inp.agents
            if a.status == AgentStatus.ACTIVE and a.agent_type == AgentType.RELAY
        ]
        relay_ids = {r.id for r in relays}

        scored: list[tuple[float, object]] = []
        for agent in mobile:
            goal = self._assignments.get(agent.id)
            gx, gy = goal if goal is not None else (agent.x, agent.y)
            goal_radius = self._home_distance(gx, gy)
            agent_radius = self._home_distance(agent.x, agent.y)
            pending = len(getattr(agent, "_pending_observations", []))
            disconnect = inp.engine_state.steps_disconnected.get(agent.id, 0)
            has_relay = any(nb.id in relay_ids for nb in inp.comm_network.neighbours_of(agent))
            unsupported = 0.0 if has_relay else 1.0
            science_load = sum(
                val for val in self._known_science.get(agent.id, {}).values() if val > 0.0
            )
            role_bonus = 18.0 if agent.agent_type == AgentType.SCOUT else 8.0
            mode_bonus = 0.0
            if _MODES[self._mode_idx] in {"RELAY", "RECOVER"}:
                mode_bonus += 10.0 + 0.35 * disconnect + 8.0 * unsupported
            if goal_radius < 10.0 and disconnect == 0 and has_relay:
                mode_bonus -= 15.0

            score = (
                0.70 * goal_radius
                + 0.35 * agent_radius
                + _RELAY_PENDING_WEIGHT * pending
                + _RELAY_DISCONNECT_WEIGHT * disconnect
                + _RELAY_UNSUPPORTED_BONUS * unsupported
                + _RELAY_SCIENCE_BONUS * min(science_load / 20.0, 1.0)
                + role_bonus
                + mode_bonus
            )
            scored.append((score, agent))

        scored.sort(key=lambda item: item[0], reverse=True)
        leaders: list = []
        leader_angles: list[float] = []
        for score, agent in scored:
            if score <= 0.0:
                continue
            angle = self._bearing_from_home(agent.x, agent.y)
            if all(
                abs(self._angle_diff(angle, used)) >= _LEADER_ANGLE_SEP for used in leader_angles
            ):
                leaders.append(agent)
                leader_angles.append(angle)
            if len(leaders) >= n_relays:
                break

        for _, agent in scored:
            if len(leaders) >= min(n_relays, len(scored)):
                break
            if agent not in leaders:
                leaders.append(agent)
        return leaders

    def _relay_support_point(
        self,
        relay,
        leader,
        rank: int,
        inp: PolicyInput,
    ) -> tuple[int, int]:
        goal = self._assignments.get(leader.id)
        if goal is None:
            fx, fy = float(leader.x), float(leader.y)
        else:
            fx = (1.0 - _RELAY_GOAL_BLEND) * float(leader.x) + _RELAY_GOAL_BLEND * goal[0]
            fy = (1.0 - _RELAY_GOAL_BLEND) * float(leader.y) + _RELAY_GOAL_BLEND * goal[1]

        hx, hy = self._home
        vx, vy = hx - fx, hy - fy
        dist = max(math.hypot(vx, vy), 1.0)
        ux, uy = vx / dist, vy / dist

        endpoint_range = max(2.0, min(float(leader.comm_radius), float(relay.comm_radius)))
        chain_spacing = max(
            endpoint_range * 1.7,
            relay.comm_radius * _RELAY_CHAIN_SPACING_FRAC,
        )
        offset = endpoint_range * _RELAY_ENDPOINT_FRAC + rank * chain_spacing
        offset = min(offset, dist)
        tx = int(round(fx + ux * offset))
        ty = int(round(fy + uy * offset))

        pos = self._nearest_passable(tx, ty, inp.terrain_map, ground=True, search_radius=8)
        if pos is not None:
            return pos
        return relay.x, relay.y

    # Introspection accessors used by the visualiser
    def get_arm(self) -> int:
        return int(self._mode_idx)

    def get_arm_name(self) -> str:
        return _MODES[self._mode_idx]

    def get_arm_distribution(self) -> np.ndarray:
        return self._mode_distribution.copy()

    def get_arm_plays(self) -> np.ndarray:
        return self._mode_plays.copy()

    def get_q_table_size(self) -> int:
        return len(self._q_table)

    def get_last_reward(self) -> float:
        return float(self._last_reward)
