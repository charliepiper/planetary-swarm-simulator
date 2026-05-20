r"""
Layer 4 — Constraint Engine

Applies physical constraints that are shared across ALL algorithms:
    - Energy depletion per step (wt-scaled movement costs are in the agents)
    - Failure injection at predetermined fractions
    - Failure detection delay and task reallocation signalling
    - Timestep management

The engine does NOT make any coordination decisions.  It only applies
state transitions and emits events that the policy layer can react to.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..agents.base import AgentStatus, AgentType

if TYPE_CHECKING:
    from ..agents.base import BaseAgent
    from ..comms.network import CommNetwork


@dataclass
class FailureEvent:
    """Failure details passed to policies."""

    step: int
    failed_agent_ids: list[int]
    fraction: float


@dataclass
class EngineState:
    """Small state snapshot exposed to policies each step."""

    step: int
    active_agents: int
    inactive_agents: int
    failed_agents: int
    pending_failure_events: list[FailureEvent] = field(default_factory=list)
    reallocation_triggered: bool = False
    disconnected_agent_ids: set[int] = field(default_factory=set)
    steps_disconnected: dict[int, int] = field(default_factory=dict)
    lcc_centroid: tuple[int, int] | None = (
        None  # Centroid of the largest connected component, used for debugging right now
    )
    lcc_positions: list[tuple[int, int]] = field(default_factory=list)


class ConstraintEngine:
    """
    Controls the simulation clock and applies failure injection.

    Parameters
    ----------
    agents: all agents for this run (mutable)
    max_steps: hard stop for the simulation
    failure_rate: fraction f in [0, 1] of agents to remove
    failure_step: step at which failures are injected (default: 25 % in)
    detect_delay: steps before surviving agents are notified
    rng: reproducible random generator
    on_failure_callback: optional hook for the simulator to call on detection
    """

    def __init__(
        self,
        agents: list["BaseAgent"],
        max_steps: int = 2000,
        failure_rate: float = 0.0,
        failure_step: int | None = None,
        detect_delay: int = 10,
        rng: np.random.Generator | None = None,
        on_failure_callback: Callable[[FailureEvent], None] | None = None,
        comm_network: "CommNetwork | None" = None,
        connectivity_tolerance: int | dict[str, int] = 20,
    ) -> None:
        self._agents = agents
        self.max_steps = max_steps
        self.failure_rate = failure_rate
        self.detect_delay = detect_delay
        self._rng = rng or np.random.default_rng()
        self._on_failure = on_failure_callback
        self._comm_network = comm_network
        # Resolve per-role tolerance lookup. Scalar -> uniform across all
        if isinstance(connectivity_tolerance, dict):
            self._tol_by_type = {
                AgentType.ROVER: int(connectivity_tolerance.get("rover", 20)),
                AgentType.SCOUT: int(connectivity_tolerance.get("scout", 60)),
                AgentType.RELAY: int(connectivity_tolerance.get("relay", 40)),
            }
        else:
            t = int(connectivity_tolerance)
            self._tol_by_type = {
                AgentType.ROVER: t,
                AgentType.SCOUT: t,
                AgentType.RELAY: t,
            }
        self.connectivity_tolerance = connectivity_tolerance

        # schedule injection step at 25 % of the run if config is broken, should be step 100
        self._failure_step: int = failure_step if failure_step is not None else (max_steps // 4)

        # runtime state
        self.current_step: int = 0
        self._injected: bool = False
        self._pending_events: list[tuple[int, FailureEvent]] = []  # (detect_at, event)
        self._delivered_events: list[FailureEvent] = []

        # connectivity tracking: consecutive steps each agent has spent
        # outside the swarm's largest connected component.
        self._steps_disconnected: dict[int, int] = {a.id: 0 for a in agents}

    # Main API
    def advance(self) -> EngineState:
        """
        Advance the simulation by one step.
        Returns an EngineState snapshot for the policy / metrics layers.
        """
        self.current_step += 1

        if not self._injected and self.failure_rate > 0:
            if self.current_step >= self._failure_step:
                self._inject_failures()

        # check pending failure detection deliveries
        newly_delivered: list[FailureEvent] = []
        still_pending: list[tuple[int, FailureEvent]] = []
        for detect_at, event in self._pending_events:
            if self.current_step >= detect_at:
                newly_delivered.append(event)
                self._delivered_events.append(event)
                if self._on_failure:
                    self._on_failure(event)
            else:
                still_pending.append((detect_at, event))
        self._pending_events = still_pending

        counts = self._count_statuses()
        disconnected_ids, lcc_centroid, lcc_positions = self._update_connectivity()
        return EngineState(
            step=self.current_step,
            active_agents=counts["active"],
            inactive_agents=counts["inactive"],
            failed_agents=counts["failed"],
            pending_failure_events=newly_delivered,
            reallocation_triggered=len(newly_delivered) > 0,
            disconnected_agent_ids=disconnected_ids,
            steps_disconnected=dict(self._steps_disconnected),
            lcc_centroid=lcc_centroid,
            lcc_positions=lcc_positions,
        )

    def is_done(self) -> bool:
        return self.current_step >= self.max_steps

    def reset(
        self,
        failure_rate: float | None = None,
        failure_step: int | None = None,
    ) -> None:
        """Reset for a new run (agents are reset separately by the simulator)."""
        self.current_step = 0
        self._injected = False
        self._pending_events.clear()
        self._delivered_events.clear()
        self._steps_disconnected = {a.id: 0 for a in self._agents}
        if failure_rate is not None:
            self.failure_rate = failure_rate
        if failure_step is not None:
            self._failure_step = failure_step
        elif failure_rate is not None:
            self._failure_step = self.max_steps // 4

    # Failure injection
    def _inject_failures(self) -> None:
        """Permanently remove a random subset of active agents."""
        active = [a for a in self._agents if a.status == AgentStatus.ACTIVE]
        n_fail = math.floor(len(active) * self.failure_rate)
        if n_fail == 0:
            self._injected = True
            return

        chosen = list(self._rng.choice(len(active), size=n_fail, replace=False))
        failed_ids: list[int] = []
        for idx in chosen:
            agent = active[idx]
            agent.mark_failed()
            failed_ids.append(agent.id)

        event = FailureEvent(
            step=self.current_step,
            failed_agent_ids=failed_ids,
            fraction=self.failure_rate,
        )
        # schedule detection after the delay
        self._pending_events.append((self.current_step + self.detect_delay, event))
        self._injected = True

    # Connectivity tracking (Option B: realism of planetary comms)
    def _update_connectivity(
        self,
    ) -> tuple[set[int], tuple[int, int] | None, list[tuple[int, int]]]:
        """
        Maintain per-agent `steps_disconnected` based on whether the agent
        sits in the swarm's largest connected component. Returns:
          - set of agent IDs whose streak exceeds `connectivity_tolerance`
            (the simulator drifts these agents back toward contact)
          - centroid (x, y) of the LCC, used as the return-to-contact anchor
        """
        if self._comm_network is None:
            return set(), None, []

        active = [a for a in self._agents if a.status == AgentStatus.ACTIVE]
        if not active:
            return set(), None, []

        # BFS over neighbour edges to find connected components.
        id_map = {a.id: a for a in active}
        visited: set[int] = set()
        components: list[set[int]] = []
        for a in active:
            if a.id in visited:
                continue
            comp: set[int] = set()
            q: deque[int] = deque([a.id])
            visited.add(a.id)
            while q:
                cur = q.popleft()
                comp.add(cur)
                cur_agent = id_map.get(cur)
                if cur_agent is None:
                    continue
                for nb in self._comm_network.neighbours_of(cur_agent):
                    if nb.id in id_map and nb.id not in visited:
                        visited.add(nb.id)
                        q.append(nb.id)
            components.append(comp)

        lcc = max(components, key=len) if components else set()

        # LCC positions + centroid - anchors for return-to-contact drift.
        if lcc:
            lcc_positions = [(id_map[i].x, id_map[i].y) for i in lcc]
            xs = [p[0] for p in lcc_positions]
            ys = [p[1] for p in lcc_positions]
            centroid = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
        else:
            lcc_positions = []
            centroid = None

        disconnected: set[int] = set()
        for a in self._agents:
            if a.status != AgentStatus.ACTIVE:
                self._steps_disconnected[a.id] = 0
                continue
            if a.id in lcc:
                self._steps_disconnected[a.id] = 0
            else:
                self._steps_disconnected[a.id] = self._steps_disconnected.get(a.id, 0) + 1
                tol = self._tol_by_type.get(a.agent_type, 20)
                if self._steps_disconnected[a.id] > tol:
                    disconnected.add(a.id)
        return disconnected, centroid, lcc_positions

    # Helpers
    def _count_statuses(self) -> dict[str, int]:
        counts = {"active": 0, "inactive": 0, "failed": 0}
        for a in self._agents:
            if a.status == AgentStatus.ACTIVE:
                counts["active"] += 1
            elif a.status == AgentStatus.INACTIVE:
                counts["inactive"] += 1
            else:
                counts["failed"] += 1
        return counts

    @property
    def n_active(self) -> int:
        return sum(1 for a in self._agents if a.status == AgentStatus.ACTIVE)
