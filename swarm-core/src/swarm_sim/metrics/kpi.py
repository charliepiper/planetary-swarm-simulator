r"""
KPI Tracker

Records all six Key Performance Indicators defined in the methodology:

    C(t) Coverage Rate - fraction of explorable cells explored
    T_o Time to Coverage - step at which α ∈ {0.80, 0.90, 0.95}
    η Exploration Efficiency - unique cells / total distance
    M̄(t) Comm Overhead - cumulative messages / agent
    Φ(f) Fault Tolerance Index - coverage(f) / coverage(f=0)
    S Scientific Return - weighted sum of discovered targets


The tracker also records signals that quantify how well-informed each
agent really is, given the comm graph:

    B_mean(t)   Mean per-agent belief coverage - average fraction of explorable
                cells held in any single agent's belief
    B_min(t)    Min per-agent belief coverage - most-isolated agent's view
    L(t)        LCC fraction -  size of the largest connected
                component / number of active agents
    K(t)        Comm-graph connectivit -  fraction of agents reachable
                from a representative (proxy for swarm cohesion)


"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..agents.base import AgentStatus

if TYPE_CHECKING:
    from ..agents.base import BaseAgent
    from ..comms.network import CommNetwork
    from ..engine.constraint import EngineState
    from ..terrain.map import TerrainMap


class KPITracker:
    def __init__(
        self,
        terrain_map: "TerrainMap",
        agents: list["BaseAgent"],
        comm_network: "CommNetwork",
        coverage_thresholds: list[float] = (0.80, 0.90, 0.95),
        baseline_coverage: float | None = None,
    ) -> None:
        self._terrain = terrain_map
        self._agents = agents
        self._comm = comm_network
        self._thresholds = sorted(coverage_thresholds)
        self._baseline = baseline_coverage

        # Time-series used by plotting and exports.
        self._coverage_log: dict[int, float] = {}
        self._efficiency_log: dict[int, float] = {}
        self._comm_log: dict[int, float] = {}

        # per-agent knowledge and connectivity diagnostics.
        self._belief_mean_log: dict[int, float] = {}
        self._belief_min_log: dict[int, float] = {}
        self._lcc_frac_log: dict[int, float] = {}

        # first step at which each coverage threshold was reached.
        self._threshold_steps: dict[float, int] = {t: -1 for t in self._thresholds}

        # rolling distance accumulator for efficiency.
        self._total_distance: float = 0.0
        self._prev_distances: dict[int, float] = {a.id: a.total_distance for a in agents}

        self.final_coverage: float = 0.0

    def record(self, step: int, eng_state: "EngineState") -> None:
        """Snapshot the current metrics."""
        cov = self._terrain.coverage_fraction()
        self._coverage_log[step] = cov

        for threshold in self._thresholds:
            if self._threshold_steps[threshold] < 0 and cov >= threshold:
                self._threshold_steps[threshold] = step

        # exploration efficiency is based on cells found per unit distance.
        delta_dist = 0.0
        for agent in self._agents:
            prev = self._prev_distances.get(agent.id, 0.0)
            delta_dist += agent.total_distance - prev
            self._prev_distances[agent.id] = agent.total_distance
        self._total_distance += delta_dist

        self._efficiency_log[step] = self.current_efficiency()
        self._comm_log[step] = self._comm.messages_per_agent()

        b_mean, b_min = self._belief_coverage_stats()
        self._belief_mean_log[step] = b_mean
        self._belief_min_log[step] = b_min
        self._lcc_frac_log[step] = self._lcc_fraction()

    def finalise(self) -> None:
        self.final_coverage = self._terrain.coverage_fraction()

    def current_efficiency(self) -> float:
        """Unique cells explored / total distance travelled across all agents."""
        total_explored = sum(a.cells_explored for a in self._agents)
        dist = sum(a.total_distance for a in self._agents)
        if dist < 1e-6:
            return 0.0
        return total_explored / dist

    def time_to_threshold(self, threshold: float) -> int:
        """Step at which coverage first reached `threshold`, or -1 if not reached."""
        return self._threshold_steps.get(threshold, -1)

    def exploration_efficiency(self) -> float:
        return self.current_efficiency()

    def comm_overhead(self) -> float:
        """Final cumulative messages per agent."""
        return self._comm.messages_per_agent()

    def fault_tolerance(self, no_failure_coverage: float | None = None) -> float:
        """Coverage ratio against the matching no-failure run."""
        baseline = no_failure_coverage if no_failure_coverage is not None else self._baseline
        if baseline is None or baseline <= 0:
            return 0.0
        return self.final_coverage / baseline

    def set_baseline_coverage(self, baseline: float) -> None:
        """Inject the f=0 baseline coverage post-construction (used by the
        experiment runner when the baseline is computed lazily)."""
        self._baseline = baseline

    def scientific_return(self) -> float:
        """Total science value collected by all agents."""
        return sum(a.science_collected for a in self._agents)

    # Time-series accessors for plotting
    def coverage_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._coverage_log)
        return steps, [self._coverage_log[s] for s in steps]

    def efficiency_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._efficiency_log)
        return steps, [self._efficiency_log[s] for s in steps]

    def comm_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._comm_log)
        return steps, [self._comm_log[s] for s in steps]

    def belief_mean_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._belief_mean_log)
        return steps, [self._belief_mean_log[s] for s in steps]

    def belief_min_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._belief_min_log)
        return steps, [self._belief_min_log[s] for s in steps]

    def lcc_fraction_series(self) -> tuple[list[int], list[float]]:
        steps = sorted(self._lcc_frac_log)
        return steps, [self._lcc_frac_log[s] for s in steps]

    # Diagnostic computations.
    def _belief_coverage_stats(self) -> tuple[float, float]:
        """Return mean and minimum belief coverage over active agents."""
        n_explorable = max(self._terrain.n_explorable, 1)
        coverages: list[float] = []
        for agent in self._agents:
            if agent.status != AgentStatus.ACTIVE or agent.belief is None:
                continue
            known_count = int(agent.belief._known.sum())
            coverages.append(known_count / n_explorable)
        if not coverages:
            return 0.0, 0.0
        return float(np.mean(coverages)), float(np.min(coverages))

    def _lcc_fraction(self) -> float:
        """Largest connected component size divided by active agent count."""
        active = [a for a in self._agents if a.status == AgentStatus.ACTIVE]
        if not active:
            return 0.0
        active_ids = {a.id for a in active}
        unseen = set(active_ids)
        biggest = 0
        id_to_agent = {a.id: a for a in active}
        while unseen:
            seed = id_to_agent[next(iter(unseen))]
            comp_size = 0
            stack = [seed]
            local_seen = {seed.id}
            while stack:
                cur = stack.pop()
                if cur.id not in active_ids:
                    continue
                comp_size += 1
                for nb in self._comm.neighbours_of(cur):
                    if nb.id in active_ids and nb.id not in local_seen:
                        local_seen.add(nb.id)
                        stack.append(nb)
            unseen -= local_seen
            if comp_size > biggest:
                biggest = comp_size
        return biggest / len(active)

    def summary_dict(self) -> dict:
        b_mean_steps, b_mean_vals = self.belief_mean_series()
        b_min_steps, b_min_vals = self.belief_min_series()
        lcc_steps, lcc_vals = self.lcc_fraction_series()
        return {
            "final_coverage": self.final_coverage,
            "time_to_80": self.time_to_threshold(0.80),
            "time_to_90": self.time_to_threshold(0.90),
            "time_to_95": self.time_to_threshold(0.95),
            "exploration_eff": self.exploration_efficiency(),
            "comm_overhead": self.comm_overhead(),
            "scientific_return": self.scientific_return(),
            "fault_tolerance": self.fault_tolerance(),
            "belief_mean_final": b_mean_vals[-1] if b_mean_vals else 0.0,
            "belief_min_final": b_min_vals[-1] if b_min_vals else 0.0,
            "lcc_frac_mean": float(np.mean(lcc_vals)) if lcc_vals else 0.0,
            "lcc_frac_final": lcc_vals[-1] if lcc_vals else 0.0,
        }
