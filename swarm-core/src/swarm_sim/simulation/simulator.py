r"""
Simulation Orchestrator

Combines the five layers (comms, agents, algorithms, engine and metrics) together into a single run.

Usage::

    from swarm_sim.simulation import Simulator
    result = Simulator.from_config().run(
        algorithm="adaptive_frontier",
        terrain_profile="rocky_highland",
        n_agents=50,
        failure_rate=0.2,
        seed=42,
    )
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..agents.base import Action, AgentStatus, AgentType
from ..agents.factory import create_swarm
from ..algorithms import REGISTRY
from ..algorithms.base import BasePolicy, PolicyInput
from ..comms.network import CommNetwork
from ..engine.constraint import ConstraintEngine
from ..metrics.kpi import KPITracker
from ..terrain.generator import TerrainGenerator
from ..terrain.map import TerrainMap
from ..terrain.real_loader import REGIONS, RealTerrainLoader

# keep the public terrain profile names stable for both real and procedural maps.
_PROFILE_TO_REGION = {
    "open_plain": "elysium_planitia",
    "rocky_highland": "jezero_crater",
    "crater_complex": "terra_cimmeria",
}

CORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = CORE_ROOT / "config" / "default.yaml"


@dataclass
class SimulationResult:
    """All outputs from a single simulation run."""

    algorithm: str
    terrain_profile: str
    n_agents: int
    failure_rate: float
    seed: int
    max_steps: int

    # swarm composition used for the run.
    composition_label: str = "default"
    rover_fraction: float = 0.0
    scout_fraction: float = 0.0
    relay_fraction: float = 0.0
    n_rovers: int = 0
    n_scouts: int = 0
    n_relays: int = 0

    # KPI time series (length = steps actually executed)
    steps: list[int] = field(default_factory=list)
    coverage_series: list[float] = field(default_factory=list)
    comm_series: list[float] = field(default_factory=list)
    efficiency_series: list[float] = field(default_factory=list)
    active_agents: list[int] = field(default_factory=list)
    science_series: list[float] = field(default_factory=list)
    belief_mean_series: list[float] = field(default_factory=list)
    belief_min_series: list[float] = field(default_factory=list)
    lcc_frac_series: list[float] = field(default_factory=list)

    # s ummary metrics
    final_coverage: float = 0.0
    time_to_80: int = -1
    time_to_90: int = -1
    time_to_95: int = -1
    exploration_eff: float = 0.0
    comm_overhead: float = 0.0
    fault_tolerance: float = 0.0
    scientific_return: float = 0.0

    # decentralisation diagnostics
    belief_mean_final: float = 0.0
    belief_min_final: float = 0.0
    lcc_frac_mean: float = 0.0
    lcc_frac_final: float = 0.0

    # Wallclock
    elapsed_seconds: float = 0.0


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class Simulator:
    """
    Main simulation runner.  One Simulator instance can run multiple
    configurations in sequence. The terrain map is rebuilt for each run.
    """

    def __init__(self, config: dict) -> None:
        self._cfg = config

    @classmethod
    def from_config(cls, config_path: str | Path = DEFAULT_CONFIG) -> "Simulator":
        config_path = Path(config_path)
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}

        if config_path.resolve() != DEFAULT_CONFIG.resolve():
            with open(DEFAULT_CONFIG, "r") as f:
                base_cfg = yaml.safe_load(f) or {}
            cfg = _deep_merge(base_cfg, cfg)
        return cls(cfg)

    @classmethod
    def from_dict(cls, config: dict) -> "Simulator":
        return cls(config)

    # Public run API
    def run(
        self,
        algorithm: str = "adaptive_frontier",
        terrain_profile: str | None = None,
        n_agents: int | None = None,
        failure_rate: float | None = None,
        seed: int | None = None,
        max_steps: int | None = None,
        on_step_callback: Any = None,  # callable(step, terrain_map, agents) or None
        baseline_coverage: float | None = None,  # f=0 reference for phi(f)
        composition: dict[str, float] | None = None,
        composition_label: str | None = None,
    ) -> SimulationResult:
        """
        Execute one complete simulation run and return a SimulationResult.

        Parameters
        ----------
        algorithm        : name from REGISTRY
        terrain_profile  : override config profile
        n_agents         : override config total_agents
        failure_rate     : override config failure rate (0-1)
        seed             : random seed (overrides config)
        max_steps        : override config max_steps
        on_step_callback : optional per-step hook (used by the live renderer)
        composition      : optional rover/scout/relay fraction override
        """
        cfg = self._cfg
        t_start = time.perf_counter()

        # --- Parameter resolution (kwargs override config) ---
        profile = terrain_profile or cfg["terrain"]["profile"]
        total_agents = n_agents or cfg["agents"]["total_agents"]
        f_rate = failure_rate if failure_rate is not None else 0.0
        run_seed = seed if seed is not None else cfg["terrain"]["seed"]
        steps = max_steps or cfg["engine"]["max_steps"]

        rng = np.random.default_rng(run_seed)

        # terrain
        use_real = cfg["terrain"].get("use_real", True)
        region = _PROFILE_TO_REGION.get(profile, profile)
        grid_w = cfg["terrain"]["grid_width"]
        grid_h = cfg["terrain"]["grid_height"]
        sci_density = cfg["terrain"]["science_target_density"]
        sci_range = tuple(cfg["terrain"]["science_target_value_range"])

        if use_real and region in REGIONS:
            loader = RealTerrainLoader(width=grid_w, height=grid_h, seed=run_seed)
            terrain_map: TerrainMap = loader.load(
                region,
                science_density=sci_density,
                science_value_range=sci_range,
            )
        else:
            gen = TerrainGenerator(width=grid_w, height=grid_h, seed=run_seed)
            terrain_map = gen.generate(
                profile,
                science_density=sci_density,
                science_value_range=sci_range,
            )

        # agents.
        comp = composition or cfg["agents"]["composition"]
        if algorithm == "single_rover":
            total_agents = 1
            rover_frac, scout_frac, relay_frac = 1.0, 0.0, 0.0
            comp_label = "single_rover"
            engine_failure_rate = 1.0 if f_rate > 0.0 else 0.0
        else:
            rover_frac = comp["rover_fraction"]
            scout_frac = comp["scout_fraction"]
            relay_frac = comp["relay_fraction"]
            comp_label = composition_label or comp.get("label", "default")
            engine_failure_rate = f_rate
        agents = create_swarm(
            total_agents=total_agents,
            rover_fraction=rover_frac,
            scout_fraction=scout_frac,
            relay_fraction=relay_frac,
            terrain_map=terrain_map,
            rover_cfg=cfg["agents"]["rover"],
            scout_cfg=cfg["agents"]["scout"],
            relay_cfg=cfg["agents"]["relay"],
            rng=rng,
            recharge_steps=cfg["engine"]["energy_recharge_steps"],
        )
        n_rovers = sum(1 for a in agents if a.agent_type == AgentType.ROVER)
        n_scouts = sum(1 for a in agents if a.agent_type == AgentType.SCOUT)
        n_relays = sum(1 for a in agents if a.agent_type == AgentType.RELAY)

        # communication
        comm_network = CommNetwork(
            agents=agents,
            terrain_map=terrain_map,
            buffer_size=cfg["communication"]["message_buffer_size"],
            relay_ttl=cfg["communication"]["relay_ttl"],
        )

        # constraint engine
        engine = ConstraintEngine(
            agents=agents,
            max_steps=steps,
            failure_rate=engine_failure_rate,
            failure_step=cfg["engine"].get("failure_step"),
            detect_delay=cfg["engine"]["detect_failure_delay"],
            rng=rng,
            comm_network=comm_network,
            connectivity_tolerance=cfg["communication"].get("connectivity_tolerance", 20),
        )

        # coordination policy
        if algorithm not in REGISTRY:
            raise ValueError(f"Unknown algorithm '{algorithm}'. Available: {list(REGISTRY)}")
        policy: BasePolicy = REGISTRY[algorithm]()
        policy.setup(terrain_map, agents, rng)

        # metrics
        kpi = KPITracker(
            terrain_map=terrain_map,
            agents=agents,
            comm_network=comm_network,
            coverage_thresholds=cfg["metrics"]["coverage_thresholds"],
            baseline_coverage=baseline_coverage,
        )

        # --- Simulation Loop ---
        result = SimulationResult(
            algorithm=algorithm,
            terrain_profile=profile,
            n_agents=total_agents,
            failure_rate=f_rate,
            seed=run_seed,
            max_steps=steps,
            composition_label=comp_label,
            rover_fraction=float(rover_frac),
            scout_fraction=float(scout_frac),
            relay_fraction=float(relay_frac),
            n_rovers=n_rovers,
            n_scouts=n_scouts,
            n_relays=n_relays,
        )

        # day/night cycle parameters
        ec = cfg.get("energy_cycle", {})
        _day_period = ec.get("day_night_period", 200)
        _day_fraction = ec.get("day_fraction", 0.6)

        while not engine.is_done():
            # communication update runs first so the engine's connectivity
            # check sees neighbour lists that reflect the current positions.
            comm_network.update(engine.current_step + 1)

            eng_state = engine.advance()
            step = eng_state.step

            # solar multiplier: 1.0 during day, 0.0 during night
            solar_mult = 1.0 if (step % _day_period) / _day_period < _day_fraction else 0.0

            # notify policy of failure events
            if eng_state.reallocation_triggered:
                policy.on_failure(eng_state)

            # policy computes next actions
            policy_input = PolicyInput(
                step=step,
                agents=agents,
                terrain_map=terrain_map,
                comm_network=comm_network,
                engine_state=eng_state,
                rng=rng,
            )
            actions = policy.compute(policy_input)

            for agent in agents:
                if agent.status == AgentStatus.FAILED:
                    continue
                action = actions.get(agent.id) or Action.wait()
                agent.step(action, terrain_map, step, solar_mult)
                # multi-step movement: fast agents (speed > 1) take extra
                # move sub-steps per tick.  sub_step_move() only applies
                # the movement cost - no double-counted recharge or idle drain.
                if action.is_move() and agent.status == AgentStatus.ACTIVE:
                    for _ in range(getattr(agent, "speed", 1) - 1):
                        if agent.status != AgentStatus.ACTIVE:
                            break
                        agent.sub_step_move(action.dx, action.dy, terrain_map)

            # record KPIs
            kpi.record(step, eng_state)
            cov = terrain_map.coverage_fraction()
            result.steps.append(step)
            result.coverage_series.append(cov)
            result.comm_series.append(comm_network.messages_per_agent())
            result.efficiency_series.append(kpi.current_efficiency())
            result.active_agents.append(eng_state.active_agents)
            result.science_series.append(sum(a.science_collected for a in agents))

            # early stop only at true 100 % coverage (all explorable cells visited)
            if cov >= 1.0:
                break

            # optional external hook (visualiser)
            if on_step_callback is not None:
                on_step_callback(step, terrain_map, agents, comm_network)

        # finalise KPIs
        kpi.finalise()
        result.final_coverage = kpi.final_coverage
        result.time_to_80 = kpi.time_to_threshold(0.80)
        result.time_to_90 = kpi.time_to_threshold(0.90)
        result.time_to_95 = kpi.time_to_threshold(0.95)
        result.exploration_eff = kpi.exploration_efficiency()
        result.comm_overhead = kpi.comm_overhead()
        result.scientific_return = kpi.scientific_return()
        result.fault_tolerance = kpi.fault_tolerance()

        # decentralisation diagnostics
        _, b_mean = kpi.belief_mean_series()
        _, b_min = kpi.belief_min_series()
        _, lcc = kpi.lcc_fraction_series()
        result.belief_mean_series = list(b_mean)
        result.belief_min_series = list(b_min)
        result.lcc_frac_series = list(lcc)
        summary = kpi.summary_dict()
        result.belief_mean_final = summary["belief_mean_final"]
        result.belief_min_final = summary["belief_min_final"]
        result.lcc_frac_mean = summary["lcc_frac_mean"]
        result.lcc_frac_final = summary["lcc_frac_final"]

        result.elapsed_seconds = time.perf_counter() - t_start
        return result
