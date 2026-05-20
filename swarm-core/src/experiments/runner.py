"""
Experiment Runner
==================
Executes the full factorial experimental design from Section 3.5.

Variables:
  Swarm size:    N ∈ {1, 5, 10, 25, 50, 100, 200}
  Terrain:       {open_plain, rocky_highland, crater_complex}
  Failure rate:  f ∈ {0.0, 0.1, 0.2, 0.3, 0.5}
  Algorithm:     {single_rover, greedy_nearest, aco, market, ares, hermes}
  Repeats:       30 per combination

Results are saved incrementally to CSV so a crashed run can be resumed.

Usage::

    python -m experiments.run_experiments               # full run
    python -m experiments.run_experiments --quick       # 3 repeats, small swarms
    python -m experiments.run_experiments --resume      # skip done conditions

Output::
    results/raw_results.csv
    results/summary.csv
"""

from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from swarm_sim.simulation.simulator import SimulationResult, Simulator


@dataclass
class ExperimentCondition:
    algorithm: str
    terrain_profile: str
    n_agents: int
    failure_rate: float
    repeat: int
    seed: int


_RAW_FIELDS = [
    "algorithm",
    "terrain_profile",
    "n_agents",
    "failure_rate",
    "repeat",
    "seed",
    "final_coverage",
    "time_to_80",
    "time_to_90",
    "time_to_95",
    "exploration_eff",
    "comm_overhead",
    "scientific_return",
    "elapsed_seconds",
]


def _effective_n_agents(algorithm: str, requested_n_agents: int) -> int:
    """Return the simulated team size recorded by Simulator.run."""
    return 1 if algorithm == "single_rover" else requested_n_agents


class ExperimentRunner:
    """
    Runs all experimental conditions in the factorial design.

    Parameters
    ----------
    config_path    : path to YAML config (provides defaults)
    output_dir     : directory for result CSVs
    algorithms     : list of algorithm names to test
    terrains       : list of terrain profiles
    swarm_sizes    : list of swarm sizes
    failure_rates  : list of failure fractions
    repeats        : number of random seeds per condition
    base_seed      : first seed (subsequent = base + repeat)
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        algorithms: list[str] | None = None,
        terrains: list[str] | None = None,
        swarm_sizes: list[int] | None = None,
        failure_rates: list[float] | None = None,
        repeats: int = 30,
        base_seed: int = 0,
        save_timeseries: bool = False,
    ) -> None:
        core_root = Path(__file__).resolve().parents[2]
        self._config_path = (
            Path(config_path) if config_path is not None else core_root / "config/default.yaml"
        )
        self._outdir = Path(output_dir) if output_dir is not None else core_root / "results"
        self._outdir.mkdir(parents=True, exist_ok=True)
        self._raw_csv = self._outdir / "raw_results.csv"
        self._save_timeseries = save_timeseries

        self._sim = Simulator.from_config(self._config_path)
        cfg = self._sim._cfg

        exp_cfg = cfg.get("experiment", {})
        self._algorithms = algorithms or exp_cfg.get("algorithms", ["adaptive_frontier"])
        self._terrains = terrains or exp_cfg.get("terrain_profiles", ["open_plain"])
        self._swarm_sizes = swarm_sizes or exp_cfg.get("swarm_sizes", [50])
        self._failure_rates = failure_rates or exp_cfg.get("failure_rates", [0.0])
        self._repeats = repeats
        self._base_seed = base_seed

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def run_all(self, resume: bool = False) -> list[SimulationResult]:
        """Run every condition.  Returns all results."""
        conditions = list(self._build_conditions())
        done_keys = self._load_done_keys() if resume else set()

        raw_file_exists = self._raw_csv.exists()
        results: list[SimulationResult] = []

        with open(self._raw_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_RAW_FIELDS)
            if not raw_file_exists:
                writer.writeheader()

            pbar = tqdm(conditions, desc="Experiments", unit="cond")
            for cond in pbar:
                key = self._condition_key(cond)
                if key in done_keys:
                    pbar.write(f"  skip (done): {key}")
                    continue

                pbar.set_postfix(
                    {
                        "algo": cond.algorithm[:8],
                        "N": cond.n_agents,
                        "f": cond.failure_rate,
                        "terrain": cond.terrain_profile[:6],
                    }
                )

                try:
                    result = self._sim.run(
                        algorithm=cond.algorithm,
                        terrain_profile=cond.terrain_profile,
                        n_agents=cond.n_agents,
                        failure_rate=cond.failure_rate,
                        seed=cond.seed,
                    )
                except Exception as e:
                    pbar.write(f"  ERROR {key}: {e}")
                    continue

                results.append(result)
                row = {
                    "algorithm": cond.algorithm,
                    "terrain_profile": cond.terrain_profile,
                    "n_agents": result.n_agents,
                    "failure_rate": cond.failure_rate,
                    "repeat": cond.repeat,
                    "seed": cond.seed,
                    "final_coverage": result.final_coverage,
                    "time_to_80": result.time_to_80,
                    "time_to_90": result.time_to_90,
                    "time_to_95": result.time_to_95,
                    "exploration_eff": result.exploration_eff,
                    "comm_overhead": result.comm_overhead,
                    "scientific_return": result.scientific_return,
                    "elapsed_seconds": result.elapsed_seconds,
                }
                writer.writerow(row)
                f.flush()

                # Optionally persist per-step time-series data for plotting
                if self._save_timeseries:
                    self._save_series(cond, result)

        self._write_summary()
        return results

    def run_subset(
        self,
        algorithms: list[str] | None = None,
        terrain: str = "open_plain",
        n_agents: int = 50,
        failure_rate: float = 0.0,
        repeats: int = 5,
    ) -> list[SimulationResult]:
        """Convenience: run a single (terrain, n, f) slice across algorithms."""
        algos = algorithms or self._algorithms
        results = []
        for algo in algos:
            for rep in range(repeats):
                seed = self._base_seed + rep * 100
                r = self._sim.run(
                    algorithm=algo,
                    terrain_profile=terrain,
                    n_agents=n_agents,
                    failure_rate=failure_rate,
                    seed=seed,
                )
                results.append(r)
        return results

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _build_conditions(self) -> Iterable[ExperimentCondition]:
        for algo, terrain, n, f, rep in itertools.product(
            self._algorithms,
            self._terrains,
            self._swarm_sizes,
            self._failure_rates,
            range(self._repeats),
        ):
            yield ExperimentCondition(
                algorithm=algo,
                terrain_profile=terrain,
                n_agents=n,
                failure_rate=f,
                repeat=rep,
                seed=self._base_seed + rep,
            )

    def _condition_key(self, cond: ExperimentCondition) -> str:
        return (
            f"{cond.algorithm}|{cond.terrain_profile}|"
            f"N{_effective_n_agents(cond.algorithm, cond.n_agents)}|"
            f"f{cond.failure_rate}|r{cond.repeat}"
        )

    def _load_done_keys(self) -> set[str]:
        if not self._raw_csv.exists():
            return set()
        done = set()
        with open(self._raw_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (
                    f"{row['algorithm']}|{row['terrain_profile']}|"
                    f"N{row['n_agents']}|f{row['failure_rate']}|r{row['repeat']}"
                )
                done.add(key)
        return done

    def _save_series(self, cond: "ExperimentCondition", result) -> None:
        """Write per-step coverage, comm overhead, and efficiency to a CSV.

        Files are written to results/timeseries/<key>.csv.  Each row is one
        simulation step.  These CSVs are what feed the coverage-over-time
        and recovery-trace figures (Fig 4.1, 4.3, 4.5 in the dissertation).
        """
        ts_dir = self._outdir / "timeseries"
        ts_dir.mkdir(exist_ok=True)
        safe_key = (
            f"{cond.algorithm}__{cond.terrain_profile}__"
            f"N{result.n_agents}__f{cond.failure_rate}__r{cond.repeat}"
        )
        ts_path = ts_dir / f"{safe_key}.csv"
        with open(ts_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "coverage", "comm_overhead", "efficiency", "active_agents"])
            for i, step in enumerate(result.steps):
                writer.writerow(
                    [
                        step,
                        result.coverage_series[i] if i < len(result.coverage_series) else "",
                        result.comm_series[i] if i < len(result.comm_series) else "",
                        result.efficiency_series[i] if i < len(result.efficiency_series) else "",
                        result.active_agents[i] if i < len(result.active_agents) else "",
                    ]
                )

    def _write_summary(self) -> None:
        """Aggregate mean ± std across repeats and write summary CSV."""
        import pandas as pd

        if not self._raw_csv.exists():
            return
        df = pd.read_csv(self._raw_csv)
        kpi_cols = [
            "final_coverage",
            "time_to_80",
            "time_to_90",
            "time_to_95",
            "exploration_eff",
            "comm_overhead",
            "scientific_return",
        ]
        group_cols = ["algorithm", "terrain_profile", "n_agents", "failure_rate"]
        summary = df.groupby(group_cols)[kpi_cols].agg(["mean", "std"]).reset_index()
        summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
        summary.to_csv(self._outdir / "summary.csv", index=False)
