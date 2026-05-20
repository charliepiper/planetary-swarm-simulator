#!/usr/bin/env python3
r"""
Dissertation experiment runner, produces all data needed for analysis.

This script runs a disjoint, analysis-driven subset of the full factorial that
covers the dissertation research questions without re-running the same
condition under multiple experiment-set labels. The full study stays practical
on an average computer while keeping the statistical design explicit and auditable.

Output layout
-------------
swarm-core/results/dissertation/
    raw_results.csv     < one row per simulation run (summary KPIs)
    summary.csv         < mean ± std across seeds per condition
    timeseries/         < per-step CSVs for line-graph figures

Usage
-----
    cd swarm-core
    source .venv/bin/activate

    # Full dissertation run (6 hours on a 32-core machine):
    python -m experiments.run_experiments

    # Quick smoke-test (3 seeds, subset of conditions, ~20 minutes on a 32-core machine):
    python -m experiments.run_experiments --quick

    # Generate figures from an existing run:
    python -m experiments.generate_analysis_figures run_YYYYMMDD_HHMMSS \
        --latex-dir ../uoy_cs_project_latex_4

    # Generate statistics and the matching figure bundle from an existing run:
    python -m experiments.generate_statistical_analysis run_YYYYMMDD_HHMMSS \
        --latex-dir ../uoy_cs_project_latex_4

    # Run only the experiment data needed to support one figure family eg.
    python -m experiments.run_experiments --fig coverage
    python -m experiments.run_experiments --fig efficiency
    python -m experiments.run_experiments --fig fault
    python -m experiments.run_experiments --fig scalability
    python -m experiments.run_experiments --fig science
    python -m experiments.run_experiments --fig recovery
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from swarm_sim.simulation.simulator import SimulationResult, Simulator

CORE_ROOT = Path(__file__).resolve().parents[2]

# Algorithms
ALL_ALGOS = ["single_rover", "greedy_nearest", "aco", "market", "ares", "hermes"]
NOVEL = ["ares", "hermes"]
BASELINES = ["single_rover", "greedy_nearest", "aco", "market"]
ALL_TERRAINS = ["open_plain", "rocky_highland", "crater_complex"]

DEFAULT_COMPOSITION = dict(
    label="default",
    rover_fraction=0.60,
    scout_fraction=0.25,
    relay_fraction=0.15,
)

# Study design:
# - 25 paired seeds for the core nominal and fault-comparison conditions.
#   These are the data that drive the main coverage, science, communication,
#   and resilience claims, so they get the deepest repeat budget.
# - 8 paired seeds for the secondary sensitivity sweeps. This gives RQ4 more
#   room for trend checking without letting it take over the total run count.
CORE_REPEATS = 25
SENSITIVITY_REPEATS = 8

TARGETED_COMPOSITION_SWEEP = [
    dict(label="ground_heavy", rover_fraction=0.75, scout_fraction=0.15, relay_fraction=0.10),
    dict(label="no_relays", rover_fraction=0.70, scout_fraction=0.30, relay_fraction=0.00),
]


def _effective_composition_label(algo: str, composition: dict | None) -> str:
    """Return the label that will actually be recorded for this condition."""
    if algo == "single_rover":
        return "single_rover"
    return composition["label"] if composition is not None else "default"


def _effective_n_agents(algo: str, requested_n_agents: int) -> int:
    """Return the simulated team size recorded by Simulator.run."""
    return 1 if algo == "single_rover" else requested_n_agents


# CORE Experiment sets
EXPERIMENT_SETS: dict[str, dict] = {
    # Nominal comparison set used by coverage, efficiency, comm, science, and
    # the baseline half of the fault/composition comparisons.
    "coverage": dict(
        algos=ALL_ALGOS,
        terrains=ALL_TERRAINS,
        sizes=[50],
        failures=[0.0],
        repeats=CORE_REPEATS,
        timeseries=True,
    ),
    # Rocky-highland stress sweep for RQ2. The matching f=0 baseline comes from
    # the coverage set using the same repeat/seed indices.
    "fault": dict(
        algos=ALL_ALGOS,
        terrains=["rocky_highland"],
        sizes=[50],
        failures=[0.1, 0.2, 0.3, 0.5],
        repeats=CORE_REPEATS,
        timeseries=True,
    ),
    # Rocky-highland swarm-size run under nominal conditions. N=50 is excluded
    # to avoid duplicating the operating point already present in coverage.
    "scalability": dict(
        algos=["aco", "market", "ares", "hermes"],
        terrains=["rocky_highland"],
        sizes=[1, 5, 10, 25, 100, 200],
        failures=[0.0],
        repeats=SENSITIVITY_REPEATS,
        timeseries=False,
    ),
    # Targeted role-mix sensitivity for the novel methods only. This keeps the
    # runs shorter because the composition runs are supplementary.
    "composition": dict(
        algos=NOVEL,
        terrains=ALL_TERRAINS,
        sizes=[50],
        failures=[0.0, 0.3],
        repeats=SENSITIVITY_REPEATS,
        timeseries=False,
        compositions=TARGETED_COMPOSITION_SWEEP,
    ),
}

FIG_REQUIREMENTS: dict[str, list[str]] = {
    "coverage": ["coverage"],
    "efficiency": ["coverage"],
    "comm": ["coverage"],
    "science": ["coverage"],
    "fault": ["coverage", "fault"],
    "recovery": ["fault"],
    "scalability": ["coverage", "scalability"],
    "composition": ["coverage", "fault", "composition"],
}

DEFAULT_CONFIG = CORE_ROOT / "config" / "default.yaml"
RESULTS_ROOT = CORE_ROOT / "results" / "dissertation"

OUTPUT_DIR = RESULTS_ROOT
RAW_CSV = OUTPUT_DIR / "raw_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "summary.csv"
TS_DIR = OUTPUT_DIR / "timeseries"


def _set_output_paths(run_id: str) -> None:
    """Redirect all output globals to a timestamped subdirectory."""
    global OUTPUT_DIR, RAW_CSV, SUMMARY_CSV, TS_DIR
    OUTPUT_DIR = RESULTS_ROOT / run_id
    RAW_CSV = OUTPUT_DIR / "raw_results.csv"
    SUMMARY_CSV = OUTPUT_DIR / "summary.csv"
    TS_DIR = OUTPUT_DIR / "timeseries"


def _timeseries_stem(
    algorithm: str,
    terrain: str,
    n_agents: int,
    failure_rate: float,
    repeat: int,
    composition_label: str | None = None,
) -> str:
    parts = [
        algorithm,
        terrain,
        f"N{n_agents}",
        f"f{failure_rate}",
    ]
    if composition_label and composition_label not in {"default", "single_rover"}:
        parts.append(composition_label)
    parts.append(f"r{repeat}")
    return "__".join(parts)


_RAW_FIELDS = [
    "experiment_set",
    "composition_label",
    "rover_fraction",
    "scout_fraction",
    "relay_fraction",
    "n_rovers",
    "n_scouts",
    "n_relays",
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
    "fault_tolerance",
    "baseline_coverage",
    "belief_mean_final",
    "belief_min_final",
    "lcc_frac_mean",
    "lcc_frac_final",
]


def _worker(args: tuple) -> dict | None:
    """Top-level function for multiprocessing workers.

    Each worker creates its own Simulator (not shared across processes) and
    runs one condition.  Returns a result dict ready to write to CSV, or None
    on error.
    """
    (
        config_path,
        set_name,
        algo,
        terrain,
        n,
        f,
        rep,
        save_ts,
        baseline_cov,
        composition,
    ) = args
    seed = rep
    try:
        sim = Simulator.from_config(config_path)
        result = sim.run(
            algorithm=algo,
            terrain_profile=terrain,
            n_agents=n,
            failure_rate=f,
            seed=seed,
            baseline_coverage=baseline_cov,
            composition=composition,
            composition_label=composition["label"] if composition is not None else None,
        )
        row = {
            "experiment_set": set_name,
            "composition_label": result.composition_label,
            "rover_fraction": result.rover_fraction,
            "scout_fraction": result.scout_fraction,
            "relay_fraction": result.relay_fraction,
            "n_rovers": result.n_rovers,
            "n_scouts": result.n_scouts,
            "n_relays": result.n_relays,
            "algorithm": algo,
            "terrain_profile": terrain,
            "n_agents": result.n_agents,
            "failure_rate": f,
            "repeat": rep,
            "seed": seed,
            "final_coverage": result.final_coverage,
            "time_to_80": result.time_to_80,
            "time_to_90": result.time_to_90,
            "time_to_95": result.time_to_95,
            "exploration_eff": result.exploration_eff,
            "comm_overhead": result.comm_overhead,
            "scientific_return": result.scientific_return,
            "elapsed_seconds": result.elapsed_seconds,
            "fault_tolerance": result.fault_tolerance,
            "baseline_coverage": baseline_cov if baseline_cov is not None else "",
            "belief_mean_final": result.belief_mean_final,
            "belief_min_final": result.belief_min_final,
            "lcc_frac_mean": result.lcc_frac_mean,
            "lcc_frac_final": result.lcc_frac_final,
        }
        # attatch time-series lists so the main process can save them
        if save_ts:
            row["_ts"] = {
                "steps": result.steps,
                "coverage_series": result.coverage_series,
                "comm_series": result.comm_series,
                "efficiency_series": result.efficiency_series,
                "active_agents": result.active_agents,
                "science_series": result.science_series,
                "belief_mean_series": result.belief_mean_series,
                "belief_min_series": result.belief_min_series,
                "lcc_frac_series": result.lcc_frac_series,
            }
        return row
    except Exception as e:
        comp_label = _effective_composition_label(algo, composition)
        effective_n = _effective_n_agents(algo, n)
        return {
            "_error": str(e),
            "_key": f"{set_name}|{comp_label}|{algo}|{terrain}|N{effective_n}|f{f}|r{rep}",
        }


def run_condition(
    sim: Simulator,
    algo: str,
    terrain: str,
    n: int,
    f: float,
    seed: int,
) -> SimulationResult:
    return sim.run(
        algorithm=algo,
        terrain_profile=terrain,
        n_agents=n,
        failure_rate=f,
        seed=seed,
    )


def _save_ts_from_dict(row: dict, ts: dict) -> None:
    """Write time-series data returned by a worker process to CSV."""
    TS_DIR.mkdir(parents=True, exist_ok=True)
    fname = (
        _timeseries_stem(
            algorithm=row["algorithm"],
            terrain=row["terrain_profile"],
            n_agents=int(row["n_agents"]),
            failure_rate=float(row["failure_rate"]),
            repeat=int(row["repeat"]),
            composition_label=row.get("composition_label"),
        )
        + ".csv"
    )
    steps = ts.get("steps", [])
    with open(TS_DIR / fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "coverage",
                "comm_overhead",
                "efficiency",
                "active_agents",
                "science_collected",
            ]
        )
        for i, step in enumerate(steps):
            w.writerow(
                [
                    step,
                    ts["coverage_series"][i] if i < len(ts["coverage_series"]) else "",
                    ts["comm_series"][i] if i < len(ts["comm_series"]) else "",
                    ts["efficiency_series"][i] if i < len(ts["efficiency_series"]) else "",
                    ts["active_agents"][i] if i < len(ts["active_agents"]) else "",
                    ts["science_series"][i] if i < len(ts.get("science_series", [])) else "",
                ]
            )


def save_timeseries(result: SimulationResult, label: str, repeat: int) -> None:
    TS_DIR.mkdir(parents=True, exist_ok=True)
    fname = (
        _timeseries_stem(
            algorithm=result.algorithm,
            terrain=result.terrain_profile,
            n_agents=int(result.n_agents),
            failure_rate=float(result.failure_rate),
            repeat=int(repeat),
            composition_label=result.composition_label,
        )
        + ".csv"
    )
    with open(TS_DIR / fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "coverage",
                "comm_overhead",
                "efficiency",
                "active_agents",
                "science_collected",
            ]
        )
        for i, step in enumerate(result.steps):
            w.writerow(
                [
                    step,
                    result.coverage_series[i] if i < len(result.coverage_series) else "",
                    result.comm_series[i] if i < len(result.comm_series) else "",
                    result.efficiency_series[i] if i < len(result.efficiency_series) else "",
                    result.active_agents[i] if i < len(result.active_agents) else "",
                    result.science_series[i] if i < len(result.science_series) else "",
                ]
            )


def load_done_keys() -> set[str]:
    def row_key(r: dict[str, str]) -> str:
        composition = r.get("composition_label") or _effective_composition_label(
            r["algorithm"],
            DEFAULT_COMPOSITION,
        )
        return (
            f"{r['experiment_set']}|"
            f"{composition}|"
            f"{r['algorithm']}|{r['terrain_profile']}|"
            f"N{r['n_agents']}|f{r['failure_rate']}|r{r['repeat']}"
        )

    if not RAW_CSV.exists():
        return set()
    with open(RAW_CSV) as f:
        reader = csv.DictReader(f)
        return {row_key(r) for r in reader}


def run_experiments(
    sets_to_run: list[str],
    resume: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
    workers: int | None = None,
) -> None:
    """Run all experiment conditions, optionally in parallel.

    Parameters
    ----------
    workers : number of parallel processes.  Defaults to (CPU count - 1),
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_cpus = os.cpu_count() or 1
    n_workers = min(workers or max(1, n_cpus - 1), 32)

    done = load_done_keys() if resume else set()
    # Existing f=0 rows act as baselines for new f>0 runs even on resume.
    baselines = _load_baseline_coverages() if resume else {}

    # Two-phase task scheduling:
    #   phase 1 — all f=0 baseline tasks (any condition)
    #   phase 2 — all f>0 tasks, baseline_coverage looked up from phase 1
    baseline_tasks: list[tuple] = []
    failure_seed_lookups: list[tuple] = (
        []
    )  # records (set, algo, terrain, n, f, rep, ts) for phase 2

    for set_name in sets_to_run:
        cfg = EXPERIMENT_SETS[set_name]
        compositions = cfg.get("compositions", [None])
        for algo, terrain, n, f, composition, rep in itertools.product(
            cfg["algos"],
            cfg["terrains"],
            cfg["sizes"],
            cfg["failures"],
            compositions,
            range(cfg["repeats"]),
        ):
            comp_label = _effective_composition_label(algo, composition)
            effective_n = _effective_n_agents(algo, n)
            key = f"{set_name}|{comp_label}|{algo}|{terrain}|N{effective_n}|f{f}|r{rep}"
            if key in done:
                continue
            if f == 0.0:
                baseline_tasks.append(
                    (
                        config_path,
                        set_name,
                        algo,
                        terrain,
                        n,
                        f,
                        rep,
                        cfg["timeseries"],
                        None,
                        composition,
                    )
                )
            else:
                failure_seed_lookups.append(
                    (
                        set_name,
                        algo,
                        terrain,
                        n,
                        f,
                        rep,
                        cfg["timeseries"],
                        composition,
                    )
                )

    if not baseline_tasks and not failure_seed_lookups:
        print("All conditions already complete — skipping to summary.")
        _write_summary()
        return

    file_exists = RAW_CSV.exists()
    fout = open(RAW_CSV, "a", newline="")
    writer = csv.DictWriter(fout, fieldnames=_RAW_FIELDS)
    if not file_exists:
        writer.writeheader()
        fout.flush()

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=n_workers)

    def _drain(task_iter, total: int, label: str) -> None:
        for row in tqdm(task_iter, total=total, unit="run", desc=label):
            if row is None:
                continue
            if "_error" in row:
                tqdm.write(f"  ERROR {row['_key']}: {row['_error']}")
                continue
            ts_data = row.pop("_ts", None)
            writer.writerow({k: row[k] for k in _RAW_FIELDS})
            fout.flush()
            if ts_data is not None:
                _save_ts_from_dict(row, ts_data)
            # Cache new baselines for phase 2 lookups.
            if float(row["failure_rate"]) == 0.0:
                bkey = (
                    row.get("composition_label", "default"),
                    row["algorithm"],
                    row["terrain_profile"],
                    int(row["n_agents"]),
                    int(row["repeat"]),
                )
                baselines[bkey] = float(row["final_coverage"])

    if baseline_tasks:
        print(f"Phase 1 (baselines f=0): {len(baseline_tasks)} runs on {n_workers} worker(s).")
        _drain(pool.imap_unordered(_worker, baseline_tasks), len(baseline_tasks), "baseline")

    # Build phase 2 tasks now that baselines exist.
    failure_tasks: list[tuple] = []
    for set_name, algo, terrain, n, f, rep, ts_flag, composition in failure_seed_lookups:
        comp_label = _effective_composition_label(algo, composition)
        effective_n = _effective_n_agents(algo, n)
        bcov = baselines.get((comp_label, algo, terrain, effective_n, rep))
        # If the baseline is missing still run the failure condition
        failure_tasks.append(
            (
                config_path,
                set_name,
                algo,
                terrain,
                n,
                f,
                rep,
                ts_flag,
                bcov,
                composition,
            )
        )
    if failure_tasks:
        print(f"Phase 2 (failures f>0): {len(failure_tasks)} runs on {n_workers} worker(s).")
        _drain(pool.imap_unordered(_worker, failure_tasks), len(failure_tasks), "failure")

    pool.close()
    pool.join()
    fout.close()

    _write_summary()
    print(f"\nRaw results  : {RAW_CSV}")
    print(f"Summary      : {SUMMARY_CSV}")
    print(f"Time-series  : {TS_DIR}/")


def _planned_runs_for_set(cfg: dict) -> tuple[int, int]:
    conditions = (
        len(cfg["algos"])
        * len(cfg["terrains"])
        * len(cfg["sizes"])
        * len(cfg["failures"])
        * len(cfg.get("compositions", [None]))
    )
    return conditions, conditions * cfg["repeats"]


def _study_breakdown(sets_to_run: list[str]) -> dict[str, object]:
    summary: dict[str, object] = {
        "per_set": {},
        "total_conditions": 0,
        "total_runs": 0,
        "nominal_runs": 0,
        "fault_runs": 0,
        "timeseries_runs": 0,
    }
    for set_name in sets_to_run:
        cfg = EXPERIMENT_SETS[set_name]
        conditions, runs = _planned_runs_for_set(cfg)
        nominal_conditions = (
            len(cfg["algos"])
            * len(cfg["terrains"])
            * len(cfg["sizes"])
            * len(cfg.get("compositions", [None]))
            * sum(1 for f in cfg["failures"] if f == 0.0)
        )
        fault_conditions = (
            len(cfg["algos"])
            * len(cfg["terrains"])
            * len(cfg["sizes"])
            * len(cfg.get("compositions", [None]))
            * sum(1 for f in cfg["failures"] if f > 0.0)
        )
        nominal_runs = nominal_conditions * cfg["repeats"]
        fault_runs = fault_conditions * cfg["repeats"]
        summary["per_set"][set_name] = {
            "conditions": conditions,
            "runs": runs,
            "repeats": cfg["repeats"],
            "nominal_runs": nominal_runs,
            "fault_runs": fault_runs,
            "timeseries": bool(cfg["timeseries"]),
        }
        summary["total_conditions"] += conditions
        summary["total_runs"] += runs
        summary["nominal_runs"] += nominal_runs
        summary["fault_runs"] += fault_runs
        if cfg["timeseries"]:
            summary["timeseries_runs"] += runs
    return summary


def _print_study_breakdown(sets_to_run: list[str]) -> None:
    breakdown = _study_breakdown(sets_to_run)
    print("Study design:")
    print(f"  Core repeats        : {CORE_REPEATS} paired seeds")
    print(f"  Sensitivity repeats : {SENSITIVITY_REPEATS} paired seeds")
    print(f"  Total conditions    : {breakdown['total_conditions']}")
    print(f"  Total runs          : {breakdown['total_runs']}")
    print(f"  Nominal runs (f=0)  : {breakdown['nominal_runs']}")
    print(f"  Fault runs (f>0)    : {breakdown['fault_runs']}")
    print(f"  Timeseries runs     : {breakdown['timeseries_runs']}")
    print("  Per set:")
    for set_name in sets_to_run:
        row = breakdown["per_set"][set_name]
        ts_note = ", timeseries" if row["timeseries"] else ""
        print(
            f"    - {set_name}: {row['conditions']} conditions x "
            f"{row['repeats']} repeats = {row['runs']} runs "
            f"(nominal {row['nominal_runs']}, fault {row['fault_runs']}{ts_note})"
        )


def _sets_for_figure(fig_name: str | None) -> list[str]:
    if fig_name is None:
        return list(EXPERIMENT_SETS.keys())
    required = FIG_REQUIREMENTS.get(fig_name)
    if required is None:
        raise KeyError(f"Unknown figure alias: {fig_name}")
    return required


def _load_baseline_coverages() -> dict[tuple, float]:
    """Re-build the (composition, algo, terrain, n, rep) → coverage map from existing
    f=0 rows in raw_results.csv. Used by --resume to avoid re-running."""
    if not RAW_CSV.exists():
        return {}
    out: dict[tuple, float] = {}
    with open(RAW_CSV) as f:
        for row in csv.DictReader(f):
            if float(row.get("failure_rate", 1.0)) != 0.0:
                continue
            try:
                key = (
                    row.get("composition_label")
                    or _effective_composition_label(row["algorithm"], DEFAULT_COMPOSITION),
                    row["algorithm"],
                    row["terrain_profile"],
                    int(row["n_agents"]),
                    int(row["repeat"]),
                )
                out[key] = float(row["final_coverage"])
            except (KeyError, ValueError):
                continue
    return out


def _write_summary() -> None:
    if not RAW_CSV.exists():
        return
    df = pd.read_csv(RAW_CSV)
    kpi_cols = [
        "final_coverage",
        "time_to_80",
        "time_to_90",
        "time_to_95",
        "exploration_eff",
        "comm_overhead",
        "scientific_return",
    ]
    candidate_groups = [
        "experiment_set",
        "composition_label",
        "rover_fraction",
        "scout_fraction",
        "relay_fraction",
        "n_rovers",
        "n_scouts",
        "n_relays",
        "algorithm",
        "terrain_profile",
        "n_agents",
        "failure_rate",
    ]
    group_cols = [c for c in candidate_groups if c in df.columns]
    summary = df.groupby(group_cols)[kpi_cols].agg(["mean", "std", _ci95]).reset_index()
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
    summary.to_csv(SUMMARY_CSV, index=False)


def _ci95(x: pd.Series) -> float:
    """95 % confidence interval half-width (t-based, n ≤ 30)."""
    from scipy import stats

    n = len(x.dropna())
    if n < 2:
        return float("nan")
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    return float(se * t)


# CLI


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dissertation experiments and write analysis-ready CSV outputs."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke-test: 1-2 seeds, reduced subset of conditions for pipeline checks.",
    )
    parser.add_argument(
        "--fig",
        choices=sorted(FIG_REQUIREMENTS.keys()),
        default=None,
        help=(
            "Run only the experiment data required for one figure family. Some figures "
            "pull multiple disjoint experiment sets as dependencies."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all conditions even if already in raw_results.csv",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes (default: CPU count - 1, max 8). Use 1 to disable.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--run-id",
        default=None,
        help=(
            "Tag for this run's output directory under results/dissertation/. "
            "Defaults to a timestamp (e.g. run_20260411_143022). "
            "Pass this run id to generate_analysis_figures or generate_statistical_analysis."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override the number of repeat seeds for every experiment set.",
    )
    args = parser.parse_args()

    # Stamp every run into its own subdirectory so old data is never overwritten.
    import datetime

    run_id = args.run_id or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    _set_output_paths(run_id)
    print(f"Output directory: {OUTPUT_DIR}")

    sets_to_run = _sets_for_figure(args.fig)

    if args.quick:
        # Restrict to the main nominal/fault/size sweeps and use 1 repeat for a quick test
        if not args.fig:
            sets_to_run = ["coverage", "fault", "scalability"]
        quick_repeats = args.repeats if args.repeats is not None else 1
        for k in sets_to_run:
            EXPERIMENT_SETS[k]["repeats"] = quick_repeats
            if k == "scalability":
                EXPERIMENT_SETS[k]["sizes"] = [10, 50, 100]
        total = sum(_planned_runs_for_set(EXPERIMENT_SETS[k])[1] for k in sets_to_run)
        if args.fig == "scalability":
            # Re-add N=50 in the smoke test so the figure can still render a
            # three-point trend without depending on a prior coverage run.
            EXPERIMENT_SETS["scalability"]["sizes"] = [10, 50, 100]
        print(f"Quick mode: sets={sets_to_run}, repeats={quick_repeats}, ~{total} runs")

    elif args.repeats is not None:
        for k in sets_to_run:
            EXPERIMENT_SETS[k]["repeats"] = args.repeats

    if args.fig:
        print(f"Figure data target '{args.fig}' requires sets: {sets_to_run}")

    _print_study_breakdown(sets_to_run)

    t0 = time.perf_counter()
    run_experiments(
        sets_to_run,
        resume=not args.no_resume,
        config_path=args.config,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nTotal wall time: {elapsed / 60:.1f} min")
    print(
        "\nFigures/statistics are generated separately, for example:\n"
        f"  python -m experiments.generate_statistical_analysis {run_id} "
        "--latex-dir ../uoy_cs_project_latex_4\n"
        f"  python -m experiments.generate_analysis_figures {run_id} "
        "--latex-dir ../uoy_cs_project_latex_4"
    )


if __name__ == "__main__":
    main()
