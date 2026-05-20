r"""
Reads existing timeseries and raw_results CSVs from swarm-core/results/dissertation/
and produces publication-quality PDF figures for the dissertation.

New figures beyond the standard set:
  - POI inter-discovery interval  (fig_poi_inter_discovery.pdf)
  - Cumulative POI discovery CDF  (fig_poi_discovery_cdf.pdf)
  - Time-to-threshold grouped bar (fig_time_to_threshold.pdf)
  - Active-agents recovery trace  (fig_active_agents_recovery.pdf)
  - Coverage curves (real data)   (fig_coverage_{terrain}.pdf)
  - Comm overhead (real data)     (fig_comm_overhead.pdf)
  - Efficiency decay over time    (fig_efficiency_decay.pdf)

When a run id/path is supplied, PDFs and a ready-to-input LaTeX snippet are
written under the LaTeX figures directory in figures/generated/<run-id>/.
"""

from __future__ import annotations

import argparse
import glob
import re
import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import yaml

# Main paths
CORE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = CORE_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent
RESULTS = CORE_ROOT / "results" / "dissertation"


def _pick_data_dir() -> Path:
    """Use top-level results if raw_results.csv exists there; otherwise
    fall back to the most recent run_* subdirectory that contains one."""
    if (RESULTS / "raw_results.csv").exists():
        return RESULTS
    runs = sorted(
        [p for p in RESULTS.glob("run_*") if (p / "raw_results.csv").exists()],
        key=lambda p: p.name,
        reverse=True,
    )
    return runs[0] if runs else RESULTS


DATA_DIR = _pick_data_dir()
TS_DIR = DATA_DIR / "timeseries"
RAW_CSV = DATA_DIR / "raw_results.csv"
SUMMARY = DATA_DIR / "summary.csv"
# write figures alongside the active dissertation LaTeX source
LATEX_DIR = WORKSPACE_ROOT / "uoy_cs_project_latex_4"
FIG_OUT = LATEX_DIR / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

# ── Styling ──────────────────────────────────────────────────────────────────
COLORS = {
    "single_rover": "#aaaaaa",
    "greedy_nearest": "#888888",
    "aco": "#e07b39",
    "market": "#555555",
    "ares": "#1f77b4",
    "hermes": "#9467bd",
}
LINES = {
    "single_rover": ":",
    "greedy_nearest": "--",
    "aco": "-",
    "market": "-",
    "ares": "-",
    "hermes": "-",
}
LABELS = {
    "single_rover": "Single Rover",
    "greedy_nearest": "Greedy Nearest",
    "aco": "ACO",
    "market": "Market-Based",
    "ares": "ARES (novel)",
    "hermes": "HERMES (novel)",
}
ALL_ALGOS = ["single_rover", "greedy_nearest", "aco", "market", "ares", "hermes"]
COMPETITIVE_ALGOS = ["greedy_nearest", "aco", "market", "ares", "hermes"]
TERRAIN_LABELS = {
    "open_plain": "Open Plain",
    "rocky_highland": "Rocky Highland",
    "crater_complex": "Crater Complex",
}


POI_DENSITY = 0.05


def _configured_failure_step(default: int = 500) -> int:
    try:
        with open(CORE_ROOT / "config" / "default.yaml", "r") as f:
            cfg = yaml.safe_load(f) or {}
        return int((cfg.get("engine") or {}).get("failure_step", default))
    except Exception:
        return default


FAILURE_STEP = _configured_failure_step()
DEFAULT_COMPOSITION_LABELS = {"default", "single_rover"}
COMPOSITION_LABEL_MAP = {
    (0.60, 0.25, 0.15): "default",
    (0.75, 0.15, 0.10): "ground_heavy",
    (0.45, 0.40, 0.15): "scout_heavy",
    (0.50, 0.20, 0.30): "relay_heavy",
    (0.70, 0.30, 0.00): "no_relays",
}

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def _run_slug(path: Path) -> str:
    """Filesystem-safe run name used in output folders and LaTeX labels."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", path.name).strip("-") or "run"


def _label_slug(path: Path) -> str:
    """LaTeX-label-safe run name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", path.name).strip("-").lower() or "run"


def _latex_escape_text(value: str) -> str:
    """Escape plain text for use in LaTeX captions."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def _resolve_existing_dir(path_text: str) -> Path | None:
    """Resolve a user-supplied path against common invocation directories."""
    raw = Path(path_text).expanduser()
    candidates = (
        [raw]
        if raw.is_absolute()
        else [
            Path.cwd() / raw,
            CORE_ROOT / raw,
            REPO_ROOT / raw,
            RESULTS / raw,
        ]
    )
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate.resolve()
    return None


def _resolve_run_dir(run: str | None) -> Path:
    """Return the run directory for a run id, relative path, or absolute path."""
    if not run:
        return _pick_data_dir().resolve()

    resolved = _resolve_existing_dir(run)
    if resolved is None:
        raise SystemExit("Could not find run directory. Pass a run id")

    if not (resolved / "raw_results.csv").exists():
        raise SystemExit(f"{resolved} does not contain raw_results.csv")
    return resolved


def _resolve_latex_dir(path_text: str | None) -> Path:
    if path_text:
        resolved = _resolve_existing_dir(path_text)
        if resolved is None:
            raw = Path(path_text).expanduser()
            resolved = raw if raw.is_absolute() else (Path.cwd() / raw)
        return resolved.resolve()
    return LATEX_DIR.resolve()


def configure_paths(
    run: str | None = None,
    latex_dir: str | None = None,
    out_dir: str | None = None,
    flat: bool = False,
) -> None:
    """Configure global paths before running the figure generators."""
    global DATA_DIR, TS_DIR, RAW_CSV, SUMMARY, LATEX_DIR, FIG_OUT

    DATA_DIR = _resolve_run_dir(run)
    TS_DIR = DATA_DIR / "timeseries"
    RAW_CSV = DATA_DIR / "raw_results.csv"
    SUMMARY = DATA_DIR / "summary.csv"
    LATEX_DIR = _resolve_latex_dir(latex_dir)

    if out_dir:
        raw_out = Path(out_dir).expanduser()
        FIG_OUT = raw_out if raw_out.is_absolute() else (Path.cwd() / raw_out)
    elif run and not flat:
        FIG_OUT = LATEX_DIR / "figures" / "generated" / _run_slug(DATA_DIR)
    else:
        FIG_OUT = LATEX_DIR / "figures"
    FIG_OUT.mkdir(parents=True, exist_ok=True)


def _tex_graphic_path(path: Path) -> str:
    """Path for \\includegraphics, relative to the LaTeX project when possible."""
    try:
        rel = path.resolve().relative_to(LATEX_DIR.resolve())
        return rel.with_suffix("").as_posix()
    except ValueError:
        return path.resolve().with_suffix("").as_posix()


def _mean_ci95(values: np.ndarray) -> tuple[float, float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[~np.isnan(clean)]
    if len(clean) == 0:
        return float("nan"), 0.0
    mean = float(np.mean(clean))
    ci = 1.96 * float(np.std(clean)) / np.sqrt(len(clean)) if len(clean) > 1 else 0.0
    return mean, ci


def _seed_count() -> int:
    if RAW_CSV.exists():
        try:
            df = pd.read_csv(RAW_CSV, usecols=["repeat"])
            return int(df["repeat"].nunique())
        except Exception:
            pass
    repeats = set()
    for fp in TS_DIR.glob("*__r*.csv"):
        match = re.search(r"__r(\d+)$", fp.stem)
        if match:
            repeats.add(int(match.group(1)))
    return len(repeats)


def _uncertainty_caption_note() -> str:
    n = _seed_count()
    if n > 1:
        return f"Shaded bands and error bars show 95\\,\\% confidence intervals across {n} seeds."
    if n == 1:
        return (
            "This run contains one seed, so 95\\,\\% confidence bands/error "
            "bars collapse to zero width."
        )
    return "Shaded bands and error bars show 95\\,\\% confidence intervals where repeats exist."


# Data helpers


def _infer_composition_label(row: pd.Series) -> str:
    if row.get("algorithm") == "single_rover":
        return "single_rover"
    frac_cols = ["rover_fraction", "scout_fraction", "relay_fraction"]
    if all(col in row.index and pd.notna(row[col]) for col in frac_cols):
        key = tuple(round(float(row[col]), 2) for col in frac_cols)
        return COMPOSITION_LABEL_MAP.get(key, "default")
    return "default"


def _ensure_composition_labels(df: pd.DataFrame) -> pd.DataFrame:
    if "composition_label" in df.columns:
        return df
    out = df.copy()
    out["composition_label"] = out.apply(_infer_composition_label, axis=1)
    return out


def _read_raw_results() -> pd.DataFrame:
    return _ensure_composition_labels(pd.read_csv(RAW_CSV))


def _default_composition_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "composition_label" not in df.columns:
        return df
    return df[df["composition_label"].isin(DEFAULT_COMPOSITION_LABELS)]


def _nominal_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = df[
        (df["failure_rate"] == 0.0)
        & (
            ((df["algorithm"] == "single_rover") & (df["n_agents"] == 1))
            | ((df["algorithm"] != "single_rover") & (df["n_agents"] == 50))
        )
    ]
    if "experiment_set" in df.columns:
        preferred = rows[rows["experiment_set"] == "coverage"]
        if not preferred.empty:
            rows = preferred
    return _default_composition_rows(rows)


def _fault_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = df[
        (df["terrain_profile"] == "rocky_highland")
        & (
            ((df["algorithm"] == "single_rover") & (df["n_agents"] == 1))
            | ((df["algorithm"] != "single_rover") & (df["n_agents"] == 50))
        )
    ]
    if "experiment_set" in df.columns:
        preferred = rows[rows["experiment_set"].isin(["coverage", "fault"])]
        if not preferred.empty:
            rows = preferred
    return _default_composition_rows(rows)


def _composition_rows_df(df: pd.DataFrame) -> pd.DataFrame:
    """Default composition comes from coverage/fault; non-default mixes from composition."""
    if "experiment_set" not in df.columns:
        return df[
            (df["n_agents"] == 50)
            & (df["algorithm"].isin(["ares", "hermes"]))
            & (df["failure_rate"].isin([0.0, 0.3]))
        ].copy()
    sweep = df[
        (df["experiment_set"] == "composition")
        & (df["n_agents"] == 50)
        & (df["failure_rate"].isin([0.0, 0.3]))
    ]
    if sweep.empty:
        return sweep.copy()
    sweep_algos = sorted(sweep["algorithm"].dropna().unique().tolist())
    base = _default_composition_rows(
        df[
            (df["experiment_set"].isin(["coverage", "fault"]))
            & (df["n_agents"] == 50)
            & (df["algorithm"].isin(sweep_algos))
            & (df["failure_rate"].isin([0.0, 0.3]))
        ]
    )
    if base.empty:
        return sweep.copy()
    return pd.concat([base, sweep], ignore_index=True)


def _scalability_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = df[
        (df["terrain_profile"] == "rocky_highland")
        & (df["failure_rate"] == 0.0)
        & (df["algorithm"].isin(["greedy_nearest", "aco", "market", "ares", "hermes"]))
    ]
    if "experiment_set" in df.columns:
        preferred = rows[rows["experiment_set"].isin(["coverage", "scalability"])]
        if not preferred.empty:
            rows = preferred
    return _default_composition_rows(rows)


def load_timeseries(
    algo: str,
    terrain: str,
    n: int = 50,
    f: float = 0.0,
    max_step: int = 2000,
    composition_label: str | None = None,
) -> pd.DataFrame | None:
    """
    Load all repeat files for (algo, terrain, n, f), and return a DataFrame indexed by step
    with columns: coverage_mean, coverage_ci95, comm_mean, eff_mean,
    active_mean, and per-series versions.
    """
    patterns: list[str]
    query_n = 1 if algo == "single_rover" and n != 1 else n
    if composition_label is None:
        patterns = [str(TS_DIR / f"{algo}__{terrain}__N{query_n}__f{f}__r*.csv")]
        if algo == "single_rover":
            patterns.append(
                str(TS_DIR / f"{algo}__{terrain}__N{query_n}__f{f}__single_rover__r*.csv")
            )
        else:
            patterns.append(str(TS_DIR / f"{algo}__{terrain}__N{query_n}__f{f}__default__r*.csv"))
    else:
        patterns = [
            str(TS_DIR / f"{algo}__{terrain}__N{query_n}__f{f}__{composition_label}__r*.csv")
        ]
    files = sorted({fp for pattern in patterns for fp in glob.glob(pattern)})
    if not files:
        return None

    dfs = []
    for fp in files:
        d = pd.read_csv(fp)
        if d["step"].max() < max_step:
            last = d.iloc[[-1]].copy()
            extra_steps = range(int(d["step"].max()) + 1, max_step + 1)
            extras = pd.concat([last.assign(step=s) for s in extra_steps], ignore_index=True)
            d = pd.concat([d, extras], ignore_index=True)
        dfs.append(d.set_index("step"))

    # flatten: mean/std across repeats per step
    cov_vals = np.stack([d["coverage"].values for d in dfs])
    comm_vals = np.stack([d["comm_overhead"].values for d in dfs])
    eff_vals = np.stack([d["efficiency"].values for d in dfs])
    act_vals = np.stack([d["active_agents"].values for d in dfs])
    has_science = all("science_collected" in d.columns for d in dfs)
    if has_science:
        sci_vals = np.stack([d["science_collected"].astype(float).values for d in dfs])
    else:
        sci_vals = None
    steps = dfs[0].index.values

    n_rep = len(dfs)
    result = pd.DataFrame(
        {
            "step": steps,
            "coverage_mean": cov_vals.mean(0),
            "coverage_std": cov_vals.std(0),
            "coverage_ci95": 1.96 * cov_vals.std(0) / np.sqrt(n_rep),
            "comm_mean": comm_vals.mean(0),
            "comm_ci95": 1.96 * comm_vals.std(0) / np.sqrt(n_rep),
            "eff_mean": eff_vals.mean(0),
            "eff_ci95": 1.96 * eff_vals.std(0) / np.sqrt(n_rep),
            "active_mean": act_vals.mean(0),
            "active_ci95": 1.96 * act_vals.std(0) / np.sqrt(n_rep),
            # indivudal repeats for the POI analysis
            **{f"cov_r{i}": cov_vals[i] for i in range(n_rep)},
            **{f"eff_r{i}": eff_vals[i] for i in range(n_rep)},
            **{f"comm_r{i}": comm_vals[i] for i in range(n_rep)},
            **{f"active_r{i}": act_vals[i] for i in range(n_rep)},
        }
    )
    if sci_vals is not None:
        result["science_mean"] = sci_vals.mean(0)
        result["science_ci95"] = 1.96 * sci_vals.std(0) / np.sqrt(n_rep)
        for i in range(n_rep):
            result[f"science_r{i}"] = sci_vals[i]
    return result


def smoothed(arr: np.ndarray, window: int = 40) -> np.ndarray:
    """Uniform moving-average smoother."""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


# Figure 1: Coverage curves ---------


def fig_coverage_curves() -> None:
    algos = ALL_ALGOS
    terrains = ["open_plain", "rocky_highland", "crater_complex"]

    for terrain in terrains:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        plotted = False
        for algo in algos:
            ts = load_timeseries(algo, terrain)
            if ts is None:
                continue
            steps = ts["step"].values
            mean = ts["coverage_mean"].values * 100
            ci = ts["coverage_ci95"].values * 100
            ax.plot(
                steps,
                mean,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.6,
                label=LABELS[algo],
            )
            ax.fill_between(steps, mean - ci, mean + ci, color=COLORS[algo], alpha=0.12)
            plotted = True

        if not plotted:
            print(f"  [skip] coverage curves — no timeseries for {terrain}")
            plt.close(fig)
            continue

        ax.axhline(95, color="black", linewidth=0.7, linestyle=":", alpha=0.6)
        ax.text(2005, 95.5, "95 %", fontsize=7, va="bottom")
        ax.set_xlim(0, 2000)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Simulation step")
        ax.set_ylabel(r"Coverage $C(t)$ (%)")
        ax.set_title(f"{TERRAIN_LABELS[terrain]} — $N{{=}}50$, $f{{=}}0$")
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(True, alpha=0.25)
        fname = FIG_OUT / f"fig_coverage_{terrain}.pdf"
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname.name}")


def fig_coverage_overview() -> None:
    """Single-page coverage comparison across all terrains and algorithms."""
    terrains = ["open_plain", "rocky_highland", "crater_complex"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    fig.subplots_adjust(wspace=0.08, bottom=0.20)
    any_plotted = False

    for ax, terrain in zip(axes, terrains):
        plotted = False
        for algo in ALL_ALGOS:
            ts = load_timeseries(algo, terrain)
            if ts is None:
                continue
            steps = ts["step"].values
            mean = ts["coverage_mean"].values * 100
            ci = ts["coverage_ci95"].values * 100
            ax.plot(
                steps,
                mean,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.45,
                label=LABELS[algo],
            )
            ax.fill_between(
                steps,
                mean - ci,
                mean + ci,
                color=COLORS[algo],
                alpha=0.10,
            )
            plotted = True
            any_plotted = True

        ax.axhline(95, color="black", linewidth=0.6, linestyle=":", alpha=0.65)
        ax.set_xlim(0, 2000)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Simulation step")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5,
                0.5,
                "no data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="grey",
            )

    if not any_plotted:
        print("  [skip] coverage overview — no timeseries")
        plt.close(fig)
        return

    axes[0].set_ylabel(r"Coverage $C(t)$ (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=6,
            fontsize=8,
            bbox_to_anchor=(0.5, 0.01),
            framealpha=0.9,
        )
    fig.suptitle(
        r"Coverage Trajectories Across Terrain Profiles — $N{=}50$, $f{=}0$",
        fontsize=10,
        y=1.01,
    )
    fname = FIG_OUT / "fig_coverage_overview.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 2: Communication overhead timeseries ---------


def fig_comm_overhead() -> None:
    terrain = "rocky_highland"
    algos = ALL_ALGOS

    fig, ax = plt.subplots(figsize=(7, 4))
    plotted = False
    for algo in algos:
        ts = load_timeseries(algo, terrain)
        if ts is None:
            continue
        steps = ts["step"].values
        mean = ts["comm_mean"].values
        ci = ts["comm_ci95"].values
        ax.plot(
            steps,
            mean,
            color=COLORS[algo],
            linestyle=LINES[algo],
            linewidth=1.5,
            label=LABELS[algo],
        )
        ax.fill_between(steps, mean - ci, mean + ci, color=COLORS[algo], alpha=0.12)
        plotted = True

    if not plotted:
        print("  [skip] comm overhead — no timeseries")
        plt.close(fig)
        return

    ax.set_xlim(0, 2000)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel(r"Messages per agent $\bar{M}(t)$")
    ax.set_title("Communication Overhead — Rocky Highland ($N{=}50$, $f{=}0$)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_comm_overhead.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 3: Efficiency decay over time  ---------


def fig_efficiency_decay() -> None:
    terrain = "rocky_highland"
    algos = COMPETITIVE_ALGOS

    fig, ax = plt.subplots(figsize=(7, 4))
    plotted = False
    for algo in algos:
        ts = load_timeseries(algo, terrain)
        if ts is None:
            continue
        steps = ts["step"].values
        repeat_cols = [c for c in ts.columns if c.startswith("eff_r")]
        if repeat_cols:
            repeat_vals = np.vstack(
                [smoothed(ts[c].values.astype(float), window=30) for c in repeat_cols]
            )
            eff_s = repeat_vals.mean(axis=0)
            ci = (
                1.96 * repeat_vals.std(axis=0) / np.sqrt(repeat_vals.shape[0])
                if repeat_vals.shape[0] > 1
                else np.zeros_like(eff_s)
            )
        else:
            eff_s = smoothed(ts["eff_mean"].values, window=30)
            ci = smoothed(ts["eff_ci95"].values, window=30)
        ax.plot(
            steps,
            eff_s,
            color=COLORS[algo],
            linestyle=LINES[algo],
            linewidth=1.5,
            label=LABELS[algo],
        )
        ax.fill_between(steps, eff_s - ci, eff_s + ci, color=COLORS[algo], alpha=0.12)
        plotted = True

    if not plotted:
        print("  [skip] efficiency decay — no timeseries")
        plt.close(fig)
        return

    ax.set_xlim(0, 2000)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel(r"Exploration efficiency $\eta$ (cells / unit dist.)")
    ax.set_title("Efficiency Decay — Rocky Highland ($N{=}50$, $f{=}0$)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_efficiency_decay.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 4: Active agents during fault recovery  ---------


def fig_active_agents_recovery() -> None:
    """
    Dual-axis: coverage (left) and active agent count (right) for the
    fault condition f=0.3 on rocky_highland, comparing ACO vs Adaptive Frontier.
    """
    terrain = "rocky_highland"
    f_val = 0.3

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax2 = ax1.twinx()
    plotted = False

    for algo in ["aco", "ares", "hermes"]:
        ts = load_timeseries(algo, terrain, f=f_val)
        if ts is None:
            continue
        steps = ts["step"].values
        cov = ts["coverage_mean"].values * 100
        act = ts["active_mean"].values
        ci_cov = ts["coverage_ci95"].values * 100
        ax1.plot(
            steps,
            cov,
            color=COLORS[algo],
            linestyle=LINES[algo],
            linewidth=1.6,
            label=f"{LABELS[algo]} (coverage)",
        )
        ax1.fill_between(steps, cov - ci_cov, cov + ci_cov, color=COLORS[algo], alpha=0.10)
        ax2.plot(
            steps,
            act,
            color=COLORS[algo],
            linestyle=":",
            linewidth=1.1,
            alpha=0.6,
            label=f"{LABELS[algo]} (active agents)",
        )
        plotted = True

    if not plotted:
        print("  [skip] active-agents recovery — no timeseries for f=0.3")
        plt.close(fig)
        return

    ax1.axvline(FAILURE_STEP, color="red", linewidth=1.2, linestyle="--", alpha=0.8)
    ax1.text(
        FAILURE_STEP + 10,
        5,
        rf"failure\n$t={FAILURE_STEP}$",
        fontsize=7.5,
        color="red",
        va="bottom",
    )

    ax1.set_xlim(0, 2000)
    ax1.set_ylim(0, 103)
    ax2.set_ylim(0, 55)
    ax1.set_xlabel("Simulation step")
    ax1.set_ylabel(r"Coverage $C(t)$ (%)")
    ax2.set_ylabel("Active agents")
    ax1.set_title("Fault Recovery Trace — Rocky Highland ($N{=}50$, $f{=}0.3$)")

    # Combine legends
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, framealpha=0.9)
    ax1.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_active_agents_recovery.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 5: POI inter-discovery interval  ---------


def fig_poi_inter_discovery() -> None:
    """
    Average number of simulation steps between successive science-POI
    discoveries, computed as a rolling estimate from the coverage curve.

    Derivation:
      - Coverage derivative dC/dt ≈ new cells explored per step (fraction)
      - POI density d = 0.05 → expected POIs per new cell = d
      - Expected POIs discovered at step t = dC/dt × d^{-1} per cell fraction
        More precisely: POIs_found(t) = dC(t) × N_POIs  (where N_POIs ≈ d × N_cells)
      - Inter-discovery interval I(t) = 1 / POIs_found_rate(t)  [steps/POI]

    When I(t) is low, the swarm is finding new POIs rapidly (dense discovery).
    When I(t) grows large, the swarm is covering already-explored territory.
    """
    terrain = "rocky_highland"
    algos = COMPETITIVE_ALGOS
    WINDOW = 60  # steps for rolling derivative

    fig, ax = plt.subplots(figsize=(7, 4.2))
    plotted = False

    for algo in algos:
        ts = load_timeseries(algo, terrain)
        if ts is None:
            continue

        steps = ts["step"].values.astype(float)
        cov = ts["coverage_mean"].values
        repeat_cols = [c for c in ts.columns if c.startswith("cov_r")]
        intervals = []
        if repeat_cols:
            for col in repeat_cols:
                cov_r = ts[col].values.astype(float)
                dcov = np.diff(cov_r, prepend=cov_r[0])
                dcov = np.clip(dcov, 0, None)
                dcov_s = np.clip(smoothed(dcov, window=WINDOW), 1e-6, None)
                intervals.append(POI_DENSITY / dcov_s)
            interval_vals = np.vstack(intervals)
            interval = interval_vals.mean(axis=0)
            ci = (
                1.96 * interval_vals.std(axis=0) / np.sqrt(interval_vals.shape[0])
                if interval_vals.shape[0] > 1
                else np.zeros_like(interval)
            )
        else:
            dcov = np.diff(cov, prepend=cov[0])
            dcov = np.clip(dcov, 0, None)
            dcov_s = np.clip(smoothed(dcov, window=WINDOW), 1e-6, None)
            interval = POI_DENSITY / dcov_s
            ci = np.zeros_like(interval)

        # only plot up to 97% coverage to avoid the flat saturation tail
        mask = cov <= 0.97
        ax.plot(
            steps[mask],
            interval[mask],
            color=COLORS[algo],
            linestyle=LINES[algo],
            linewidth=1.5,
            label=LABELS[algo],
        )
        ax.fill_between(
            steps[mask],
            interval[mask] - ci[mask],
            interval[mask] + ci[mask],
            color=COLORS[algo],
            alpha=0.10,
        )
        plotted = True

    if not plotted:
        print("  [skip] POI inter-discovery — no timeseries")
        plt.close(fig)
        return

    ax.set_xlim(0, 2000)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Mean steps between POI discoveries")
    ax.set_title(
        "POI Inter-Discovery Interval — Rocky Highland ($N{=}50$, $f{=}0$)\n"
        r"Derived from coverage derivative; POI density $d{=}0.05$"
    )
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_poi_inter_discovery.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 6: Cumulative POI discovery CDF ---------


def fig_poi_discovery_cdf() -> None:
    """
    For each algorithm: fraction of all science POIs that have been visited
    by simulation step t, estimated as C(t) / 1.0 (since POIs are uniformly
    distributed among explorable cells, coverage fraction ≈ POI discovery
    fraction under uniform sampling).

    This gives a compact view of HOW QUICKLY each algorithm locates points
    of interest, independent of whether it explicitly collects science.
    """
    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = COMPETITIVE_ALGOS

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    for ax, terrain in zip(axes, terrains):
        plotted = False
        for algo in algos:
            ts = load_timeseries(algo, terrain)
            if ts is None:
                continue
            steps = ts["step"].values
            # Coverage fraction ≈ expected fraction of POIs encountered
            cdf = ts["coverage_mean"].values
            ci = ts["coverage_ci95"].values
            ax.plot(
                steps,
                cdf * 100,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.5,
                label=LABELS[algo],
            )
            ax.fill_between(
                steps, (cdf - ci) * 100, (cdf + ci) * 100, color=COLORS[algo], alpha=0.10
            )
            plotted = True

        # Reference lines
        for thresh, label in [(50, "50 %"), (80, "80 %"), (95, "95 %")]:
            ax.axhline(thresh, color="grey", linewidth=0.5, linestyle=":", alpha=0.7)
            if terrain == "open_plain":
                ax.text(-30, thresh + 0.5, label, fontsize=6.5, color="grey", ha="right")

        ax.set_xlim(0, 2000)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Simulation step")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="grey"
            )

    axes[0].set_ylabel("POIs encountered (%)")
    # Single shared legend below the figure
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(algos),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
            framealpha=0.9,
        )
    fig.suptitle(
        (
            r"Cumulative POI Discovery — $N{=}50$, $f{=}0$ "
            r"(coverage fraction $\approx$ POI encounter fraction)"
        ),
        fontsize=10,
        y=1.01,
    )
    fname = FIG_OUT / "fig_poi_discovery_cdf.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 7: Time-to-threshold grouped bar chart ---------


def fig_time_to_threshold() -> None:
    """
    Grouped bar chart: for each algorithm on rocky_highland.
    Uses raw_results.csv (not timeseries).
    Algorithms that never reach a threshold show a 'DNR' bar at max_steps.
    """
    if not RAW_CSV.exists():
        print("  [skip] time-to-threshold — raw_results.csv not found")
        return

    df = _read_raw_results()
    sub = _nominal_rows(df)
    sub = sub[sub["terrain_profile"] == "rocky_highland"]
    if sub.empty:
        print("  [skip] time-to-threshold — no matching rows")
        return

    algos = [a for a in ALL_ALGOS if a in sub["algorithm"].values]
    thresholds = [
        ("time_to_80", "$T_{0.80}$"),
        ("time_to_90", "$T_{0.90}$"),
        ("time_to_95", "$T_{0.95}$"),
    ]
    MAX_STEPS = 2000

    x = np.arange(len(algos))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for ti, (col, label) in enumerate(thresholds):
        means, errs = [], []
        for algo in algos:
            rows = sub[sub["algorithm"] == algo][col]
            # -1 means DNR; treat as MAX_STEPS for plotting
            vals = rows.replace(-1, MAX_STEPS).dropna().values
            if len(vals) == 0:
                means.append(MAX_STEPS)
                errs.append(0)
            else:
                means.append(float(np.mean(vals)))
                errs.append(1.96 * float(np.std(vals)) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
        offset = (ti - 1) * w
        bars = ax.bar(
            x + offset,
            means,
            w * 0.88,
            yerr=errs,
            capsize=3,
            color=[f"C{ti}"] * len(algos),
            label=label,
            alpha=0.82,
        )
        # Annotate DNR
        for bar, algo, mean in zip(bars, algos, means):
            if mean >= MAX_STEPS - 5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 20,
                    "DNR",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="red",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(a, a) for a in algos], rotation=22, ha="right")
    ax.set_ylim(0, MAX_STEPS * 1.12)
    ax.axhline(MAX_STEPS, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_ylabel("Steps to reach threshold")
    ax.set_title(
        "Time to Coverage Threshold — Rocky Highland ($N{=}50$, $f{=}0$)\n"
        r"DNR = did not reach threshold within 2\,000 steps"
    )
    ax.legend(title="Threshold", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fname = FIG_OUT / "fig_time_to_threshold.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 8: Scientific return heatmap ---------


def fig_science_heatmap() -> None:
    if not RAW_CSV.exists():
        print("  [skip] science heatmap — raw_results.csv not found")
        return

    df = _read_raw_results()
    sub = _nominal_rows(df)

    if sub.empty:
        print("  [skip] science heatmap — no matching rows")
        return

    algos = [a for a in ALL_ALGOS if a in sub["algorithm"].unique()]
    terrains = ["open_plain", "rocky_highland", "crater_complex"]

    pivot = (
        sub.groupby(["algorithm", "terrain_profile"])["scientific_return"]
        .mean()
        .unstack("terrain_profile")
        .reindex(index=algos, columns=terrains)
    )

    # normalise per terrain column so colours are comparable
    norm_pivot = pivot / pivot.max(axis=0)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    cmap = plt.cm.YlGn
    im = ax.imshow(norm_pivot.values, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(terrains)))
    ax.set_xticklabels([TERRAIN_LABELS[t] for t in terrains])
    ax.set_yticks(range(len(algos)))
    ax.set_yticklabels([LABELS.get(a, a) for a in algos])

    for i, algo in enumerate(algos):
        for j, terrain in enumerate(terrains):
            raw_val = pivot.loc[algo, terrain] if not pd.isna(pivot.loc[algo, terrain]) else 0
            norm_val = (
                norm_pivot.loc[algo, terrain] if not pd.isna(norm_pivot.loc[algo, terrain]) else 0
            )
            text_color = "white" if norm_val > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{raw_val:.0f}",
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
                fontweight="bold",
            )

    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.03, label="Normalised scientific return")
    ax.set_title(
        "Scientific Return Heatmap ($N{=}50$, $f{=}0$)\n" "Cell values: mean raw science collected"
    )
    ax.set_xlabel("Terrain Profile")
    ax.set_ylabel("Algorithm")
    fig.tight_layout()
    fname = FIG_OUT / "fig_science_heatmap.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 9: Fault tolerance  ---------


def fig_fault_tolerance() -> None:
    if not RAW_CSV.exists():
        print("  [skip] fault tolerance — raw_results.csv not found")
        return

    df = _read_raw_results()
    sub = _fault_rows(df)
    if sub.empty:
        print("  [skip] fault tolerance — no matching rows")
        return

    algos = [a for a in COMPETITIVE_ALGOS if a in sub["algorithm"].unique()]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    markers = {"greedy_nearest": "x", "aco": "^", "hermes": "D", "market": "s", "ares": "o"}

    for algo in algos:
        rows = sub[sub["algorithm"] == algo]
        base = rows[rows["failure_rate"] == 0.0]["final_coverage"].mean()
        if pd.isna(base) or base == 0:
            continue
        frates = sorted(rows["failure_rate"].unique())
        phis = []
        errs = []
        for fr in frates:
            vals = rows[rows["failure_rate"] == fr]["final_coverage"].values
            phi_vals = vals / base
            phi, ci = _mean_ci95(phi_vals)
            phis.append(phi)
            errs.append(ci)
        frates_arr = np.array(frates, dtype=float)
        phis_arr = np.array(phis, dtype=float)
        errs_arr = np.array(errs, dtype=float)
        ax.plot(
            frates_arr,
            phis_arr,
            color=COLORS[algo],
            linestyle=LINES[algo],
            marker=markers.get(algo, "o"),
            markersize=5,
            linewidth=1.5,
            label=LABELS[algo],
        )
        ax.fill_between(
            frates_arr, phis_arr - errs_arr, phis_arr + errs_arr, color=COLORS[algo], alpha=0.12
        )

    ax.axhline(0.70, color="black", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.text(0.52, 0.71, r"target $\Phi \geq 0.70$", fontsize=7.5, va="bottom")
    ax.set_xlim(-0.02, 0.55)
    ax.set_ylim(0.3, 1.05)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.5])
    ax.set_xlabel("Failure fraction $f$")
    ax.set_ylabel(r"Fault Tolerance Index $\Phi(f)$")
    ax.set_title("Fault Tolerance — Rocky Highland ($N{=}50$)")
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_fault_tolerance.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


def fig_fault_impact_zoom() -> None:
    """Two-panel Rocky Highland fault summary used in the main RQ2 section."""
    if not RAW_CSV.exists():
        print("  [skip] fault impact zoom — raw_results.csv not found")
        return

    df = _read_raw_results()
    sub = _fault_rows(df)
    if sub.empty:
        print("  [skip] fault impact zoom — no matching rows")
        return

    def paired_ratio(rows: pd.DataFrame, metric: str, failure_rate: float) -> tuple[float, float]:
        metric_by_repeat = rows.groupby(["failure_rate", "repeat"], as_index=False)[metric].mean()
        base = metric_by_repeat[metric_by_repeat["failure_rate"] == 0.0][["repeat", metric]].rename(
            columns={metric: "base"}
        )
        fail = metric_by_repeat[metric_by_repeat["failure_rate"] == failure_rate][
            ["repeat", metric]
        ].rename(columns={metric: "fail"})
        paired = base.merge(fail, on="repeat", how="inner")
        if paired.empty:
            return float("nan"), 0.0
        ratios = paired["fail"].to_numpy(dtype=float) / np.clip(
            paired["base"].to_numpy(dtype=float), 1e-9, None
        )
        return _mean_ci95(ratios)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharex=True)
    left, right = axes
    markers = {
        "single_rover": "o",
        "greedy_nearest": "x",
        "aco": "^",
        "market": "s",
        "ares": "D",
        "hermes": "P",
    }

    fault_algos = [a for a in ALL_ALGOS if a != "single_rover"]
    for algo in [a for a in fault_algos if a in sub["algorithm"].unique()]:
        rows = sub[sub["algorithm"] == algo]
        frates = sorted(float(f) for f in rows["failure_rate"].dropna().unique())
        cov_means, cov_errs, sci_means, sci_errs = [], [], [], []
        for fr in frates:
            cov_mean, cov_ci = paired_ratio(rows, "final_coverage", fr)
            sci_mean, sci_ci = paired_ratio(rows, "scientific_return", fr)
            cov_means.append(cov_mean)
            cov_errs.append(cov_ci)
            sci_means.append(sci_mean)
            sci_errs.append(sci_ci)

        x_pos = np.arange(len(frates), dtype=float)
        cov_means_arr = np.array(cov_means, dtype=float)
        cov_errs_arr = np.array(cov_errs, dtype=float)
        sci_means_arr = np.array(sci_means, dtype=float)
        sci_errs_arr = np.array(sci_errs, dtype=float)

        for ax, vals, errs in (
            (left, cov_means_arr, cov_errs_arr),
            (right, sci_means_arr, sci_errs_arr),
        ):
            ax.plot(
                x_pos,
                vals,
                color=COLORS[algo],
                linestyle=LINES[algo],
                marker=markers.get(algo, "o"),
                markersize=5,
                linewidth=1.5,
                label=LABELS[algo],
            )
            ax.fill_between(x_pos, vals - errs, vals + errs, color=COLORS[algo], alpha=0.12)

    left.set_title("Coverage Retention", fontsize=10)
    left.set_ylabel(r"Retention ratio $C_f / C_0$")
    left.set_ylim(0.994, 1.004)
    left.yaxis.set_major_locator(mticker.MultipleLocator(0.002))
    left.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    left.grid(True, alpha=0.25)

    right.set_title("Scientific Return Retention", fontsize=10)
    right.set_ylabel(r"Retention ratio $S_f / S_0$")
    right.set_ylim(0.84, 1.03)
    right.yaxis.set_major_locator(mticker.MultipleLocator(0.04))
    right.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    right.grid(True, alpha=0.25)

    for ax in axes:
        ax.set_xlim(-0.25, 4.25)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.5"])
        ax.set_xlabel("Failure fraction $f$")

    handles, labels = left.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.05)
        )
    fig.suptitle(r"Fault Impact Summary — Rocky Highland ($N{=}50$)", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fname = FIG_OUT / "fig_fault_impact_zoom.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 10: Science return bar chart (per terrain) ---------


def fig_science_bars() -> None:
    """Grouped bar chart: mean scientific return per algorithm per terrain.
    Replaces the heatmap as the primary science figure — absolute values
    are easier to compare and the novel algorithms are highlighted."""
    if not RAW_CSV.exists():
        return
    df = _read_raw_results()
    sub = _nominal_rows(df)
    if sub.empty:
        return

    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = [a for a in COMPETITIVE_ALGOS if a in sub["algorithm"].unique()]

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(algos))
    w = 0.26

    for ti, terrain in enumerate(terrains):
        means, errs = [], []
        for algo in algos:
            rows = sub[(sub["algorithm"] == algo) & (sub["terrain_profile"] == terrain)][
                "scientific_return"
            ]
            vals = rows.dropna().values
            if len(vals) == 0:
                means.append(0)
                errs.append(0)
                continue
            means.append(float(np.mean(vals)))
            errs.append(1.96 * float(np.std(vals)) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
        offset = (ti - 1) * w
        ax.bar(
            x + offset,
            means,
            w * 0.92,
            yerr=errs,
            capsize=3,
            label=TERRAIN_LABELS[terrain],
            alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(a, a) for a in algos], rotation=20, ha="right")
    ax.set_ylabel("Scientific Return $S$ (mean)")
    ax.set_title(r"Scientific Return by Algorithm and Terrain ($N{=}50$, $f{=}0$)")
    ax.legend(title="Terrain", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fname = FIG_OUT / "fig_science_bars.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


def fig_scalability_speed_cost() -> None:
    """Rocky Highland scalability summary: time-to-95 and message cost vs swarm size."""
    if not RAW_CSV.exists():
        print("  [skip] scalability speed/cost — raw_results.csv not found")
        return

    df = _read_raw_results()
    sub = _scalability_rows(df)
    if sub.empty:
        print("  [skip] scalability speed/cost — no matching rows")
        return

    algos = [
        a
        for a in ["greedy_nearest", "aco", "market", "ares", "hermes"]
        if a in sub["algorithm"].unique()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharex=True)
    left, right = axes

    for algo in algos:
        rows = sub[sub["algorithm"] == algo].sort_values("n_agents")
        if rows.empty:
            continue
        t95 = rows["time_to_95"].replace(-1, 2000).to_numpy(dtype=float)
        t95_ci = (
            rows["time_to_95_ci95"].replace(np.nan, 0.0).to_numpy(dtype=float)
            if "time_to_95_ci95" in rows.columns
            else np.zeros(len(rows))
        )
        comm = rows["comm_overhead"].to_numpy(dtype=float)
        comm_ci = (
            rows["comm_overhead_ci95"].replace(np.nan, 0.0).to_numpy(dtype=float)
            if "comm_overhead_ci95" in rows.columns
            else np.zeros(len(rows))
        )
        n_vals = rows["n_agents"].to_numpy(dtype=float)

        left.plot(
            n_vals,
            t95,
            color=COLORS[algo],
            linestyle=LINES[algo],
            marker="o",
            linewidth=1.6,
            label=LABELS[algo],
        )
        left.fill_between(n_vals, t95 - t95_ci, t95 + t95_ci, color=COLORS[algo], alpha=0.12)

        right.plot(
            n_vals,
            comm,
            color=COLORS[algo],
            linestyle=LINES[algo],
            marker="o",
            linewidth=1.6,
            label=LABELS[algo],
        )
        right.fill_between(n_vals, comm - comm_ci, comm + comm_ci, color=COLORS[algo], alpha=0.12)

    left.set_title(r"Speed: $T_{0.95}$", fontsize=10)
    left.set_ylabel(r"Steps to 95\% coverage")
    left.grid(True, alpha=0.25)

    right.set_title(r"Coordination cost: $\bar{M}$", fontsize=10)
    right.set_ylabel("Messages per agent")
    right.grid(True, alpha=0.25)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100, 200])
        ax.set_xticklabels(["1", "5", "10", "25", "50", "100", "200"])
        ax.set_xlabel("Swarm size $N$")

    handles, labels = left.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.05)
        )
    fig.suptitle("Scalability on Rocky Highland Under the Default Composition", fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fname = FIG_OUT / "fig_scalability_speed_cost.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 10b–d: Composition sensitivity ---------


def _composition_rows() -> pd.DataFrame:
    if not RAW_CSV.exists():
        return pd.DataFrame()
    df = _read_raw_results()
    return _composition_rows_df(df)


def _composition_order(df: pd.DataFrame) -> list[str]:
    preferred = [
        "default",
        "ground_heavy",
        "scout_heavy",
        "relay_heavy",
        "no_relays",
    ]
    if "composition_label" not in df.columns:
        return ["default"]
    present = list(dict.fromkeys(df["composition_label"].dropna().tolist()))
    ordered = [label for label in preferred if label in present]
    ordered.extend(label for label in present if label not in ordered)
    return ordered


def _composition_tick_labels(labels_in_order: list[str]) -> list[str]:
    label_map = {
        "default": "60/25/15",
        "ground_heavy": "75/15/10",
        "scout_heavy": "45/40/15",
        "relay_heavy": "50/20/30",
        "no_relays": "70/30/0",
    }
    return [label_map.get(label, label.replace("_", " ")) for label in labels_in_order]


def fig_composition_coverage() -> None:
    sub = _composition_rows()
    sub = sub[sub["failure_rate"] == 0.0]
    if sub.empty:
        print("  [skip] composition coverage — no matching rows")
        return

    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = [algo for algo in ["ares", "hermes"] if algo in set(sub["algorithm"])]
    comp_order = _composition_order(sub)
    x = np.arange(len(comp_order))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    plotted_values: list[float] = []

    for ax, terrain in zip(axes, terrains):
        plotted = False
        for algo in algos:
            rows = sub[(sub["terrain_profile"] == terrain) & (sub["algorithm"] == algo)]
            if rows.empty:
                continue
            means, cis = [], []
            for comp in comp_order:
                vals = (
                    rows[rows["composition_label"] == comp]["final_coverage"]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                mean, ci = _mean_ci95(vals)
                means.append(mean * 100 if not np.isnan(mean) else np.nan)
                cis.append(ci * 100)
            means_arr = np.array(means, dtype=float)
            cis_arr = np.array(cis, dtype=float)
            finite = np.isfinite(means_arr)
            if np.any(finite):
                plotted_values.extend((means_arr[finite] - cis_arr[finite]).tolist())
                plotted_values.extend((means_arr[finite] + cis_arr[finite]).tolist())
            ax.plot(
                x,
                means_arr,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.5,
                marker="o",
                markersize=4,
                label=LABELS[algo],
            )
            ax.fill_between(
                x, means_arr - cis_arr, means_arr + cis_arr, color=COLORS[algo], alpha=0.10
            )
            plotted = True

        ax.axhline(95, color="black", linewidth=0.6, linestyle=":", alpha=0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(_composition_tick_labels(comp_order), rotation=22, ha="right")
        ax.set_xlabel("Composition (R/S/L %)")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="grey"
            )

    axes[0].set_ylabel(r"Final coverage $C(2000)$ (%)")
    if plotted_values:
        lo = max(95.0, float(np.nanmin(plotted_values)) - 0.35)
        hi = min(100.5, float(np.nanmax(plotted_values)) + 0.35)
        if hi - lo < 1.5:
            mid = (hi + lo) / 2
            lo, hi = mid - 0.75, mid + 0.75
        axes[0].set_ylim(lo, hi)
    else:
        axes[0].set_ylim(95, 100.5)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=max(1, len(algos)),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
            framealpha=0.9,
        )
    fig.suptitle(
        r"Composition Sensitivity — Final Coverage ($N{=}50$, $f{=}0$)",
        fontsize=10,
        y=1.01,
    )
    fname = FIG_OUT / "fig_composition_coverage.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


def fig_composition_science() -> None:
    sub = _composition_rows()
    sub = sub[sub["failure_rate"] == 0.0]
    if sub.empty:
        print("  [skip] composition science — no matching rows")
        return

    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = [algo for algo in ["ares", "hermes"] if algo in set(sub["algorithm"])]
    comp_order = _composition_order(sub)
    x = np.arange(len(comp_order))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    for ax, terrain in zip(axes, terrains):
        plotted = False
        for algo in algos:
            rows = sub[(sub["terrain_profile"] == terrain) & (sub["algorithm"] == algo)]
            if rows.empty:
                continue
            means, cis = [], []
            for comp in comp_order:
                vals = (
                    rows[rows["composition_label"] == comp]["scientific_return"]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                mean, ci = _mean_ci95(vals)
                means.append(mean)
                cis.append(ci)
            means_arr = np.array(means, dtype=float)
            cis_arr = np.array(cis, dtype=float)
            ax.plot(
                x,
                means_arr,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.5,
                marker="o",
                markersize=4,
                label=LABELS[algo],
            )
            ax.fill_between(
                x, means_arr - cis_arr, means_arr + cis_arr, color=COLORS[algo], alpha=0.10
            )
            plotted = True

        ax.set_xticks(x)
        ax.set_xticklabels(_composition_tick_labels(comp_order), rotation=22, ha="right")
        ax.set_xlabel("Composition (R/S/L %)")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="grey"
            )

    axes[0].set_ylabel(r"Scientific return $S$")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=max(1, len(algos)),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
            framealpha=0.9,
        )
    fig.suptitle(
        r"Composition Sensitivity — Scientific Return ($N{=}50$, $f{=}0$)",
        fontsize=10,
        y=1.01,
    )
    fname = FIG_OUT / "fig_composition_science.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


def fig_composition_resilience() -> None:
    sub = _composition_rows()
    if sub.empty:
        print("  [skip] composition resilience — no matching rows")
        return

    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = [algo for algo in ["ares", "hermes"] if algo in set(sub["algorithm"])]
    comp_order = _composition_order(sub)
    x = np.arange(len(comp_order))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    plotted_values: list[float] = []

    for ax, terrain in zip(axes, terrains):
        plotted = False
        for algo in algos:
            rows = sub[(sub["terrain_profile"] == terrain) & (sub["algorithm"] == algo)]
            if rows.empty:
                continue
            means, cis = [], []
            for comp in comp_order:
                base = (
                    rows[(rows["composition_label"] == comp) & (rows["failure_rate"] == 0.0)][
                        "final_coverage"
                    ]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                fail = (
                    rows[(rows["composition_label"] == comp) & (rows["failure_rate"] == 0.3)][
                        "final_coverage"
                    ]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                if len(base) == 0 or len(fail) == 0:
                    means.append(np.nan)
                    cis.append(0.0)
                    continue
                n = min(len(base), len(fail))
                phi_vals = fail[:n] / np.clip(base[:n], 1e-9, None)
                mean, ci = _mean_ci95(phi_vals)
                means.append(mean)
                cis.append(ci)
            means_arr = np.array(means, dtype=float)
            cis_arr = np.array(cis, dtype=float)
            finite = np.isfinite(means_arr)
            if np.any(finite):
                plotted_values.extend((means_arr[finite] - cis_arr[finite]).tolist())
                plotted_values.extend((means_arr[finite] + cis_arr[finite]).tolist())
            ax.plot(
                x,
                means_arr,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.5,
                marker="o",
                markersize=4,
                label=LABELS[algo],
            )
            ax.fill_between(
                x, means_arr - cis_arr, means_arr + cis_arr, color=COLORS[algo], alpha=0.10
            )
            plotted = True

        ax.axhline(0.70, color="black", linewidth=0.6, linestyle="--", alpha=0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(_composition_tick_labels(comp_order), rotation=22, ha="right")
        ax.set_xlabel("Composition (R/S/L %)")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="grey"
            )

    axes[0].set_ylabel(r"Fault tolerance index $\Phi(0.3)$")
    if plotted_values:
        lo = max(0.95, float(np.nanmin(plotted_values)) - 0.015)
        hi = min(1.02, float(np.nanmax(plotted_values)) + 0.015)
        if hi - lo < 0.04:
            mid = (hi + lo) / 2
            lo, hi = mid - 0.02, mid + 0.02
        axes[0].set_ylim(lo, hi)
    else:
        axes[0].set_ylim(0.95, 1.02)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=max(1, len(algos)),
            fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
            framealpha=0.9,
        )
    fig.suptitle(
        r"Composition Sensitivity — Fault Tolerance ($N{=}50$, $f{=}0.3$)",
        fontsize=10,
        y=1.01,
    )
    fname = FIG_OUT / "fig_composition_resilience.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 11: Science accumulation over time  ---------


def _final_science_mean(algo: str, terrain: str) -> float | None:
    """Mean terminal scientific_return across repeats from raw_results.csv."""
    if not RAW_CSV.exists():
        return None
    df = _read_raw_results()
    rows = _nominal_rows(df)
    rows = rows[(rows["algorithm"] == algo) & (rows["terrain_profile"] == terrain)]
    vals = rows["scientific_return"].dropna().values
    return float(np.mean(vals)) if len(vals) else None


def fig_science_vs_time() -> None:
    """Cumulative science collected vs simulation step.

    Uses the real `science_collected` timeseries column when available
    (produced by runs after the simulator upgrade).  Falls back to an
    estimate S(t) ≈ (coverage(t) / C_final) × S_final when only coverage
    timeseries exist — this is accurate under the uniform-POI-distribution
    assumption and lets existing runs produce the figure.
    """
    terrain = "rocky_highland"
    algos = ALL_ALGOS

    fig, ax = plt.subplots(figsize=(7, 4.2))
    plotted = False
    estimated = False
    for algo in algos:
        ts = load_timeseries(algo, terrain)
        if ts is None:
            continue
        steps = ts["step"].values

        if "science_mean" in ts.columns:
            mean = ts["science_mean"].values
            ci = ts["science_ci95"].values
        else:
            # fallback: coverage-scaled estimate
            s_final = _final_science_mean(algo, terrain)
            if s_final is None:
                continue
            cov = ts["coverage_mean"].values
            c_final = cov[-1] if cov[-1] > 0 else 1.0
            mean = cov / c_final * s_final
            ci = ts["coverage_ci95"].values / c_final * s_final
            estimated = True

        ax.plot(
            steps,
            mean,
            color=COLORS[algo],
            linestyle=LINES[algo],
            linewidth=1.6,
            label=LABELS[algo],
        )
        ax.fill_between(steps, mean - ci, mean + ci, color=COLORS[algo], alpha=0.12)
        plotted = True

    if not plotted:
        print("  [skip] science-vs-time — no data")
        plt.close(fig)
        return

    ax.set_xlim(0, 2000)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel(r"Cumulative Scientific Return $S(t)$")
    suffix = " (coverage-scaled estimate)" if estimated else ""
    ax.set_title(r"Science Accumulation — Rocky Highland ($N{=}50$, $f{=}0$)" + suffix)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_science_vs_time.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}" + ("  [estimated]" if estimated else "  [measured]"))


# Figure 11b: Fraction of science targets visited over time  ---------


def fig_science_targets_visited() -> None:
    """Fraction of all science POIs encountered by simulation step t,
    expressed as a percentage.  Under uniform POI distribution, this equals
    the coverage fraction — but renders the *mission-relevant* quantity
    (how much of the science map has been swept) directly.

    When the real `science_collected` timeseries is present, uses it and
    normalises by the terminal value across all algorithms (common ceiling).
    """
    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    algos = ALL_ALGOS

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    fig.subplots_adjust(wspace=0.08, bottom=0.20)

    for ax, terrain in zip(axes, terrains):
        # determine per-terrain ceiling (max S across algorithms)
        s_max = 0.0
        for a in algos:
            s = _final_science_mean(a, terrain)
            if s and s > s_max:
                s_max = s

        plotted = False
        for algo in algos:
            ts = load_timeseries(algo, terrain)
            if ts is None:
                continue
            steps = ts["step"].values

            if "science_mean" in ts.columns and s_max > 0:
                frac = ts["science_mean"].values / s_max * 100.0
                ci = ts["science_ci95"].values / s_max * 100.0
            else:
                s_final = _final_science_mean(algo, terrain)
                if s_final is None or s_max == 0:
                    continue
                cov = ts["coverage_mean"].values
                c_final = cov[-1] if cov[-1] > 0 else 1.0
                est_s = cov / c_final * s_final
                frac = est_s / s_max * 100.0
                ci = ts["coverage_ci95"].values / c_final * s_final / s_max * 100.0

            ax.plot(
                steps,
                frac,
                color=COLORS[algo],
                linestyle=LINES[algo],
                linewidth=1.5,
                label=LABELS[algo],
            )
            ax.fill_between(steps, frac - ci, frac + ci, color=COLORS[algo], alpha=0.10)
            plotted = True

        ax.axhline(100, color="grey", linewidth=0.5, linestyle=":", alpha=0.7)
        ax.set_xlim(0, 2000)
        ax.set_ylim(0, 115)
        ax.set_xlabel("Simulation step")
        ax.set_title(TERRAIN_LABELS[terrain], fontsize=10)
        ax.grid(True, alpha=0.2)
        if not plotted:
            ax.text(
                0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="grey"
            )

    axes[0].set_ylabel(r"Science targets visited (\% of best algorithm)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(algos),
            fontsize=8,
            bbox_to_anchor=(0.5, 0.01),
            framealpha=0.9,
        )
    fig.suptitle(r"Science Targets Visited Over Time — $N{=}50$, $f{=}0$", fontsize=10, y=1.01)
    fname = FIG_OUT / "fig_science_targets_visited.pdf"
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 12: coverage speed vs scientific return ---------


def fig_pareto_coverage_science() -> None:
    """Scatter each (algorithm, terrain) cell on the (T_80, S) plane.
    Top-left is ideal: fast coverage AND high science return."""
    if not RAW_CSV.exists():
        return
    df = _read_raw_results()
    sub = _nominal_rows(df)
    if sub.empty:
        return

    algos = [a for a in COMPETITIVE_ALGOS if a in sub["algorithm"].unique()]
    terrains = ["open_plain", "rocky_highland", "crater_complex"]
    markers = {"open_plain": "o", "rocky_highland": "s", "crater_complex": "^"}

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for algo in algos:
        for terrain in terrains:
            rows = sub[(sub["algorithm"] == algo) & (sub["terrain_profile"] == terrain)]
            if rows.empty:
                continue
            t80 = rows["time_to_80"].replace(-1, np.nan).dropna().values
            sci = rows["scientific_return"].dropna().values
            if len(t80) == 0 or len(sci) == 0:
                continue
            ax.scatter(
                float(np.mean(t80)),
                float(np.mean(sci)),
                s=110,
                color=COLORS[algo],
                marker=markers[terrain],
                edgecolor="black",
                linewidth=0.6,
                alpha=0.88,
            )

    # legends (algorithm colour + terrain marker)
    from matplotlib.lines import Line2D

    colour_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS[a],
            markersize=9,
            markeredgecolor="black",
            label=LABELS[a],
        )
        for a in algos
    ]
    marker_handles = [
        Line2D(
            [0],
            [0],
            marker=markers[t],
            color="black",
            markerfacecolor="#dddddd",
            linestyle="",
            markersize=9,
            label=TERRAIN_LABELS[t],
        )
        for t in terrains
    ]
    leg1 = ax.legend(
        handles=colour_handles, loc="upper right", title="Algorithm", framealpha=0.9, fontsize=8
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=marker_handles, loc="lower right", title="Terrain", framealpha=0.9, fontsize=8
    )

    ax.set_xlabel(r"Time to 80\% coverage $T_{0.80}$ (steps, lower is better)")
    ax.set_ylabel(r"Scientific Return $S$ (higher is better)")
    ax.set_title(r"Coverage-vs-Science Pareto ($N{=}50$, $f{=}0$)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fname = FIG_OUT / "fig_pareto_coverage_science.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 13: Scientific return under failure ---------


def fig_science_under_failure() -> None:
    """Mean scientific return vs failure fraction f on rocky_highland —
    the science-focused analogue of the fault-tolerance plot."""
    if not RAW_CSV.exists():
        return
    df = _read_raw_results()
    sub = _fault_rows(df)
    if sub.empty:
        return

    algos = [a for a in COMPETITIVE_ALGOS if a in sub["algorithm"].unique()]
    markers = {"greedy_nearest": "x", "aco": "^", "hermes": "D", "market": "s", "ares": "o"}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for algo in algos:
        rows = sub[sub["algorithm"] == algo]
        frates = sorted(rows["failure_rate"].unique())
        means, errs = [], []
        for fr in frates:
            vals = rows[rows["failure_rate"] == fr]["scientific_return"].values
            if len(vals) == 0:
                means.append(np.nan)
                errs.append(0)
                continue
            mean, ci = _mean_ci95(vals)
            means.append(mean)
            errs.append(ci)
        frates_arr = np.array(frates, dtype=float)
        means_arr = np.array(means, dtype=float)
        errs_arr = np.array(errs, dtype=float)
        ax.plot(
            frates_arr,
            means_arr,
            color=COLORS[algo],
            linestyle=LINES[algo],
            marker=markers.get(algo, "o"),
            markersize=5,
            linewidth=1.5,
            label=LABELS[algo],
        )
        ax.fill_between(
            frates_arr, means_arr - errs_arr, means_arr + errs_arr, color=COLORS[algo], alpha=0.12
        )

    ax.set_xlim(-0.02, 0.55)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.5])
    ax.set_xlabel("Failure fraction $f$")
    ax.set_ylabel("Scientific Return $S$")
    ax.set_title(r"Scientific Return Under Failure — Rocky Highland ($N{=}50$)")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fname = FIG_OUT / "fig_science_under_failure.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


# Figure 14: Scientific return per unit energy (efficiency of return) ---------


def fig_science_per_energy() -> None:
    """S per message (comm overhead proxy for energy / effort).
    Higher = more science extracted per unit coordination cost."""
    if not RAW_CSV.exists():
        return
    df = _read_raw_results()
    sub = _nominal_rows(df)
    if sub.empty:
        return

    algos = [a for a in COMPETITIVE_ALGOS if a in sub["algorithm"].unique()]
    terrains = ["open_plain", "rocky_highland", "crater_complex"]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(algos))
    w = 0.26
    for ti, terrain in enumerate(terrains):
        vals = []
        for algo in algos:
            rows = sub[(sub["algorithm"] == algo) & (sub["terrain_profile"] == terrain)]
            if rows.empty:
                vals.append(0)
                continue
            s = rows["scientific_return"].mean()
            m = rows["comm_overhead"].mean()
            vals.append(s / m if m > 0 else 0)
        offset = (ti - 1) * w
        ax.bar(x + offset, vals, w * 0.92, label=TERRAIN_LABELS[terrain], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(a, a) for a in algos], rotation=20, ha="right")
    ax.set_ylabel(r"Science per message $S / \bar{M}$")
    ax.set_title(r"Scientific Return per Unit Communication ($N{=}50$, $f{=}0$)")
    ax.legend(title="Terrain", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fname = FIG_OUT / "fig_science_per_energy.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


def _preferred_rows(df: pd.DataFrame, experiment_set: str) -> pd.DataFrame:
    if "experiment_set" not in df.columns:
        return df
    preferred = df[df["experiment_set"] == experiment_set]
    return preferred if not preferred.empty else df


def fig_kpi_scorecard() -> None:
    """Normalised all-algorithm scorecard for the main dissertation KPIs.

    This deliberately complements the detailed line plots: one compact figure
    shows where each algorithm wins once coverage, speed, efficiency, messages,
    science return, and resilience are considered together.
    """
    if not RAW_CSV.exists():
        print("  [skip] KPI scorecard — raw_results.csv not found")
        return

    df = _read_raw_results()
    base = _nominal_rows(df)
    if base.empty:
        print("  [skip] KPI scorecard — no N=50, f=0 rows")
        return

    fault = _fault_rows(df)
    failure_levels = sorted(float(f) for f in fault["failure_rate"].dropna().unique() if f > 0)
    fault_level = 0.5 if 0.5 in failure_levels else (failure_levels[-1] if failure_levels else None)

    raw_metrics: dict[str, dict[str, float]] = {
        "Coverage": {},
        "Speed": {},
        "Efficiency": {},
        "Comm thrift": {},
        "Science": {},
    }
    if fault_level is not None:
        raw_metrics[f"Fault f={fault_level:g}"] = {}

    for algo in ALL_ALGOS:
        rows = base[base["algorithm"] == algo]
        if rows.empty:
            continue

        raw_metrics["Coverage"][algo] = float(rows["final_coverage"].mean())
        t95 = rows["time_to_95"].replace(-1, 2000).dropna()
        raw_metrics["Speed"][algo] = float(t95.mean()) if not t95.empty else np.nan
        raw_metrics["Efficiency"][algo] = float(rows["exploration_eff"].mean())
        raw_metrics["Comm thrift"][algo] = float(rows["comm_overhead"].mean())
        raw_metrics["Science"][algo] = float(rows["scientific_return"].mean())

        if fault_level is not None:
            frows = fault[fault["algorithm"] == algo]
            base_cov = frows[frows["failure_rate"] == 0.0]["final_coverage"].mean()
            fail_cov = frows[frows["failure_rate"] == fault_level]["final_coverage"].mean()
            if pd.notna(base_cov) and base_cov > 0 and pd.notna(fail_cov):
                raw_metrics[f"Fault f={fault_level:g}"][algo] = float(fail_cov / base_cov)
            else:
                raw_metrics[f"Fault f={fault_level:g}"][algo] = np.nan

    metric_names = list(raw_metrics.keys())
    algos = [a for a in ALL_ALGOS if any(a in raw_metrics[m] for m in metric_names)]
    if not algos:
        print("  [skip] KPI scorecard — no algorithm rows")
        return

    raw = np.full((len(algos), len(metric_names)), np.nan)
    scores = np.full_like(raw, np.nan, dtype=float)
    lower_is_better = {"Speed", "Comm thrift"}

    for j, metric in enumerate(metric_names):
        vals = np.array([raw_metrics[metric].get(a, np.nan) for a in algos], dtype=float)
        raw[:, j] = vals
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            continue
        lo, hi = float(np.min(valid)), float(np.max(valid))
        if np.isclose(lo, hi):
            norm = np.ones_like(vals, dtype=float)
        else:
            norm = (vals - lo) / (hi - lo)
        if metric in lower_is_better:
            norm = 1.0 - norm
        scores[:, j] = norm

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.ma.masked_invalid(scores), vmin=0, vmax=1, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, rotation=25, ha="right")
    ax.set_yticks(range(len(algos)))
    ax.set_yticklabels([LABELS.get(a, a) for a in algos])

    def fmt(metric: str, value: float) -> str:
        if pd.isna(value):
            return "n/a"
        if metric == "Coverage":
            return f"{value * 100:.0f}%"
        if metric == "Speed":
            return "DNR" if value >= 1999 else f"{value:.0f}"
        if metric == "Efficiency":
            return f"{value:.2f}"
        if metric == "Comm thrift":
            return f"{value:.0f}"
        if metric == "Science":
            return f"{value:.0f}"
        return f"{value:.2f}"

    for i, algo in enumerate(algos):
        for j, metric in enumerate(metric_names):
            score = scores[i, j]
            colour = "white" if pd.notna(score) and score > 0.55 else "black"
            ax.text(
                j,
                i,
                fmt(metric, raw[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color=colour,
                fontweight="bold" if pd.notna(score) and score >= 0.95 else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Normalised score (higher is better)")
    ax.set_title(
        r"All-Algorithm KPI Scorecard — $N{=}50$"
        + (rf", fault metric at $f={fault_level:g}$" if fault_level is not None else "")
    )
    ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    fname = FIG_OUT / "fig_kpi_scorecard.pdf"
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname.name}")


LATEX_FIGURE_SPECS = [
    (
        "Core comparison figures",
        [
            (
                "fig_coverage_overview",
                r"\textwidth",
                "coverage-overview",
                r"Coverage trajectories for all six algorithms across the three terrain "
                r"profiles ($N{=}50$, $f{=}0$). <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_kpi_scorecard",
                r"0.94\textwidth",
                "kpi-scorecard",
                r"Normalised all-algorithm KPI scorecard. Cell text gives the raw metric "
                r"value; colour gives a min--max normalised score where darker is better.",
            ),
            (
                "fig_time_to_threshold",
                r"0.92\textwidth",
                "time-to-threshold",
                r"Steps required to reach coverage thresholds on the Rocky Highland "
                r"profile ($N{=}50$, $f{=}0$). DNR denotes a threshold not reached "
                r"within the 2\,000-step budget. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_efficiency_decay",
                r"0.88\textwidth",
                "efficiency-decay",
                r"Smoothed exploration efficiency over time on the Rocky Highland "
                r"profile ($N{=}50$, $f{=}0$). <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_comm_overhead",
                r"0.88\textwidth",
                "comm-overhead",
                r"Cumulative per-agent communication overhead on the Rocky Highland "
                r"profile ($N{=}50$, $f{=}0$). <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_fault_tolerance",
                r"0.88\textwidth",
                "fault-tolerance",
                r"Fault Tolerance Index $\Phi(f)$ on the Rocky Highland profile "
                r"($N{=}50$). The dashed horizontal line marks the $\Phi \geq 0.70$ "
                r"resilience target. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_fault_impact_zoom",
                r"\textwidth",
                "fault-impact-zoom",
                r"Coverage-retention and science-retention summary under increasing "
                r"agent failure on the Rocky Highland profile. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_science_heatmap",
                r"0.82\textwidth",
                "science-heatmap",
                r"Scientific return by algorithm and terrain profile ($N{=}50$, "
                r"$f{=}0$). Cell values are raw mean science return; colour is "
                r"normalised per terrain.",
            ),
        ],
    ),
    (
        "Additional diagnostic figures",
        [
            (
                "fig_active_agents_recovery",
                r"0.88\textwidth",
                "active-agents-recovery",
                r"Coverage and active-agent dynamics after a 30\,\% agent failure "
                r"on the Rocky Highland profile. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_poi_discovery_cdf",
                r"\textwidth",
                "poi-discovery-cdf",
                r"Estimated cumulative point-of-interest discovery across terrain "
                r"profiles, using coverage as a proxy for encountered science targets. "
                r"<<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_poi_inter_discovery",
                r"0.88\textwidth",
                "poi-inter-discovery",
                r"Mean steps between successive point-of-interest discoveries on the "
                r"Rocky Highland profile. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_science_vs_time",
                r"0.88\textwidth",
                "science-vs-time",
                r"Cumulative scientific return over time on the Rocky Highland profile. "
                r"<<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_science_targets_visited",
                r"\textwidth",
                "science-targets-visited",
                r"Science targets visited over time across terrain profiles, normalised "
                r"to the best observed terminal return per terrain. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_pareto_coverage_science",
                r"0.88\textwidth",
                "coverage-science-pareto",
                r"Coverage-speed versus scientific-return trade-off across algorithms "
                r"and terrain profiles.",
            ),
            (
                "fig_science_under_failure",
                r"0.88\textwidth",
                "science-under-failure",
                r"Scientific return under increasing agent failure on the Rocky Highland "
                r"profile. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_science_per_energy",
                r"0.88\textwidth",
                "science-per-message",
                r"Scientific return per unit communication overhead across algorithms "
                r"and terrain profiles.",
            ),
            (
                "fig_science_bars",
                r"0.88\textwidth",
                "science-bars",
                r"Scientific return grouped by algorithm and terrain profile.",
            ),
            (
                "fig_scalability_speed_cost",
                r"\textwidth",
                "scalability-speed-cost",
                r"Scalability on Rocky Highland under the default heterogeneous team "
                r"composition. The left panel shows speed to 95\% coverage; the "
                r"right panel shows per-agent communication cost. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_composition_coverage",
                r"\textwidth",
                "composition-coverage",
                r"Final coverage under the swarm composition sensitivity sweep across "
                r"terrain profiles. Composition labels show rover/scout/relay "
                r"percentages. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_composition_science",
                r"\textwidth",
                "composition-science",
                r"Scientific return under the swarm composition sensitivity sweep "
                r"across terrain profiles. <<UNCERTAINTY_NOTE>>",
            ),
            (
                "fig_composition_resilience",
                r"\textwidth",
                "composition-resilience",
                r"Fault tolerance index $\Phi(0.3)$ across swarm compositions and "
                r"terrain profiles. The dashed line marks the $\Phi \geq 0.70$ "
                r"resilience target. <<UNCERTAINTY_NOTE>>",
            ),
        ],
    ),
]


FIGURE_GENERATORS = [
    ("Coverage overview", fig_coverage_overview),
    ("Coverage curves (per terrain)", fig_coverage_curves),
    ("Comm overhead timeseries", fig_comm_overhead),
    ("Efficiency decay", fig_efficiency_decay),
    ("Active-agents fault recovery", fig_active_agents_recovery),
    ("POI inter-discovery interval", fig_poi_inter_discovery),
    ("POI discovery CDF", fig_poi_discovery_cdf),
    ("Time-to-threshold bars", fig_time_to_threshold),
    ("Science return heatmap", fig_science_heatmap),
    ("Fault tolerance Φ(f)", fig_fault_tolerance),
    ("Fault impact summary", fig_fault_impact_zoom),
    ("Science return bars", fig_science_bars),
    ("Scalability speed/cost", fig_scalability_speed_cost),
    ("Composition coverage", fig_composition_coverage),
    ("Composition science return", fig_composition_science),
    ("Composition resilience", fig_composition_resilience),
    ("Science accumulation over time", fig_science_vs_time),
    ("Science targets visited over time", fig_science_targets_visited),
    ("Coverage-vs-science Pareto", fig_pareto_coverage_science),
    ("Science under failure", fig_science_under_failure),
    ("Science per message", fig_science_per_energy),
    ("All-algorithm KPI scorecard", fig_kpi_scorecard),
]


def write_latex_snippet() -> Path:
    """Write a run-specific LaTeX include file for the generated PDFs."""
    run_label = _label_slug(DATA_DIR)
    run_name = DATA_DIR.name
    run_name_tex = _latex_escape_text(run_name)
    uncertainty_note = _uncertainty_caption_note()
    lines: list[str] = [
        "% Written by experiments.generate_analysis_figures.",
        f"% Source run: {DATA_DIR}",
        "% Include this file from dissertation.tex with:",
        f"% \\input{{{_tex_graphic_path(FIG_OUT / 'latex_figures.tex')}}}",
        "",
    ]

    for section_name, specs in LATEX_FIGURE_SPECS:
        available = [spec for spec in specs if (FIG_OUT / f"{spec[0]}.pdf").exists()]
        if not available:
            continue
        lines.extend([f"% {section_name}", ""])
        for fname, width, label_suffix, caption in available:
            graphic = _tex_graphic_path(FIG_OUT / f"{fname}.pdf")
            caption = caption.replace("<<UNCERTAINTY_NOTE>>", uncertainty_note)
            block = rf"""
            \begin{{figure}}[H]
              \centering
              \includegraphics[width={width}]{{{graphic}}}
              \caption{{{caption} Generated from run \texttt{{{run_name_tex}}}.}}
              \label{{fig:{run_label}-{label_suffix}}}
            \end{{figure}}
            """
            lines.append(textwrap.dedent(block).strip())
            lines.append("")

    path = FIG_OUT / "latex_figures.tex"
    path.write_text("\n".join(lines).rstrip() + "\n")
    return path


def _refresh_latest_alias(fig_dir: Path) -> Path | None:
    """Mirror a run-specific generated figure bundle to figures/generated/latest."""
    if fig_dir.name == "latest" or fig_dir.parent.name != "generated":
        return None
    latest = fig_dir.parent / "latest"
    if latest.exists() or latest.is_symlink():
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        else:
            shutil.rmtree(latest)
    shutil.copytree(fig_dir, latest)
    return latest


def generate_all_figures(*, write_snippet: bool = True) -> Path | None:
    """Run the full dissertation figure bundle using the configured paths."""
    print(f"Reading data from : {DATA_DIR}")
    print(f"Writing figures to: {FIG_OUT}\n")

    for name, fn in FIGURE_GENERATORS:
        print(f"→ {name}")
        try:
            fn()
        except Exception as exc:
            print(f"  [ERROR] {exc}")
            import traceback

            traceback.print_exc()

    if not write_snippet:
        latest = _refresh_latest_alias(FIG_OUT)
        if latest is not None:
            print(f"Latest alias  : {latest}")
        print("\nDone.")
        return None

    snippet = write_latex_snippet()
    latest = _refresh_latest_alias(FIG_OUT)
    print(f"\nLaTeX snippet: {snippet}")
    if latest is not None:
        print(f"Latest alias : {latest}")
    print("\nDone.")
    return snippet


# Main


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate dissertation-ready figures and LaTeX figure blocks from "
            "a specific experiment run."
        )
    )
    parser.add_argument(
        "run",
        nargs="?",
        help=(
            "Run id or path, for example `run_20260420_222236` or "
            "`swarm-core/results/dissertation/run_20260420_222236`. If omitted, the "
            "legacy auto-detected results directory is used."
        ),
    )
    parser.add_argument(
        "--run",
        dest="run_opt",
        help="Same as the positional run argument; useful in scripts.",
    )
    parser.add_argument(
        "--latex-dir",
        default=None,
        help=(
            "LaTeX project directory containing dissertation.tex. Defaults to "
            "../../uoy_cs_project_latex_4 from the swarm-core directory."
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Explicit output directory for PDFs and latex_figures.tex. If omitted "
            "with --run, writes to <latex-dir>/figures/generated/<run-id>/."
        ),
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help=(
            "Write directly to <latex-dir>/figures using the dissertation's "
            "existing figure filenames instead of a run-specific subdirectory."
        ),
    )
    parser.add_argument(
        "--no-snippet",
        action="store_true",
        help="Generate PDFs only; do not write latex_figures.tex.",
    )
    args = parser.parse_args()

    if args.run and args.run_opt:
        parser.error("pass either positional run or --run, not both")

    configure_paths(
        run=args.run_opt or args.run,
        latex_dir=args.latex_dir,
        out_dir=args.out_dir,
        flat=args.flat,
    )
    generate_all_figures(write_snippet=not args.no_snippet)


if __name__ == "__main__":
    main()
