#!/usr/bin/env python3
r"""
Generate statistical tables and plots for dissertation experiment runs.

The analysis is intentionally paired by repeat/seed: for a given condition,
algorithm A repeat 3 is compared with algorithm B repeat 3. This controls for
the same terrain/science/failure random seed when testing whether ARES or
HERMES performs better than the baselines.
"""

from __future__ import annotations

import argparse
import math
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from experiments import generate_analysis_figures

CORE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = CORE_ROOT.parent
RESULTS = CORE_ROOT / "results" / "dissertation"

ALL_ALGOS = ["single_rover", "greedy_nearest", "aco", "market", "ares", "hermes"]
NOVEL = ["ares", "hermes"]
BASELINES = ["single_rover", "greedy_nearest", "aco", "market"]
PRIMARY_COMPARISONS = [
    ("ares", "market"),
    ("ares", "aco"),
    ("ares", "greedy_nearest"),
    ("ares", "single_rover"),
    ("hermes", "ares"),
]

ALGO_LABELS = {
    "single_rover": "Single Rover",
    "greedy_nearest": "Greedy Nearest",
    "aco": "ACO",
    "market": "Market-Based",
    "ares": "ARES",
    "hermes": "HERMES",
}

ALGO_COLORS = {
    "single_rover": "#aaaaaa",
    "greedy_nearest": "#888888",
    "aco": "#e07b39",
    "market": "#555555",
    "ares": "#1f77b4",
    "hermes": "#9467bd",
}


@dataclass(frozen=True)
class Metric:
    column: str
    label: str
    higher_is_better: bool
    dnr_fill: float | None = None


METRICS = [
    Metric("final_coverage", r"$C(2000)$", True),
    Metric("time_to_80", r"$T_{0.80}$", False, dnr_fill=2000),
    Metric("time_to_90", r"$T_{0.90}$", False, dnr_fill=2000),
    Metric("time_to_95", r"$T_{0.95}$", False, dnr_fill=2000),
    Metric("exploration_eff", r"$\eta$", True),
    Metric("comm_overhead", r"$\bar{M}$", False),
    Metric("scientific_return", r"$S$", True),
    Metric("fault_tolerance", r"$\Phi$", True),
]


def _run_slug(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", path.name).strip("-") or "run"


def _resolve_existing_dir(path_text: str) -> Path | None:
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


def _resolve_run_dir(run: str) -> Path:
    resolved = _resolve_existing_dir(run)
    if resolved is None:
        raise SystemExit("Could not find run directory. Pass a run id ")
    if not (resolved / "raw_results.csv").exists():
        raise SystemExit(f"{resolved} does not contain raw_results.csv")
    return resolved


def _resolve_latex_dir(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    resolved = _resolve_existing_dir(path_text)
    if resolved is not None:
        return resolved
    raw = Path(path_text).expanduser()
    return (raw if raw.is_absolute() else Path.cwd() / raw).resolve()


def _default_output_dir(run_dir: Path, latex_dir: Path | None) -> Path:
    if latex_dir is not None:
        return latex_dir / "figures" / "generated" / _run_slug(run_dir) / "stats"
    return run_dir / "statistics"


def _default_figure_output_dir(run_dir: Path, latex_dir: Path | None) -> Path:
    if latex_dir is not None:
        return latex_dir / "figures" / "generated" / _run_slug(run_dir)
    return run_dir / "figures"


def _tex_path(path: Path, latex_dir: Path | None) -> str:
    stem = path.with_suffix("")
    if latex_dir is None:
        return stem.resolve().as_posix()
    try:
        return stem.resolve().relative_to(latex_dir.resolve()).as_posix()
    except ValueError:
        return stem.resolve().as_posix()


def _latex_escape(value: object) -> str:
    text = str(value)
    repl = {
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
    return "".join(repl.get(ch, ch) for ch in text)


def _metric_values(series: pd.Series, metric: Metric) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    if metric.dnr_fill is not None:
        vals = vals.replace(-1, metric.dnr_fill)
    return vals


def _oriented(vals: np.ndarray, metric: Metric) -> np.ndarray:
    return vals if metric.higher_is_better else -vals


def _percent_improvement(mean_a: float, mean_b: float, metric: Metric) -> float:
    if not np.isfinite(mean_a) or not np.isfinite(mean_b) or math.isclose(mean_b, 0.0):
        return float("nan")
    raw = (mean_a - mean_b) / abs(mean_b) * 100.0
    return raw if metric.higher_is_better else -raw


def _rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[~np.isclose(diffs, 0.0)]
    if len(diffs) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diffs))
    w_plus = float(ranks[diffs > 0].sum())
    w_minus = float(ranks[diffs < 0].sum())
    denom = w_plus + w_minus
    return (w_plus - w_minus) / denom if denom else 0.0


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    gt = 0
    lt = 0
    for xv in x:
        gt += int(np.sum(xv > y))
        lt += int(np.sum(xv < y))
    return (gt - lt) / (len(x) * len(y))


def _holm_bonferroni(pvals: pd.Series) -> pd.Series:
    adjusted = pd.Series(np.nan, index=pvals.index, dtype=float)
    valid = pvals.dropna().sort_values()
    m = len(valid)
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid.items(), start=1):
        adj = min((m - rank + 1) * float(p), 1.0)
        running_max = max(running_max, adj)
        adjusted.loc[idx] = running_max
    return adjusted


def _effect_label(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    a = abs(value)
    if a >= 0.5:
        return "large"
    if a >= 0.3:
        return "medium"
    if a >= 0.1:
        return "small"
    return "negligible"


def _format_p(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < 1e-5:
        return r"<10^{-5}"
    if value < 0.001:
        return f"{value:.1e}"
    return f"{value:.3f}"


def _format_number(value: float, metric: Metric) -> str:
    if not np.isfinite(value):
        return "n/a"
    if metric.column.startswith("time_to") or metric.column == "comm_overhead":
        return f"{value:.0f}"
    if metric.column == "scientific_return":
        return f"{value:.1f}"
    return f"{value:.3f}"


def _paired_metric_test(
    df: pd.DataFrame,
    condition: dict[str, object],
    metric: Metric,
    algo_a: str,
    algo_b: str,
    alpha: float,
) -> dict[str, object] | None:
    required = {"algorithm", "repeat", metric.column}
    if not required.issubset(df.columns):
        return None

    sub = df.copy()
    for key, value in condition.items():
        sub = sub[sub[key] == value]
    if sub.empty:
        return None

    rows_a = sub[sub["algorithm"] == algo_a]
    rows_b = sub[sub["algorithm"] == algo_b]
    if rows_a.empty or rows_b.empty:
        return None

    vals_a = rows_a.groupby("repeat")[metric.column].mean()
    vals_b = rows_b.groupby("repeat")[metric.column].mean()
    paired = pd.concat([vals_a, vals_b], axis=1, keys=["a", "b"]).dropna()
    if paired.empty:
        return None

    raw_a = _metric_values(paired["a"], metric).to_numpy(dtype=float)
    raw_b = _metric_values(paired["b"], metric).to_numpy(dtype=float)
    good = np.isfinite(raw_a) & np.isfinite(raw_b)
    raw_a = raw_a[good]
    raw_b = raw_b[good]
    n_pairs = len(raw_a)
    if n_pairs == 0:
        return None

    oriented_a = _oriented(raw_a, metric)
    oriented_b = _oriented(raw_b, metric)
    diffs = oriented_a - oriented_b
    nonzero = diffs[~np.isclose(diffs, 0.0)]

    p_value = float("nan")
    test_note = ""
    if n_pairs < 2:
        test_note = "not_enough_pairs"
    elif len(nonzero) == 0:
        p_value = 1.0
        test_note = "all_differences_zero"
    else:
        try:
            p_value = float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)
        except ValueError as exc:
            test_note = str(exc)

    mean_a = float(np.mean(raw_a))
    mean_b = float(np.mean(raw_b))
    mean_diff = float(np.mean(diffs))
    win_rate_a = float(np.mean(diffs > 0))

    return {
        **condition,
        "comparison": f"{algo_a}_vs_{algo_b}",
        "algorithm_a": algo_a,
        "algorithm_b": algo_b,
        "metric": metric.column,
        "metric_label": metric.label,
        "higher_is_better": metric.higher_is_better,
        "n_pairs": n_pairs,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "oriented_mean_diff": mean_diff,
        "pct_improvement_a_vs_b": _percent_improvement(mean_a, mean_b, metric),
        "win_rate_a": win_rate_a,
        "p_value": p_value,
        "rank_biserial": _rank_biserial_from_diffs(diffs) if n_pairs >= 2 else float("nan"),
        "cliffs_delta": _cliffs_delta(oriented_a, oriented_b) if n_pairs >= 2 else float("nan"),
        "effect_magnitude": (
            _effect_label(_rank_biserial_from_diffs(diffs)) if n_pairs >= 2 else "n/a"
        ),
        "better_algorithm": algo_a if mean_diff > 0 else algo_b if mean_diff < 0 else "tie",
        "alpha": alpha,
        "test_note": test_note,
    }


def run_pairwise_tests(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    group_cols = ["experiment_set", "terrain_profile", "n_agents", "failure_rate"]
    if "composition_label" in df.columns:
        group_cols.append("composition_label")
    missing = [c for c in group_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"raw_results.csv is missing required columns: {missing}")

    rows: list[dict[str, object]] = []
    conditions = df[group_cols].drop_duplicates().to_dict("records")
    comparisons = [(novel, baseline) for novel in NOVEL for baseline in BASELINES] + [
        ("hermes", "ares")
    ]
    metrics = [m for m in METRICS if m.column in df.columns]

    for condition in conditions:
        for algo_a, algo_b in comparisons:
            for metric in metrics:
                row = _paired_metric_test(df, condition, metric, algo_a, algo_b, alpha)
                if row is not None:
                    rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["p_holm_metric"] = np.nan
    for metric, idx in out.groupby("metric").groups.items():
        out.loc[idx, "p_holm_metric"] = _holm_bonferroni(out.loc[idx, "p_value"])
    out["p_holm_condition_metric"] = np.nan
    correction_cols = ["experiment_set", "terrain_profile", "n_agents", "failure_rate", "metric"]
    if "composition_label" in out.columns:
        correction_cols.insert(-1, "composition_label")
    for _, idx in out.groupby(correction_cols).groups.items():
        out.loc[idx, "p_holm_condition_metric"] = _holm_bonferroni(out.loc[idx, "p_value"])
    out["significant"] = out["p_holm_condition_metric"] < alpha
    out["significant_a_better"] = out["significant"] & (out["oriented_mean_diff"] > 0)
    out["significant_b_better"] = out["significant"] & (out["oriented_mean_diff"] < 0)
    return out


def build_summary(tests: pd.DataFrame) -> pd.DataFrame:
    if tests.empty:
        return tests
    rows = []
    for algo in NOVEL:
        sub = tests[tests["algorithm_a"] == algo]
        for metric, group in sub.groupby("metric"):
            enough = group[group["n_pairs"] >= 2]
            rows.append(
                {
                    "algorithm": algo,
                    "metric": metric,
                    "tests": len(group),
                    "inferential_tests": len(enough),
                    "significant_wins": int(enough["significant_a_better"].sum()),
                    "significant_losses": int(enough["significant_b_better"].sum()),
                    "median_rank_biserial": enough["rank_biserial"].median(),
                    "median_pct_improvement": enough["pct_improvement_a_vs_b"].median(),
                }
            )
    return pd.DataFrame(rows)


def _primary_rows(tests: pd.DataFrame) -> pd.DataFrame:
    if tests.empty:
        return tests
    primary = tests[
        (tests["experiment_set"] == "coverage")
        & (tests["terrain_profile"] == "rocky_highland")
        & (tests["n_agents"] == 50)
        & (tests["failure_rate"] == 0.0)
        & (tests["comparison"].isin([f"{a}_vs_{b}" for a, b in PRIMARY_COMPARISONS]))
    ]
    if not primary.empty:
        return primary
    return tests[tests["comparison"].isin([f"{a}_vs_{b}" for a, b in PRIMARY_COMPARISONS])]


def plot_effect_heatmap(tests: pd.DataFrame, out_dir: Path) -> Path | None:
    primary = _primary_rows(tests)
    if primary.empty:
        return None

    metric_order = [
        "final_coverage",
        "time_to_80",
        "exploration_eff",
        "comm_overhead",
        "scientific_return",
    ]
    comparisons = [f"{a}_vs_{b}" for a, b in PRIMARY_COMPARISONS]
    matrix = primary.pivot_table(
        index="comparison",
        columns="metric",
        values="rank_biserial",
        aggfunc="first",
    ).reindex(index=comparisons, columns=metric_order)

    labels = primary.pivot_table(
        index="comparison",
        columns="metric",
        values="p_holm_condition_metric",
        aggfunc="first",
    ).reindex(index=comparisons, columns=metric_order)
    pairs = primary.pivot_table(
        index="comparison",
        columns="metric",
        values="n_pairs",
        aggfunc="first",
    ).reindex(index=comparisons, columns=metric_order)

    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    data = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    im = ax.imshow(data, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(metric_order)))
    ax.set_xticklabels([next(m.label for m in METRICS if m.column == c) for c in metric_order])
    ax.set_yticks(range(len(comparisons)))
    ax.set_yticklabels(
        [f"{ALGO_LABELS.get(a, a)} vs {ALGO_LABELS.get(b, b)}" for a, b in PRIMARY_COMPARISONS]
    )

    for i, comp in enumerate(comparisons):
        for j, metric in enumerate(metric_order):
            r = (
                matrix.loc[comp, metric]
                if comp in matrix.index and metric in matrix.columns
                else np.nan
            )
            p = (
                labels.loc[comp, metric]
                if comp in labels.index and metric in labels.columns
                else np.nan
            )
            n = (
                pairs.loc[comp, metric]
                if comp in pairs.index and metric in pairs.columns
                else np.nan
            )
            if not np.isfinite(r):
                text = f"n={int(n)}" if np.isfinite(n) else "n/a"
            else:
                text = f"r={r:.2f}\n"
                text += f"p={_format_p(p)}" if np.isfinite(p) else f"n={int(n)}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Rank-biserial effect size (positive favours first algorithm)")
    ax.set_title("Primary Pairwise Statistical Evidence")
    fig.tight_layout()
    path = out_dir / "fig_stat_effect_heatmap.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_metric_distributions(df: pd.DataFrame, out_dir: Path) -> Path | None:
    sub = df[
        (df.get("experiment_set", "") == "coverage")
        & (df["terrain_profile"] == "rocky_highland")
        & (df["failure_rate"] == 0.0)
        & (
            ((df["algorithm"] == "single_rover") & (df["n_agents"] == 1))
            | ((df["algorithm"] != "single_rover") & (df["n_agents"] == 50))
        )
    ]
    if sub.empty:
        return None

    metrics = [
        Metric("final_coverage", r"$C(2000)$", True),
        Metric("time_to_80", r"$T_{0.80}$", False, dnr_fill=2000),
        Metric("time_to_90", r"$T_{0.90}$", False, dnr_fill=2000),
        Metric("time_to_95", r"$T_{0.95}$", False, dnr_fill=2000),
        Metric("exploration_eff", r"$\eta$", True),
        Metric("comm_overhead", r"$\bar{M}$", False),
        Metric("scientific_return", r"$S$", True),
    ]
    metrics = [m for m in metrics if m.column in sub.columns]
    if not metrics:
        return None

    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 4.2))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        data = []
        labels = []
        colors = []
        for algo in ALL_ALGOS:
            vals = _metric_values(sub[sub["algorithm"] == algo][metric.column], metric).dropna()
            if vals.empty:
                continue
            data.append(vals.to_numpy(dtype=float))
            labels.append(ALGO_LABELS.get(algo, algo))
            colors.append(ALGO_COLORS.get(algo, "#777777"))
        if not data:
            continue
        parts = ax.violinplot(data, showmeans=False, showmedians=True, widths=0.85)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_alpha(0.35)
            body.set_edgecolor("black")
        ax.boxplot(data, widths=0.18, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(metric.label)
        if metric.column.startswith("time_to"):
            ax.set_ylim(0, 2000)
            ax.axhline(2000, color="black", linewidth=0.6, linestyle="--", alpha=0.35)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        r"Metric Distributions — Rocky Highland ($N{=}50$ swarms, single-rover $N{=}1$, $f{=}0$)",
        y=1.02,
    )
    fig.tight_layout()
    path = out_dir / "fig_stat_metric_distributions.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_win_summary(summary: pd.DataFrame, out_dir: Path) -> Path | None:
    if summary.empty:
        return None
    plot_df = summary[summary["inferential_tests"] > 0]
    if plot_df.empty:
        return None

    metrics = [m.column for m in METRICS if m.column in set(plot_df["metric"])]
    algos = [a for a in NOVEL if a in set(plot_df["algorithm"])]
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos), 4.2), sharey=True)
    if len(algos) == 1:
        axes = [axes]

    for ax, algo in zip(axes, algos):
        rows = plot_df[plot_df["algorithm"] == algo].set_index("metric").reindex(metrics)
        x = np.arange(len(metrics))
        wins = rows["significant_wins"].fillna(0).to_numpy()
        losses = rows["significant_losses"].fillna(0).to_numpy()
        ax.bar(x, wins, color=ALGO_COLORS.get(algo, "#777777"), label="Significant wins")
        ax.bar(x, -losses, color="#b44", label="Significant losses")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [next(m.label for m in METRICS if m.column == c) for c in metrics],
            rotation=25,
            ha="right",
        )
        ax.set_title(ALGO_LABELS.get(algo, algo))
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Count across tested conditions")
    axes[-1].legend(framealpha=0.9)
    fig.suptitle("Significant Wins/Losses After Holm Correction", y=1.02)
    fig.tight_layout()
    path = out_dir / "fig_stat_win_summary.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _latex_primary_table(tests: pd.DataFrame) -> str:
    primary = _primary_rows(tests)
    if primary.empty:
        return "% No primary statistical comparisons available.\n"

    metric_order = [
        "final_coverage",
        "time_to_80",
        "exploration_eff",
        "comm_overhead",
        "scientific_return",
    ]
    comparisons = PRIMARY_COMPARISONS

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Paired Wilcoxon signed-rank tests for the primary ARES/HERMES comparisons. "
        r"$p$-values are Holm--Bonferroni corrected within each condition--KPI family; "
        r"positive $r_{\mathrm{rb}}$ favours the first algorithm in the comparison.}",
        r"\label{tab:generated-stat-summary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Comparison} & $C(2000)$ & $T_{0.80}$ & $\eta$ & $\bar{M}$ & $S$ \\",
        r"\midrule",
    ]

    for algo_a, algo_b in comparisons:
        comp = f"{algo_a}_vs_{algo_b}"
        row = [f"{ALGO_LABELS.get(algo_a, algo_a)} vs. {ALGO_LABELS.get(algo_b, algo_b)}"]
        for metric in metric_order:
            match = primary[(primary["comparison"] == comp) & (primary["metric"] == metric)]
            if match.empty:
                row.append("--")
                continue
            r = match.iloc[0]
            if int(r["n_pairs"]) < 2:
                row.append(r"$n<2$")
                continue
            p = r["p_holm_condition_metric"]
            eff = r["rank_biserial"]
            p_text = _format_p(float(p))
            p_expr = f"p{p_text}" if p_text.startswith("<") else f"p={p_text}"
            cell = rf"${p_expr}$; $r={eff:.2f}$"
            if bool(r["significant_a_better"]):
                cell = r"\textbf{" + cell + "}"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _latex_summary_table(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "% No statistical summary available.\n"

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Generated statistical evidence summary for the novel algorithms. "
        r"Wins/losses count only Holm-corrected significant pairwise tests.}",
        r"\label{tab:generated-stat-evidence-summary}",
        r"\footnotesize",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Metric} & \textbf{Tests} & \textbf{Inferential} "
        r"& \textbf{Wins} & \textbf{Losses} \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        metric = next((m for m in METRICS if m.column == row["metric"]), None)
        metric_label = metric.label if metric else _latex_escape(row["metric"])
        lines.append(
            f"{ALGO_LABELS.get(row['algorithm'], row['algorithm'])} & {metric_label} "
            f"& {int(row['tests'])} & {int(row['inferential_tests'])} "
            f"& {int(row['significant_wins'])} & {int(row['significant_losses'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def write_latex_tables(
    tests: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: Path,
    latex_dir: Path | None,
    figure_paths: list[Path],
    run_dir: Path,
) -> Path:
    lines = [
        "% Written by experiments.generate_statistical_analysis.",
        f"% Source run: {run_dir}",
        "",
        _latex_primary_table(tests),
        "",
        _latex_summary_table(summary),
        "",
    ]
    for path in figure_paths:
        if path.name == "fig_stat_metric_distributions.pdf":
            continue
        caption = {
            "fig_stat_effect_heatmap.pdf": (
                "Rank-biserial effect sizes for the primary pairwise comparisons. "
                "Positive values favour the first algorithm in each row; annotations "
                "show Holm-corrected p-values where enough paired repeats exist."
            ),
            "fig_stat_metric_distributions.pdf": (
                "Per-seed KPI distributions on the Rocky Highland profile " "($N{=}50$, $f{=}0$)."
            ),
            "fig_stat_win_summary.pdf": (
                "Count of statistically significant wins and losses after "
                "Holm--Bonferroni correction across generated pairwise tests."
            ),
        }.get(path.name, "Generated statistical analysis figure.")
        lines.append(textwrap.dedent(rf"""
            \begin{{figure}}[H]
              \centering
              \includegraphics[width=0.92\textwidth]{{{_tex_path(path, latex_dir)}}}
              \caption{{{caption}}}
              \label{{fig:{path.stem.replace('_', '-') }}}
            \end{{figure}}
            """).strip())
        lines.append("")

    tex = out_dir / "statistical_tables.tex"
    tex.write_text("\n".join(lines).rstrip() + "\n")
    return tex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate statistical tests, tables, and figures from an experiment run."
    )
    parser.add_argument("run", help="Run id or path containing raw_results.csv.")
    parser.add_argument(
        "--latex-dir",
        default=None,
        help="Optional LaTeX project directory; outputs go under figures/generated/<run-id>/stats.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Explicit output directory. Overrides --latex-dir default output path.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip the dissertation graph bundle and generate only statistical outputs.",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    run_dir = _resolve_run_dir(args.run)
    latex_dir = _resolve_latex_dir(args.latex_dir)
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else _default_output_dir(run_dir, latex_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = run_dir / "raw_results.csv"
    df = pd.read_csv(raw_csv)
    tests = run_pairwise_tests(df, alpha=args.alpha)
    summary = build_summary(tests)

    tests_path = out_dir / "pairwise_tests.csv"
    summary_path = out_dir / "statistical_summary.csv"
    tests.to_csv(tests_path, index=False)
    summary.to_csv(summary_path, index=False)

    figure_paths = [
        p
        for p in [
            plot_effect_heatmap(tests, out_dir),
            plot_metric_distributions(df, out_dir),
            plot_win_summary(summary, out_dir),
        ]
        if p is not None
    ]
    latex_path = write_latex_tables(tests, summary, out_dir, latex_dir, figure_paths, run_dir)

    n_repeats = int(df["repeat"].nunique()) if "repeat" in df.columns else 0
    inferential = int((tests["n_pairs"] >= 2).sum()) if not tests.empty else 0
    significant_wins = int(tests["significant_a_better"].sum()) if not tests.empty else 0

    print(f"Run              : {run_dir}")
    print(f"Repeats/seeds    : {n_repeats}")
    print(f"Output directory : {out_dir}")
    print(f"Pairwise tests   : {tests_path}")
    print(f"Summary          : {summary_path}")
    print(f"LaTeX tables     : {latex_path}")
    print(f"Inferential rows : {inferential}")
    print(f"Significant wins : {significant_wins}")
    if args.stats_only:
        print("Graphs           : skipped (--stats-only)")
    else:
        figures_out_dir = _default_figure_output_dir(run_dir, latex_dir)
        print(f"Graphs           : generating in {figures_out_dir}")
        generate_analysis_figures.configure_paths(
            run=str(run_dir),
            latex_dir=str(latex_dir) if latex_dir is not None else None,
            out_dir=str(figures_out_dir),
            flat=False,
        )
        generate_analysis_figures.generate_all_figures(write_snippet=True)
    latest = generate_analysis_figures._refresh_latest_alias(out_dir.parent)
    if latest is not None:
        print(f"Latest alias     : {latest}")
    if n_repeats < 2:
        print("NOTE: this run has fewer than 2 paired repeats, so p-values are not inferential.")
    elif n_repeats < 5:
        print(
            "NOTE: p-values with fewer than 5 repeats are weak; "
            "use 10+ repeats for dissertation claims."
        )


if __name__ == "__main__":
    main()
