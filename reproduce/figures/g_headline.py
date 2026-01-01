"""
Figure 3 of the main text: six outcome measures against initial population
size, for g = 1.0 and g = 1.3, with positive feedback.

Each panel shows, for both runs, the mean over replicates with its
interquartile range and the 95% confidence interval of the bootstrapped mean.
Each threshold is marked as a point on its run's curve, with its confidence
interval as a horizontal bar and a dotted line down to the axis.

The values are read from each run's per_replicate.csv and experiment_log.log
(runs ``positive-feedback`` and ``PFT-large-increase-g`` of the manifest).

Usage:  python3 g_headline.py RUN_G1.0 RUN_G1.3 OUTPUT_FOLDER
Writes g-headline-<panel>.png to OUTPUT_FOLDER.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from population_culture.visualization import (
    Plotter, THRESHOLD_COLORS, _new_figure, _save_figure,
)
from population_culture.analysis_helpers import compute_bootstrap_bands

COLOR = {"1.0": "0.25", "1.3": "tab:orange"}
# (column, y label, y limits, file suffix)
PANELS = [
    ("CR_size", "CR Size", (0, 70), "CR-size"),
    ("cost_per_community", "Cost per Community", (0, 1.05), "cost-per-community"),
    ("cost_average", "Average Cost", (0, 0.06), "average-cost"),
    ("utility_average", "Average Utility", (0, 0.22), "average-utility"),
    ("utility_per_community", "Utility per Community", (0, 9.5), "utility-per-community"),
    ("population_size", "Final Population Size", (0, 550), "final-population"),
]
# Averages over held CVs are pooled over non-empty cycles (as in CR_stats_N_sweep).
POOLED = ("cost_average", "utility_average")
# (key in thresholds(), colour name in THRESHOLD_COLORS)
KEYS = (("AT", "AT"), ("SatT", "SatT"), ("PFT", "PFT"))


def curve(per_rep, col):
    """Mean over replicates at each N; pooled over non-empty cycles for averages."""
    if col in POOLED:
        w = per_rep["n_nonempty"].where(per_rep[col].notna(), 0)
        g = (per_rep[col].fillna(0) * w).groupby(per_rep["N"]).sum() / w.groupby(per_rep["N"]).sum()
        return g.where(per_rep[col].notna().groupby(per_rep["N"]).any())
    return per_rep.groupby("N")[col].mean()


def thresholds(log_text):
    """Threshold estimates and CIs, {name: (estimate, (low, high))}, from a run's log."""
    def value(key):
        m = re.search(rf"^{key}=([-0-9.eE]+|nan)$", log_text, re.M)
        return float(m.group(1)) if m else float("nan")

    def ci(key):
        m = re.search(rf"^{key}=\[([^,]+), ([^\]]+)\]$", log_text, re.M)
        return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)

    return {
        "AT": (value("accum_threshold_empirical"), ci("accum_threshold_CI")),
        "SatT": (value("saturation_threshold_empirical"), ci("saturation_threshold_CI")),
        "PFT": (value("positive_feedback_empirical"), ci("positive_feedback_threshold_CI")),
    }


def carrying_capacity(log_text):
    """Carrying capacity K from the parameters listed in a run's experiment log."""
    m = re.search(r"(?<![A-Za-z_])K: ([0-9.]+)", log_text)
    return float(m.group(1)) if m else float("nan")


def run_files(folder):
    """per_replicate.csv and experiment log of a run (searched recursively)."""
    found = {}
    for root, _, files in os.walk(folder):
        for name in ("per_replicate.csv", "experiment_log.log"):
            if name in files:
                found[name] = os.path.join(root, name)
    with open(found["experiment_log.log"], encoding="utf-8") as f:
        log = f.read()
    return pd.read_csv(found["per_replicate.csv"]), log


def make(run_g1, run_g13, out):
    data = {"1.0": run_files(run_g1), "1.3": run_files(run_g13)}
    thr = {g: thresholds(log) for g, (_, log) in data.items()}
    K = carrying_capacity(data["1.0"][1])
    os.makedirs(out, exist_ok=True)
    plotter = Plotter(out)
    N = np.sort(data["1.0"][0]["N"].unique())

    for col, ylabel, ylim, suffix in PANELS:
        fig, ax = _new_figure()
        ys = {}
        for g in ("1.3", "1.0"):
            df = data[g][0]
            y = curve(df, col).reindex(N)
            bands = compute_bootstrap_bands(df, col, N, rng=np.random.default_rng(42),
                                            weight_col="n_nonempty" if col in POOLED else None)
            ok = np.isfinite(y.values)
            ax.plot(N[ok], y.values[ok], color=COLOR[g], label=f"g = {g}", zorder=3)
            ax.fill_between(N[ok], bands["ci_lower"][ok], bands["ci_upper"][ok],
                            alpha=0.15, color=COLOR[g], linewidth=0)
            ax.fill_between(N[ok], bands["q25"][ok], bands["q75"][ok],
                            alpha=0.35, color=COLOR[g], linewidth=0)
            ys[g] = (N[ok], y.values[ok])
        plotter._apply_axis_scaling_and_format(ax, "loglin")
        pad = (N.max() / N.min()) ** 0.05
        ax.set_xlim(N.min() / pad, N.max() * pad)
        ax.set_ylim(*ylim)
        for g in ("1.0", "1.3"):
            for key, name in KEYS:
                c = THRESHOLD_COLORS[name]
                x, (lo, hi) = thr[g][key]
                xs, yv = ys[g]
                if not np.isfinite(x) or x < xs[0]:
                    continue   # no estimate, or average undefined there (empty CR)
                y0 = np.interp(np.log(x), np.log(xs), yv)
                ax.plot([x, x], [0, y0], color=c, linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
                ax.errorbar([x], [y0], xerr=[[x - lo], [hi - x]], fmt="none", ecolor="0.15",
                            elinewidth=1.0, capsize=3, capthick=1.0, zorder=7)
                ax.plot([x], [y0], marker="o", markersize=7.5, markerfacecolor=c,
                        markeredgecolor=COLOR[g], markeredgewidth=2, zorder=6)
        if col == "population_size":
            ax.plot(N, N, color="0.65", linestyle="--", linewidth=1.0, zorder=2)
            ax.axhline(K, color="0.3", linestyle=":", linewidth=1.2)
            ax.text(N.max(), K * 1.02, f"K = {K:g}", fontsize=10, color="0.3",
                    va="bottom", ha="right")
        if col == "CR_size":
            handles = [Line2D([], [], color=COLOR["1.0"], label="g = 1.0"),
                       Line2D([], [], color=COLOR["1.3"], label="g = 1.3")]
            for name, lab in (("AT", "Accumulation Threshold"), ("SatT", "Saturation Threshold"),
                              ("PFT", "Positive Feedback Threshold")):
                handles.append(Line2D([], [], linestyle="none", marker="o", markersize=7,
                                      markerfacecolor=THRESHOLD_COLORS[name], markeredgecolor="0.5",
                                      markeredgewidth=1.2, label=lab))
            ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False)
        ax.set_xlabel("Initial population size")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", linestyle="--", linewidth=0.5)
        _save_figure(fig, os.path.join(out, f"g-headline-{suffix}.png"))


if __name__ == "__main__":
    make(*sys.argv[1:4])
