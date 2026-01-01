"""
Tables of the SM computed from the runs' outputs.

- ``thresholds(log)``: the three threshold estimates and their 95% intervals,
  from a run's experiment log (SM Table 4 and the tables of Appendix 4).
- ``table5(with_pf, without_pf)``: SM Table 5, the effect of positive
  feedback on evolutionary outcomes, from the per_replicate.csv files of
  the ``positive-feedback`` and ``basic-model`` runs (same seeds).

SM Table 3 (approach to equilibrium) is computed from the 15000-cycle run
by ``reproduce/long_run/long_run.py``.
"""
import re

import numpy as np
import pandas as pd

# (column in per_replicate.csv, label in the paper)
OUTCOMES = [
    ("CR_size", "CR Size"),
    ("cost_per_community", "Cost per Community"),
    ("cost_average", "Average Cost"),
    ("utility_average", "Average Utility"),
    ("utility_per_community", "Utility per Community"),
    ("population_size", "Final Population Size"),
]
# Averages over held CVs are pooled over non-empty cycles (as in CR_stats_N_sweep).
POOLED = ("cost_average", "utility_average")


def log_values(log_text):
    """Every `key=value` line of an experiment log, as {key: value}."""
    out = {}
    for line in log_text.splitlines():
        key, sep, value = line.strip().partition("=")
        key = key.replace("_10000", "_at_N_max")  # name in logs of earlier runs
        if sep and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ ]*", key):
            value = value.strip()
            try:
                out[key] = float(value)
            except ValueError:
                m = re.fullmatch(r"\[([^,\]]+), ([^,\]]+)\]", value)
                if m:
                    out[key] = (float(m.group(1)), float(m.group(2)))
    return out


def thresholds(log_text):
    """{"AT"|"SatT"|"PFT": (estimate, (ci_lower, ci_upper))} from a run's log."""
    v = log_values(log_text)
    return {
        "AT": (v.get("accum_threshold_empirical"), v.get("accum_threshold_CI")),
        "SatT": (v.get("saturation_threshold_empirical"), v.get("saturation_threshold_CI")),
        "PFT": (v.get("positive_feedback_empirical"), v.get("positive_feedback_threshold_CI")),
    }


def _mean(df, col):
    """Mean over replicates; pooled over non-empty cycles for the averages."""
    if col in POOLED:
        w = df["n_nonempty"].where(df[col].notna(), 0).to_numpy(float)
        x = df[col].fillna(0).to_numpy(float)
        return np.sum(w * x) / np.sum(w) if np.sum(w) > 0 else np.nan
    return df[col].mean()


def _difference_ci(a, b, col, rng, n_bootstrap=2000, ci_level=0.95):
    """Bootstrap interval of (mean b - mean a) / mean a, in %, resampling replicates."""
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    diffs = np.empty(n_bootstrap)
    for k in range(n_bootstrap):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        ma, mb = _mean(a.iloc[ia], col), _mean(b.iloc[ib], col)
        diffs[k] = 100 * (mb - ma) / ma
    tail = 100 * (1 - ci_level) / 2
    return tuple(np.nanpercentile(diffs, [tail, 100 - tail]))


def table5(with_pf, without_pf, N_from=21, seed=42):
    """
    SM Table 5: outcomes with and without positive feedback.

    Parameters
    ----------
    with_pf, without_pf : pandas.DataFrame
        per_replicate.csv of the ``positive-feedback`` and ``basic-model`` runs.
    N_from : float
        Smallest initial population size summarized in the last two columns.

    Returns
    -------
    pandas.DataFrame
        One row per outcome: the means at the largest N without and with
        feedback, their difference in % of the value without feedback with its
        bootstrap 95% interval, and, over the sizes from `N_from` up, the median
        difference and the number of sizes whose interval excludes zero.
    """
    rng = np.random.default_rng(seed)
    sizes = sorted(N for N in with_pf["N"].unique() if N >= N_from * 0.995)
    N_max = sizes[-1]
    rows = []
    for col, label in OUTCOMES:
        diffs, significant = [], 0
        for N in sizes:
            a = without_pf[np.isclose(without_pf["N"], N)]
            b = with_pf[np.isclose(with_pf["N"], N)]
            ma, mb = _mean(a, col), _mean(b, col)
            lo, hi = _difference_ci(a, b, col, rng)
            diffs.append(100 * (mb - ma) / ma)
            significant += (lo > 0) or (hi < 0)
            if N == N_max:
                at_max = (ma, mb, diffs[-1], lo, hi)
        rows.append({
            "variable": label,
            "without_feedback": at_max[0], "with_feedback": at_max[1],
            "difference_pct": at_max[2], "ci_lower_pct": at_max[3], "ci_upper_pct": at_max[4],
            "median_difference_pct": float(np.median(diffs)),
            "significant_sizes": f"{significant}/{len(sizes)}",
        })
    return pd.DataFrame(rows)
