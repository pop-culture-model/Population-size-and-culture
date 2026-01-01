"""
Analysis helpers for the population and culture model.

Threshold estimation (SM 2.5) and prediction (SM Appendix 3), bootstrap
confidence intervals, log-log fits against eta (SM Appendix 4), and the
random draws of costs and utilities.

The functions in this module are intended to be called by the main model and
by plotting or experiment scripts. They may print progress information and
write CSV files, but they do not create the main experiment folder structure.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_loglog_relationship(x, y, min_points: int = 3) -> dict[str, float | int]:
    """
    Fit a linear relationship in log-log space.

    This function fits `log10(y) = intercept + slope * log10(x)` using ordinary
    least squares via `np.polyfit`. Non-finite values and non-positive values of
    `x` or `y` are discarded before fitting.

    Parameters
    ----------
    x : array-like
        Predictor values. Only finite values greater than zero are used.
    y : array-like
        Response values. Only finite values greater than zero are used.
    min_points : int, default=3
        Minimum number of valid observations required to perform the fit.

    Returns
    -------
    dict
        Dictionary with `slope`, `intercept_log10`, `prefactor`, `r_squared`, and
        `n_points`.

    Notes
    -----
    If fewer than `min_points` valid observations remain after filtering, all fit
    values are returned as `np.nan` and `n_points` records the number of usable
    observations. The implied original-scale relationship is
    `y = prefactor * x ** slope`. `r_squared` is evaluated on `log10(y)`, not on the
    original y scale.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x_valid = x[mask]
    y_valid = y[mask]

    if len(x_valid) < min_points:
        return {
            "slope": np.nan,
            "intercept_log10": np.nan,
            "prefactor": np.nan,
            "r_squared": np.nan,
            "n_points": len(x_valid),
        }

    lx = np.log10(x_valid)
    ly = np.log10(y_valid)

    slope, intercept = np.polyfit(lx, ly, 1)

    ly_hat = intercept + slope * lx
    ss_res = np.sum((ly - ly_hat) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)

    r_squared = np.nan if ss_tot == 0 else 1 - ss_res / ss_tot

    return {
        "slope": slope,
        "intercept_log10": intercept,
        "prefactor": 10**intercept,
        "r_squared": r_squared,
        "n_points": len(x_valid),
    }


def fit_eta_scaling_relationships(pm: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit log-log scaling relationships between eta and selected model outputs.

    This function applies `fit_loglog_relationship()` to a predefined set of output
    variables using `df["eta"]` as the predictor. The set of fitted variables
    depends on whether positive feedback is enabled in `pm`.

    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain `positive_feedback`.
    df : pandas.DataFrame
        Dataframe containing `eta` and all output columns required by the selected
        fitting set.

    Returns
    -------
    pandas.DataFrame
        Summary dataframe with one row per fitted variable and columns for the
        variable name, plotting label, slope, log10 intercept, original-scale
        prefactor, R², and number of fitted points.

    Notes
    -----
    The function does not check that all required columns are present before the
    loop begins. A missing column will therefore raise the usual pandas `KeyError`
    when that column is accessed.
    """
    if pm["positive_feedback"]:
        variables = [
            ("predicted_AT", "Predicted AT"),
            ("empirical_AT", "Empirical AT"),
            ("empirical_SatT", "Empirical SatT"),
            ("empirical_PFT", "Empirical PFT"),
            ("av_cost_at_N_max", "Average Cost at $N_{max}$"),
            ("CR_size_at_N_max", "CR Size at $N_{max}$"),
            ("av_utility_at_N_max", "Average Utility at $N_{max}$"),
            ("utility_per_community_at_N_max", "Utility per Community at $N_{max}$"),
            ("cost_per_community_at_N_max", "Cost per Community at $N_{max}$"),
            ("final_population_at_N_max", "Final Population Size at $N_{max}$"),
        ]
    else:
        variables = [
            ("predicted_AT", "Predicted AT"),
            ("empirical_AT", "Empirical AT"),
            ("empirical_SatT", "Empirical SatT"),
            ("av_cost_at_N_max", "Average Cost at $N_{max}$"),
            ("CR_size_at_N_max", "CR Size at $N_{max}$"),
            ("av_utility_at_N_max", "Average Utility at $N_{max}$"),
            ("utility_per_community_at_N_max", "Utility per Community at $N_{max}$"),
            ("cost_per_community_at_N_max", "Cost per Community at $N_{max}$"),
            ("final_population_at_N_max", "Final Population Size at $N_{max}$"),
        ]

    rows = []

    for col, label in variables:
        fit = fit_loglog_relationship(df["eta"], df[col])
        rows.append(
            {
                "variable": col,
                "label": label,
                "slope": fit["slope"],
                "intercept_log10": fit["intercept_log10"],
                "prefactor": fit["prefactor"],
                "r_squared": fit["r_squared"],
                "n_points": fit["n_points"],
            }
        )

    return pd.DataFrame(rows)


def save_eta_scaling_outputs(
    fit_df: pd.DataFrame,
    exp_folder_path: str,
    model_name: str,
) -> str:
    """
    Save eta-scaling fit results to a CSV file.

    Parameters
    ----------
    fit_df : pandas.DataFrame
        Dataframe containing the eta-scaling fit summary.
    exp_folder_path : str
        Path to the experiment output folder. The folder is created if it does not
        already exist.
    model_name : str
        Model name used as the filename prefix.

    Returns
    -------
    str
        Full path to the saved CSV file.

    Notes
    -----
    The output filename is `<model_name>_eta_scaling_summary.csv`. Existing files
    with the same name are overwritten by `pandas.DataFrame.to_csv()`.
    """
    os.makedirs(exp_folder_path, exist_ok=True)

    csv_path = os.path.join(exp_folder_path, f"{model_name}_eta_scaling_summary.csv")
    fit_df.to_csv(csv_path, index=False)

    return csv_path


def accumulation_threshold(
    simulation_results: pd.DataFrame,
    N_col: str = "N",
    CR_col: str = "CR_size",
    target: float = 1.0,
    window: int = 3,
) -> float:
    """
    Estimate the Accumulation Threshold from simulation output (SM 2.5).

    The Accumulation Threshold is defined here as the smallest population size `N`
    at which the smoothed cultural repertoire size reaches the target value and
    remains at or above that target for all larger observed values of `N`.

    Parameters
    ----------
    simulation_results : pandas.DataFrame
        Dataframe containing at least the population-size column and the cultural
        repertoire-size column.
    N_col : str, default="N"
        Name of the column containing population sizes.
    CR_col : str, default="CR_size"
        Name of the column containing cultural repertoire size values.
    target : float, default=1.0
        Threshold value that the smoothed repertoire size must reach and then stay
        above.
    window : int, default=3
        Centered moving-average window used for smoothing. If an even value is
        supplied, it is increased by one.

    Returns
    -------
    float
        Estimated accumulation threshold. Returns `np.nan` if no stable threshold
        is found.

    Raises
    ------
    ValueError
        Raised if `window < 1` or if any retained population size is not positive.

    Notes
    -----
    Rows with missing values in the selected columns are dropped. Remaining rows
    are sorted by `N`. Interpolation is performed in log10(N) between the point just
    before the stable crossing and the first point at or above the target.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if window % 2 == 0:
        window += 1

    d = simulation_results[[N_col, CR_col]].dropna().copy()
    d = d.sort_values(N_col)

    N = d[N_col].to_numpy(dtype=float)
    CR = d[CR_col].to_numpy(dtype=float)

    if np.any(N <= 0):
        raise ValueError("All N must be > 0.")

    x = np.log10(N)

    if window == 1:
        CR_smooth = CR.copy()
    else:
        CR_smooth = (
            pd.Series(CR)
            .rolling(window=window, center=True, min_periods=1)
            .mean()
            .to_numpy(dtype=float)
        )

    stable_idx = None
    for i in range(len(CR_smooth)):
        if np.all(CR_smooth[i:] >= target):
            stable_idx = i
            break

    if stable_idx is None:
        return float("nan")

    if stable_idx == 0:
        return float(N[0])

    i0 = stable_idx - 1
    i1 = stable_idx
    y0, y1 = CR_smooth[i0], CR_smooth[i1]
    x0, x1 = x[i0], x[i1]

    if y1 == y0:
        x_star = x1
    else:
        t = (target - y0) / (y1 - y0)
        t = np.clip(t, 0.0, 1.0)
        x_star = x0 + t * (x1 - x0)

    return float(10**x_star)


def bootstrap_accumulation_threshold(
    per_rep_data: pd.DataFrame,
    N_col: str = "N",
    CR_col: str = "CR_size",
    target: float = 1.0,
    window: int = 3,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Bootstrap confidence interval for :func:`accumulation_threshold`.

    Replicates are the independent unit. At each bootstrap iteration,
    the replicates at each N are resampled with replacement, their
    CR_size values are averaged to give a resampled CR_size(N) curve,
    and :func:`accumulation_threshold` is applied unchanged to that
    curve. The percentile interval of the resampled estimates is the CI.

    The estimator itself is reused, rather than a parametric model of
    CR_size(N), because CR_size(N) has no natural link function.

    Parameters
    ----------
    per_rep_data : pandas.DataFrame
        One row per (N, replicate), containing at least `N_col` and
        `CR_col`, as built by `CR_stats_N_sweep` in `model.py`
        (per-replicate, window-averaged `CR_size`).
    N_col : str, default="N"
        Name of the column containing population sizes.
    CR_col : str, default="CR_size"
        Name of the column containing per-replicate cultural
        repertoire size.
    target, window
        Passed through to :func:`accumulation_threshold` on both the
        unresampled point estimate and every resample.
    n_bootstrap : int, default=2000
        Number of bootstrap resamples.
    ci_level : float, default=0.95
        Coverage level, e.g. 0.95 for a 95% CI.
    rng : numpy.random.Generator, optional
        Seeded generator; a default-seeded one is created if omitted.

    Returns
    -------
    dict
        ``"estimate"``: point estimate from :func:`accumulation_threshold`
        on the across-replicate mean CR_size(N) curve. It equals
        ``accum_threshold_empirical``, because all replicates are
        truncated to a common length before windowing.
        ``"ci_lower"``, ``"ci_upper"``: bootstrap percentile CI bounds.
        ``"n_bootstrap_valid"``: number of bootstrap resamples that
        produced a finite threshold estimate (resamples where no stable
        crossing is found are dropped, as in
        :func:`bootstrap_saturation_threshold`).
        ``"ci_lower"`` and ``"ci_upper"`` are ``np.nan`` if no resample
        produced a finite estimate.
    """
    if rng is None:
        rng = np.random.default_rng()

    mean_curve = (
        per_rep_data[[N_col, CR_col]]
        .groupby(N_col, as_index=False)
        .mean()
    )
    point = accumulation_threshold(mean_curve, N_col, CR_col, target, window)

    groups = {
        N_val: g[CR_col].to_numpy(dtype=float)
        for N_val, g in per_rep_data.groupby(N_col)
    }

    boot_vals = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        rows = []
        for N_val, cr_values in groups.items():
            idx = rng.integers(0, len(cr_values), size=len(cr_values))
            rows.append({N_col: N_val, CR_col: cr_values[idx].mean()})
        boot_df = pd.DataFrame(rows)
        try:
            boot_vals[b] = accumulation_threshold(boot_df, N_col, CR_col, target, window)
        except Exception:
            boot_vals[b] = float("nan")

    boot_vals = boot_vals[np.isfinite(boot_vals)]
    alpha = (1.0 - ci_level) / 2.0

    if len(boot_vals) == 0:
        return {
            "estimate": point,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "n_bootstrap_valid": 0,
        }

    return {
        "estimate": point,
        "ci_lower": float(np.quantile(boot_vals, alpha)),
        "ci_upper": float(np.quantile(boot_vals, 1.0 - alpha)),
        "n_bootstrap_valid": int(len(boot_vals)),
    }


def positive_feedback_threshold(
    simulation_results: pd.DataFrame,
    N_col: str = "N",
    pop_col: str = "population_size",
    eps: float = 0.05,
) -> float:
    """
    Estimate the Positive Feedback Threshold from simulation output (SM 2.5).

    Works on the growth ratio G(N) = final / initial population size, from
    the across-replicate mean final population at each initial size N. The
    threshold is the smallest N at which G exceeds 1 + eps and stays above
    it at every larger N in the sweep. The crossing is interpolated
    linearly in log10(N) between the last grid point below 1 + eps and the
    first above it.

    Under positive feedback a population does not grow until utility per
    community passes subsistence, and then grows gradually towards an
    equilibrium that rises with utility, so G(N) is 1 below the threshold
    and rises smoothly above it.

    Parameters
    ----------
    simulation_results : pandas.DataFrame
        Dataframe containing at least the initial-size and final
        population-size columns.
    N_col : str, default="N"
        Name of the column containing initial population sizes.
    pop_col : str, default="population_size"
        Name of the column containing final population sizes.
    eps : float, default=0.05
        Growth above which a population counts as growing (5 %).

    Returns
    -------
    float
        Estimated threshold, or ``np.nan`` if G never stays above 1 + eps
        to the end of the sweep (e.g. without positive feedback).

    Notes
    -----
    Rows with missing values are dropped and the rest sorted by N. If G
    exceeds 1 + eps already at the smallest N, that N is returned.
    """
    if eps <= 0:
        raise ValueError("eps must be > 0")
    d = simulation_results[[N_col, pop_col]].dropna().sort_values(N_col)
    N = d[N_col].to_numpy(dtype=float)
    if len(N) == 0:
        return float("nan")
    if np.any(N <= 0):
        raise ValueError("All N must be > 0.")
    G = d[pop_col].to_numpy(dtype=float) / N
    above = G > 1 + eps
    for i in range(len(N)):
        if above[i:].all():
            if i == 0:
                return float(N[0])
            x0, x1 = np.log10(N[i - 1]), np.log10(N[i])
            y0, y1 = G[i - 1], G[i]
            return float(10 ** (x0 + (1 + eps - y0) * (x1 - x0) / (y1 - y0)))
    return float("nan")


def bootstrap_positive_feedback_threshold(
    per_rep_data: pd.DataFrame,
    N_col: str = "N",
    pop_col: str = "population_size",
    eps: float = 0.05,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Bootstrap confidence interval for :func:`positive_feedback_threshold`.

    Resamples whole replicates with replacement, separately within each N,
    averages their final population sizes to form a resampled curve, and
    re-runs :func:`positive_feedback_threshold` on it -- the same scheme
    as :func:`bootstrap_accumulation_threshold`.

    Parameters
    ----------
    per_rep_data : pandas.DataFrame
        One row per (N, replicate), containing at least ``N_col`` and
        ``pop_col`` (as built by ``CR_stats_N_sweep``).
    N_col, pop_col, eps
        Passed through to :func:`positive_feedback_threshold`.
    n_bootstrap : int, default=2000
        Number of bootstrap resamples.
    ci_level : float, default=0.95
        Coverage level, e.g. 0.95 for a 95% CI.
    rng : numpy.random.Generator, optional
        Seeded generator; a default-seeded one is created if omitted.

    Returns
    -------
    dict
        ``"estimate"`` (point estimate on the unresampled mean curve),
        ``"ci_lower"``, ``"ci_upper"`` (percentile bounds) and
        ``"n_bootstrap_valid"`` (resamples with a finite estimate;
        resamples without one are dropped). The bounds are ``np.nan`` if
        no resample produced a finite estimate.
    """
    if rng is None:
        rng = np.random.default_rng()

    mean_curve = per_rep_data[[N_col, pop_col]].groupby(N_col, as_index=False).mean()
    point = positive_feedback_threshold(mean_curve, N_col, pop_col, eps)

    groups = [
        (N_val, g[pop_col].to_numpy(dtype=float))
        for N_val, g in per_rep_data.groupby(N_col)
    ]
    N_vals = np.array([N_val for N_val, _ in groups], dtype=float)

    boot_vals = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        pops = [v[rng.integers(0, len(v), size=len(v))].mean() for _, v in groups]
        boot_df = pd.DataFrame({N_col: N_vals, pop_col: pops})
        boot_vals[b] = positive_feedback_threshold(boot_df, N_col, pop_col, eps)

    valid = boot_vals[np.isfinite(boot_vals)]
    alpha = (1.0 - ci_level) / 2.0
    if len(valid) == 0:
        lo = hi = float("nan")
    else:
        lo = float(np.percentile(valid, 100.0 * alpha))
        hi = float(np.percentile(valid, 100.0 * (1.0 - alpha)))
    return {
        "estimate": point,
        "ci_lower": lo,
        "ci_upper": hi,
        "n_bootstrap_valid": int(len(valid)),
    }


def saturation_threshold_binomial(
    per_rep_data: pd.DataFrame,
    N_col: str = "N",
    n_bound_col: str = "n_bound",
    n_window_col: str = "n_window",
    theta: float = 0.5,
    log_N: bool = True,
) -> float:
    """
    Estimate the Saturation Threshold (SM 2.5) from per-replicate counts
    of budget-binding cycles, via a binomial GLM (logistic link).

    A cycle is "bound" when Cost per Community after pruning is within
    one mean CV cost of the ceiling (C >= 0.99 - c_0(g)), i.e. when
    pruning removes CVs. One bound cycle is noise; the Saturation
    Threshold is the population size at which cycles are bound
    systematically, by default in at least half of them.

    ``per_rep_data`` carries, for each (N, replicate), the number of
    bound cycles (``n_bound_col``) out of the cycles in the summary
    window (``n_window_col``), as built by ``CR_stats_N_sweep`` in
    ``model.py``. The counts from all N and replicates are fitted with
    one logistic regression of the bound fraction on ln N, and the
    threshold is read off the fitted curve at probability ``theta``.

    Parameters
    ----------
    per_rep_data : pandas.DataFrame
        One row per (N, replicate), containing at least ``N_col``,
        ``n_bound_col``, and ``n_window_col``.
    N_col : str, default="N"
        Name of the column containing population sizes.
    n_bound_col : str, default="n_bound"
        Name of the column containing, for each (N, replicate), the
        number of cycles in the summary window where the budget
        constraint bound.
    n_window_col : str, default="n_window"
        Name of the column containing the number of cycles considered
        for that (N, replicate) (the denominator for ``n_bound_col``).
    theta : float, default=0.5
        Target probability at which the threshold is read off the
        fitted curve. 0.5 (the default) means "bound in at least half
        of cycles".
    log_N : bool, default=True
        If True (default), fit the logit as linear in ln(N) rather than
        in N.

    Returns
    -------
    float
        Estimated Saturation Threshold, i.e. the population size at
        which the fitted binding probability crosses ``theta``.
        Returns ``np.nan`` if there is no usable data, if all rows have
        zero valid cycles, if the fitted curve never crosses ``theta``
        (e.g. the slope has the wrong sign or is exactly zero), or if
        the fitted crossing point falls outside the range of N values
        fitted (the estimator does not extrapolate).

    Raises
    ------
    ValueError
        Raised if any retained population size is not positive.

    Notes
    -----
    This is a point estimate only. Cycles within a replicate are
    autocorrelated, so the GLM's standard errors understate the
    uncertainty; :func:`bootstrap_saturation_threshold` gives the CI by
    resampling whole replicates.
    """
    d = per_rep_data[[N_col, n_bound_col, n_window_col]].dropna().copy()
    d = d[d[n_window_col] > 0]

    if d.empty:
        return float("nan")

    N = d[N_col].to_numpy(dtype=float)
    if np.any(N <= 0):
        raise ValueError("All N must be > 0.")

    successes = d[n_bound_col].to_numpy(dtype=float)
    trials = d[n_window_col].to_numpy(dtype=float)
    failures = trials - successes

    x = np.log(N) if log_N else N
    exog = sm.add_constant(x)
    endog = np.column_stack([successes, failures])

    try:
        # Near-complete separation (unbound at small N, bound at large N)
        # makes the coefficients large and overflows exp() in the logit
        # link. This is expected; degenerate fits are caught below.
        with np.errstate(over="ignore"):
            fit = sm.GLM(endog, exog, family=sm.families.Binomial()).fit()
    except Exception:
        return float("nan")

    beta0, beta1 = fit.params
    if beta1 == 0 or not np.isfinite(beta1):
        return float("nan")

    logit_theta = math.log(theta / (1.0 - theta))
    x_star = (logit_theta - beta0) / beta1

    if not np.isfinite(x_star):
        return float("nan")

    # A near-flat fit (no binding anywhere in the range) can put x_star
    # far out and overflow exp(); the checks below reject such results.
    with np.errstate(over="ignore"):
        estimate = float(np.exp(x_star)) if log_N else float(x_star)

    if not np.isfinite(estimate):
        return float("nan")

    # Do not extrapolate: a crossing outside the fitted range of N is
    # not an observed threshold.
    if estimate < N.min() or estimate > N.max():
        return float("nan")

    return estimate


def bootstrap_saturation_threshold(
    per_rep_data: pd.DataFrame,
    N_col: str = "N",
    n_bound_col: str = "n_bound",
    n_window_col: str = "n_window",
    theta: float = 0.5,
    log_N: bool = True,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Bootstrap confidence interval for :func:`saturation_threshold_binomial`.

    Cycles within a replicate are autocorrelated, so replicates are the
    independent unit. At each bootstrap iteration, the replicates at
    each N are resampled with replacement and the threshold is
    re-estimated from the resampled data.

    Parameters
    ----------
    per_rep_data : pandas.DataFrame
        One row per (N, replicate); see :func:`saturation_threshold_binomial`.
    N_col, n_bound_col, n_window_col, theta, log_N
        Passed through to :func:`saturation_threshold_binomial` on each
        resample.
    n_bootstrap : int, default=2000
        Number of bootstrap resamples.
    ci_level : float, default=0.95
        Coverage level, e.g. 0.95 for a 95% CI.
    rng : numpy.random.Generator, optional
        Seeded generator; a default-seeded one is created if omitted.

    Returns
    -------
    dict
        ``"estimate"``: point estimate from :func:`saturation_threshold_binomial`
        on the unresampled data.
        ``"ci_lower"``, ``"ci_upper"``: bootstrap percentile CI bounds.
        ``"n_bootstrap_valid"``: number of bootstrap resamples that
        produced a finite threshold estimate (resamples where the
        fitted curve never crosses theta are dropped).
        ``"ci_lower"`` and ``"ci_upper"`` are ``np.nan`` if no resample
        produced a finite estimate.
    """
    if rng is None:
        rng = np.random.default_rng()

    point = saturation_threshold_binomial(
        per_rep_data, N_col, n_bound_col, n_window_col, theta, log_N
    )

    groups = {
        N_val: g.reset_index(drop=True)
        for N_val, g in per_rep_data.groupby(N_col)
    }

    boot_vals = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        resampled = []
        for g in groups.values():
            idx = rng.integers(0, len(g), size=len(g))
            resampled.append(g.iloc[idx])
        boot_df = pd.concat(resampled, ignore_index=True)
        try:
            boot_vals[b] = saturation_threshold_binomial(
                boot_df, N_col, n_bound_col, n_window_col, theta, log_N
            )
        except Exception:
            boot_vals[b] = float("nan")

    boot_vals = boot_vals[np.isfinite(boot_vals)]
    alpha = (1.0 - ci_level) / 2.0

    if len(boot_vals) == 0:
        return {
            "estimate": point,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "n_bootstrap_valid": 0,
        }

    return {
        "estimate": point,
        "ci_lower": float(np.quantile(boot_vals, alpha)),
        "ci_upper": float(np.quantile(boot_vals, 1.0 - alpha)),
        "n_bootstrap_valid": int(len(boot_vals)),
    }


def predict_accumulation_threshold(
    pm: dict[str, Any],
    *,
    xtol: float = 1e-12,
) -> float:
    """
    Predict the Accumulation Threshold N*_accum from eta, g, psi and beta_max.

    Implements SM 3.2 ("The Accumulation Threshold"). With kappa = 0
    and every CV at beta_i = beta_max, the threshold is the root in N of
    the B = 1 equilibrium condition (SM Eq. 3.7), with the rate of
    innovation scaled by intelligence as in SM 2.7 (Eq. 2.15),
    eta(g) = eta_0 * g**epsilon_eta::

        eta_0 * g**epsilon_eta * N**psi * (1 - 1/(N*beta_max))
            * 2**(N - 1/beta_max) = 1

    which balances innovations surviving introduction
    (p_innov = 1/(N*beta_max)) against stochastic loss of an established
    CV (p_est = (1/2)**(N - 1/beta_max)). ``phi`` drops out at B = 1.

    The equation has no elementary closed form but is monotone in N, so
    the root is obtained numerically. We solve the log form used in the
    elasticity derivation (SM 3.5.1)::

        F(N) = ln(eta(g)) + psi*ln(N) + ln(1 - 1/(N*beta_max))
               + (N - 1/beta_max)*ln(2) = 0

    on N > 1/beta_max, where F is strictly increasing from -inf, using
    Brent's method on an expanding bracket. For psi = 0.7, eta_0 = 0.005,
    g = 1, beta_max = 0.9 this gives N*_accum ~ 7.03 (7.0 in SM 3.2).

    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain ``eta`` (eta_0), ``psi`` and
        ``beta_max``. ``g`` and ``epsilon_eta`` are used if present
        (defaults 1.0 and 0.0, i.e. no intelligence effect), matching the
        innovation rate eta * g**epsilon_eta used in the simulation.
    xtol : float, default=1e-12
        Absolute tolerance on N passed to the root finder.

    Returns
    -------
    float
        Predicted Accumulation Threshold N*_accum (continuous, not rounded,
        so it is directly comparable with the log-interpolated empirical
        threshold). Returns ``nan`` for non-positive ``eta``, ``g``,
        ``psi`` or ``beta_max``.

    Notes
    -----
    As in the SM derivation, kappa is set to 0.
    """
    from scipy.optimize import brentq

    psi = float(pm["psi"])
    eta = float(pm["eta"])
    beta_max = float(pm["beta_max"])
    g = float(pm.get("g", 1.0))
    epsilon_eta = float(pm.get("epsilon_eta", 0.0))

    if eta <= 0.0 or g <= 0.0 or psi <= 0.0 or beta_max <= 0.0:
        return float("nan")

    # Effective rate of innovation eta(g) = eta_0 * g**epsilon_eta
    log_eta_g = math.log(eta) + epsilon_eta * math.log(g)

    ln2 = math.log(2.0)
    N_min = 1.0 / beta_max  # below this p_innov >= 1: no CV survives introduction

    def F(N: float) -> float:
        return (
            log_eta_g
            + psi * math.log(N)
            + math.log(1.0 - N_min / N)
            + (N - N_min) * ln2
        )

    # F -> -inf as N -> N_min from above and is strictly increasing,
    # so find a lower point with F < 0 and expand upwards until F > 0.
    lo = N_min * (1.0 + 1e-12)
    hi = N_min + 1.0
    while F(hi) <= 0.0:
        lo = hi
        hi = N_min + 2.0 * (hi - N_min)

    return float(brentq(F, lo, hi, xtol=xtol))


def generate_positive_random_numbers(
    mean: float,
    std: float,
    num_samples: int,
    rng: np.random.Generator,
    *,
    distribution: str = "gamma",
    lower_bound: float = 1e-10,
    upper_bound: float | None = None,
) -> np.ndarray:
    """
    Generate bounded positive random samples with a specified mean and standard deviation.

    This function draws random numbers from either a gamma or log-normal
    distribution, parameterized so that the unbounded distribution has the requested
    mean and standard deviation. Optional lower and upper bounds are enforced by
    rejection sampling. Degenerate zero-variance cases return a constant array if
    the requested mean lies within bounds.

    Parameters
    ----------
    mean : float
        Target mean of the underlying distribution. Must be strictly positive.
    std : float
        Target standard deviation. Must be non-negative.
    num_samples : int
        Number of samples to generate. Must be non-negative.
    rng : numpy.random.Generator
        NumPy random number generator used for sampling.
    distribution : {"gamma", "log_normal"}, default="gamma"
        Distribution family from which to sample.
    lower_bound : float, default=1e-10
        Inclusive lower bound imposed on accepted samples. If a non-positive value
        is supplied, it is replaced internally by the smallest positive normal float.
    upper_bound : float or None, default=None
        Inclusive upper bound imposed on accepted samples. If `None`, no finite
        upper bound is imposed.

    Returns
    -------
    numpy.ndarray
        Array of accepted positive samples.

    Raises
    ------
    ValueError
        Raised for invalid sample counts, invalid mean or standard deviation,
        invalid bounds, unknown distribution names, or invalid distribution
        parameters.

    Notes
    -----
    The bounds are applied to sampled values, not used to reparameterize the
    distribution. The accepted sample will therefore not generally have exactly the
    requested mean and standard deviation once truncation is imposed. Very restrictive
    bounds can make rejection sampling slow.
    """
    def _lognormal_mu_sigma_from_mean_std(m: float, s: float) -> tuple[float, float]:
        if m <= 0:
            raise ValueError("mean must be > 0 for a log-normal.")
        if s < 0:
            raise ValueError("std must be >= 0.")
        sigma2 = math.log(1.0 + (s * s) / (m * m))
        sigma = math.sqrt(sigma2)
        mu = math.log(m) - 0.5 * sigma2
        return mu, sigma

    def _gamma_shape_scale_from_mean_std(m: float, s: float) -> tuple[float, float]:
        if m <= 0:
            raise ValueError("mean must be > 0 for a gamma distribution.")
        if s < 0:
            raise ValueError("std must be >= 0.")
        if s == 0:
            return math.inf, 0.0
        shape = (m / s) ** 2
        scale = (s * s) / m
        return shape, scale

    def _draw_with_rejection(draw_func, n: int, L: float, U: float) -> np.ndarray:
        out = np.empty(n, dtype=float)
        filled = 0
        while filled < n:
            batch_size = n - filled
            x = draw_func(batch_size)
            mask = (x >= L) & (x <= U)
            n_keep = int(mask.sum())
            if n_keep == 0:
                continue
            n_copy = min(n_keep, n - filled)
            out[filled : filled + n_copy] = x[mask][:n_copy]
            filled += n_copy
        return out

    if num_samples < 0:
        raise ValueError("num_samples must be >= 0.")
    if mean <= 0:
        raise ValueError("mean must be > 0.")
    if std < 0:
        raise ValueError("std must be >= 0.")

    L = float(lower_bound)
    if L <= 0.0:
        L = np.finfo(float).tiny

    U = float(upper_bound) if upper_bound is not None else np.inf
    if upper_bound is not None and U <= L:
        raise ValueError("upper_bound must be > lower_bound.")

    if distribution == "log_normal":
        if std == 0.0:
            if not (L <= mean <= U):
                raise ValueError(
                    f"Degenerate log-normal at mean={mean} lies outside "
                    f"[lower_bound={L}, upper_bound={U}]."
                )
            return np.full(num_samples, mean, dtype=float)

        mu, sigma = _lognormal_mu_sigma_from_mean_std(mean, std)

        if not (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"Invalid log-normal parameters: mu={mu}, sigma={sigma}")

        return _draw_with_rejection(
            lambda n: rng.lognormal(mean=mu, sigma=sigma, size=n),
            num_samples,
            L,
            U,
        )

    if distribution == "gamma":
        if std == 0.0:
            if not (L <= mean <= U):
                raise ValueError(
                    f"Degenerate gamma at mean={mean} lies outside "
                    f"[lower_bound={L}, upper_bound={U}]."
                )
            return np.full(num_samples, mean, dtype=float)

        shape, scale = _gamma_shape_scale_from_mean_std(mean, std)

        if not (
            np.isfinite(shape)
            and np.isfinite(scale)
            and shape > 0.0
            and scale > 0.0
        ):
            raise ValueError(f"Invalid gamma parameters: shape={shape}, scale={scale}")

        return _draw_with_rejection(
            lambda n: rng.gamma(shape=shape, scale=scale, size=n),
            num_samples,
            L,
            U,
        )

    raise ValueError(f"Unknown distribution: {distribution}")


def bootstrap_ci(
    values,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    rng: np.random.Generator | None = None,
    weights=None,
) -> dict:
    """
    Bootstrap confidence interval for the mean of *values*.

    Parameters
    ----------
    values : array-like
        Sample of finite floats.
    n_bootstrap : int
        Number of bootstrap resamples.
    ci_level : float
        Coverage level, e.g. 0.95 for a 95 % CI.
    rng : numpy Generator, optional
        Seeded generator for reproducibility.  A fresh generator is
        created if *None*.
    weights : array-like, optional
        Non-negative weight of each value. When given, the mean (observed
        and in each resample) is the weighted mean, so that a value
        averaged over more observations counts for more. Values with zero
        weight are dropped.

    Returns
    -------
    dict with keys: mean, ci_lower, q25, q75, ci_upper.
    All values are NaN when *values* contains fewer than 2 finite entries.
    """
    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.ones_like(values)
    weights = np.asarray(weights, dtype=float)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[keep], weights[keep]
    observed_mean = (float(np.average(values, weights=weights))
                     if len(values) > 0 else np.nan)
    nan_result = {
        "mean": observed_mean,
        "ci_lower": np.nan,
        "q25": np.nan,
        "q75": np.nan,
        "ci_upper": np.nan,
    }
    if len(values) < 2:
        return nan_result
    if rng is None:
        rng = np.random.default_rng()
    n_reps = len(values)
    alpha = (1.0 - ci_level) / 2.0
    indices = rng.integers(0, n_reps, size=(n_bootstrap, n_reps))
    w = weights[indices]
    boot_means = (values[indices] * w).sum(axis=1) / w.sum(axis=1)
    return {
        "mean": observed_mean,
        "ci_lower": float(np.percentile(boot_means, 100.0 * alpha)),
        "q25": float(np.percentile(boot_means, 25.0)),
        "q75": float(np.percentile(boot_means, 75.0)),
        "ci_upper": float(np.percentile(boot_means, 100.0 * (1.0 - alpha))),
    }


def compute_bootstrap_bands(
    per_rep_data: pd.DataFrame,
    metric: str,
    N_values,
    N_col: str = "N",
    n_bootstrap: int = 2000,
    rng: np.random.Generator | None = None,
    weight_col: str | None = None,
) -> dict:
    """
    Apply :func:`bootstrap_ci` across all N values in *N_values*.

    Parameters
    ----------
    per_rep_data : DataFrame
        One row per (N, replication); must contain columns *N_col* and *metric*.
    metric : str
        Column name to compute bands for.
    N_values : array-like
        Ordered sequence of N values (same order as the summary DataFrame).
    N_col : str
        Column name identifying the N value.
    n_bootstrap : int
        Resamples per N value.
    rng : numpy Generator, optional
        Seeded generator; a default-seeded one is created if *None*.
    weight_col : str, optional
        Column holding each replicate's weight (see :func:`bootstrap_ci`).

    Returns
    -------
    dict with keys ci_lower, q25, q75, ci_upper, each a numpy array
    aligned with *N_values*.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    ci_lower, q25_arr, q75_arr, ci_upper = [], [], [], []
    for N_val in N_values:
        sel = per_rep_data[N_col] == N_val
        rows = per_rep_data.loc[sel, metric].to_numpy(dtype=float)
        w = (per_rep_data.loc[sel, weight_col].to_numpy(dtype=float)
             if weight_col is not None else None)
        ci = bootstrap_ci(rows, n_bootstrap=n_bootstrap, rng=rng, weights=w)
        ci_lower.append(ci["ci_lower"])
        q25_arr.append(ci["q25"])
        q75_arr.append(ci["q75"])
        ci_upper.append(ci["ci_upper"])
    return {
        "ci_lower": np.array(ci_lower),
        "q25": np.array(q25_arr),
        "q75": np.array(q75_arr),
        "ci_upper": np.array(ci_upper),
    }



