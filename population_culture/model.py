#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core of the population and culture model (SM Appendix 2).

The Cultural Repertoire (CR) is a pandas DataFrame with one row per
Cultural Variant (CV). Each cycle (SM 2.4.2):

1. Innovation: new CVs arrive (Eq. 2.4).
2. Merging: the new CVs join the CR.
3. Selective diffusion: each CV's infectivity is set by its return
   (Eq. 2.6), and its number of adopting communities by the SIS
   equilibrium (Eq. 2.10).
4. Pruning: the lowest-return CVs are removed until Cost per Community
   fits the budget (Eq. 2.11). CVs with no adopting communities leave
   the CR.
5. Stochastic loss: each CV is lost with probability p_x,i (Eq. 2.13),
   at the population size used for diffusion.
6. Population growth: Utility per Community of the surviving CR sets
   the population size of the next cycle (SM 2.6, Eq. 2.14).

With population shocks (SM 4.7.1), a shock may reduce population size
at the start of a cycle, before diffusion.
Intelligence g scales eta, c_0 and u_0 (Eq. 2.15). Parameters switch on
the variants of Appendix 4: returns to adoption (4.5), population shocks
(4.7.1), and fluctuations in costs and utilities (4.7.2).

CR_stats_N_sweep and CR_stats_eta_sweep repeat runs across N and eta and
estimate the thresholds of SM 2.5.
"""

import numpy as np
import pandas as pd
import os
import sys
import copy
import concurrent.futures
import multiprocessing
import warnings
warnings.resetwarnings()
warnings.filterwarnings("ignore", category=DeprecationWarning)
from . import experiment_management as em
from . import analysis_helpers as ah
from . import visualization as vz
from .parameters import rename_old_keys

def apply_stochastic_loss(df, rng):
    """
    Remove each CV independently with probability `p_loss` (SM 2.3.4).

    Returns
    -------
    survivors : pandas.DataFrame
        The CR after the losses.
    n_lost : int
        Number of CVs lost this cycle.
    """
    if df.empty:
        return df, 0
    rolls = rng.uniform(0.0, 1.0, size=len(df))
    lost = rolls < df["p_loss"]
    survivors = df[~lost].copy()
    return survivors, int(lost.sum())


def generate_CR(size, pm):
    """
    Create `size` new Cultural Variants.

    Each CV draws a cost c_i and a utility u_i independently from F_c and
    F_u (SM 2.3), with means c_0 (`baseline_cost_mean`) and u_0
    (`baseline_utility_mean`). Costs are bounded to
    [`baseline_cost_min`, 0.99]. Both are then scaled by intelligence,
    x(g) = x_0 g^epsilon_x (Eq. 2.15).

    Parameters
    ----------
    size : int
        Number of CVs to create (may be 0).
    pm : dict
        Run parameters. Uses the cost and utility distribution settings,
        `g`, `epsilon_c`, `epsilon_u`, the generator `pm["rng"]` and the
        ID counter `pm["next_ID"]` (set by simulate_single_run).

    Returns
    -------
    pandas.DataFrame
        One row per CV, with its cost, utility and a unique `ID`. The state
        columns (I, p, beta, r, p_loss) start at zero and `is_new` is False.
    """
    baseline_utilities = ah.generate_positive_random_numbers(
        pm['baseline_utility_mean'], pm['baseline_utility_sd'], size, pm["rng"],
        distribution=pm['U_distribution'])
    baseline_utilities = baseline_utilities * pm['g']**pm['epsilon_u']
    first_ID = pm.get('next_ID', 0)
    IDs = np.arange(first_ID, first_ID + size, dtype=int)
    pm['next_ID'] = first_ID + size
    baseline_costs = ah.generate_positive_random_numbers(
        pm['baseline_cost_mean'], pm['baseline_cost_sd'], size, pm["rng"],
        distribution=pm['cost_distribution'], upper_bound=0.99,
        lower_bound=pm['baseline_cost_min'])
    baseline_costs = baseline_costs * pm['g']**pm['epsilon_c']
    zeros = np.zeros(size)
    df = pd.DataFrame({
        'N': zeros, 'baseline_costs': baseline_costs, 'actual_costs': zeros,
        'baseline_utilities': baseline_utilities, 'MU': zeros,
        'actual_utilities': zeros, 'p': zeros, 'I': zeros,
        'beta': np.full(size, 1e-18),   # small positive default
        'r': zeros, 'p_loss': zeros, 'ID': IDs,
        'is_new': np.zeros(size, dtype=bool)})
    return df


def generate_innovations(df, pm):
    """
    Draw this cycle's innovations (SM 2.3.1).

    The number of innovations is V(t) ~ Poisson(E[V(t)]), with

        E[V(t)] = eta(g) (B(t) + kappa)^phi N(t)^psi          (Eq. 2.4)

    where B(t) = len(df) is CR Size and eta(g) = eta g^epsilon_eta
    (Eq. 2.15).

    Parameters
    ----------
    df : pandas.DataFrame
        The current CR.
    pm : dict
        Run parameters. Uses `N`, `eta`, `g`, `epsilon_eta`, `kappa`, `phi`,
        `psi` and `pm["rng"]`.

    Returns
    -------
    pandas.DataFrame
        The new CVs only, with `is_new` True. The caller merges them into
        the CR.
    """
    if pm['N'] > 0:
        lam = (pm['N']**pm['psi'] * (pm['eta'] * pm['g']**pm['epsilon_eta'])
               * (len(df) + pm['kappa'])**pm['phi'])
        size = pm["rng"].poisson(lam=lam)
    else:
        size = 0
    innovations = generate_CR(size, pm)
    innovations['is_new'] = True
    return innovations


def _uptake_factor(p, exponent, pm):
    """
    Uptake factor ``p**exponent``, normalised to an uptake-weighted mean of one.

    Both the cost and the utility specification scale a CV's realized
    value by a power of its uptake. Left as written, that power is
    implicitly anchored at ``p = 1``, where no CV sits, so it shifts the
    overall level by an amount depending on mean uptake rather than on
    the exponent. Normalising removes the shift and leaves the curvature
    untouched.

    The mean is weighted by uptake, sum(p * factor) / sum(p), because
    cost per community and utility per community weight each CV by its
    uptake. With this weighting, a repertoire whose CVs share the same
    baseline value has the same cost (or utility) per community as under
    the constant specification: the perturbation changes how the value is
    spread across CVs of different uptake, not its level. (An unweighted
    mean would instead give CVs held by few communities a per-adopter
    bonus, raising or lowering the level depending on the repertoire.)

    The mean is taken over the CVs supplied, and is therefore a property
    of the current repertoire. Normalising by the mean of this factor
    alone, rather than by the mean of the realized values themselves,
    leaves cost and utility free to vary with whichever CVs selection
    retains.

    Parameters
    ----------
    p : float or array-like
        Uptake probability or uptake level.

    exponent : float
        ``cost_alpha - 1`` for costs, ``U_alpha - 1`` for utilities.

    pm : dict
        Parameter dictionary; uses ``"p_epsilon"`` if present.

    Returns
    -------
    numpy.ndarray
        Uptake factor with uptake-weighted mean one. Returns ones where the mean is not
        positive and finite, which reduces the caller to its constant
        specification.

    Notes
    -----
    Uptake values are clipped below by ``p_epsilon`` to avoid numerical
    instability near zero uptake. With a single CV, or with every CV at
    the same uptake, the factor is one throughout and the constant
    specification is recovered exactly.
    """
    eps = pm.get('p_epsilon', 1e-8)
    p_safe = np.clip(np.asarray(p, dtype=float), eps, 1.0)
    shape = np.power(p_safe, exponent)
    m = np.sum(p_safe * shape) / np.sum(p_safe)
    if m <= 0 or not np.isfinite(m):
        return np.ones_like(shape)
    return shape / m


def realized_utility(p, u, pm):
    """
    Utility per adopter of each CV at uptake p.

    "constant" (Assumption A3): u_i.
    "diminishing returns" (SM 4.5): u_i p_i^(alpha_u - 1), normalized to an
    uptake-weighted mean of one (see _uptake_factor), so that total utility
    is proportional to p_i^alpha_u.
    """
    U_method = pm['U_method']

    if U_method == "constant":
        return u

    if U_method == "diminishing returns":
        U_alpha = pm['U_alpha']
        if not (0 < U_alpha <= 1):
            raise ValueError("For diminishing returns, U_alpha must satisfy 0 < U_alpha <= 1.")
        return u * _uptake_factor(p, U_alpha - 1.0, pm)

    raise ValueError(f"Unknown U_method: {U_method}")


def marginal_utility(p, u, pm):
    """
    Derivative of total utility with respect to p: u_i under A3, alpha_u
    times the realized utility under "diminishing returns".
    """
    U_method = pm['U_method']

    if U_method == "constant":
        return u

    if U_method == "diminishing returns":
        U_alpha = pm['U_alpha']
        if not (0 < U_alpha <= 1):
            raise ValueError("For diminishing returns, U_alpha must satisfy 0 < U_alpha <= 1.")
        return u * U_alpha * _uptake_factor(p, U_alpha - 1.0, pm)

    raise ValueError(f"Unknown U_method: {U_method}")


def realized_cost(p, c, pm):
    """
    Cost per adopter of each CV at uptake p.

    "constant" (Assumption A3): c_i.
    "increasing marginal cost" (SM 4.5): c_i p_i^(alpha_c - 1), normalized
    to an uptake-weighted mean of one (see _uptake_factor), so that total
    cost is proportional to p_i^alpha_c.
    """
    cost_method = pm['cost_method']

    if cost_method == "constant":
        return c

    if cost_method == "increasing marginal cost":
        cost_alpha = pm['cost_alpha']
        if cost_alpha < 1:
            raise ValueError("For increasing marginal cost, cost_alpha must satisfy cost_alpha >= 1.")
        return c * _uptake_factor(p, cost_alpha - 1.0, pm)

    raise ValueError(f"Unknown cost_method: {cost_method}")


def marginal_cost(p, c, pm):
    """
    Derivative of total cost with respect to p: c_i under A3, alpha_c
    times the realized cost under "increasing marginal cost".
    """
    cost_method = pm['cost_method']

    if cost_method == "constant":
        return c

    if cost_method == "increasing marginal cost":
        cost_alpha = pm['cost_alpha']
        if cost_alpha < 1:
            raise ValueError("For increasing marginal cost, cost_alpha must satisfy cost_alpha >= 1.")
        return c * cost_alpha * _uptake_factor(p, cost_alpha - 1.0, pm)

    raise ValueError(f"Unknown cost_method: {cost_method}")


def _variant_shock(values, sd, rng):
    """Multiply values by independent lognormal factors with mean one (SM 4.7.2)."""
    if sd == 0:
        return values.copy()
    Z = rng.normal(size=len(values))
    return values * np.exp(-0.5 * sd ** 2 + sd * Z)


def diffuse_and_prune(df, pm):
    """
    Selective diffusion and pruning for one cycle (SM 2.3.2 and 2.3.3).

    1. Returns: r_i = MU_i / MC_i. Under Assumption A3 (the default
       "constant" methods) this is u_i / c_i. Under the returns-to-adoption
       variants (SM 4.5), marginal values depend on uptake and are evaluated
       at the CV's uptake in the previous cycle (1/N for a new CV). With
       variant shocks (SM 4.7.2), c_i and u_i are first multiplied by
       independent lognormal factors with mean one, redrawn every cycle.
    2. Infectivity: beta_i = beta_max r_i / r_max                  (Eq. 2.6)
    3. SIS equilibrium: I*_i = N - 1/beta_i if N beta_i > 1, else 0 (Eq. 2.10)
    4. Pruning: while Cost per Community exceeds the budget (Eq. 2.11), the
       CV with the lowest remaining return is set to I*_i = 0.

    The shocked costs and utilities are written to the columns
    `costs_with_noise` and `utilities_with_noise`, and the returns to `r`.

    Parameters
    ----------
    df : pandas.DataFrame
        The CR, including this cycle's innovations.
    pm : dict
        Run parameters. Uses `N`, `beta_max`, `budget_epsilon`, the variant
        shock settings, the cost and utility methods and `pm["rng"]`.

    Returns
    -------
    I_star : numpy.ndarray
        Equilibrium number of adopting communities of each CV, after pruning.
    beta : numpy.ndarray
        Infectivity of each CV, used for the loss probabilities.
    error : int
        1 if no CV has a positive return, if N <= 0, or if the budget cannot
        be met; otherwise 0.
    unconstrained_cost_per_community : float
        Cost per Community before pruning (a diagnostic).

    Notes
    -----
    The budget is applied as C(t) <= 1 - `budget_epsilon` (0.99 by default).
    """
    size = len(df)
    budget = 1.0 - pm.get('budget_epsilon', 1e-2)

    if size == 0:
        return np.zeros(0), np.zeros(0), 0, 0.0

    N = pm['N']
    rng = pm['rng']
    beta_max = pm['beta_max']

    baseline_costs = df['baseline_costs'].to_numpy(copy=False)
    baseline_utilities = df['baseline_utilities'].to_numpy(copy=False)

    # Variant shocks (SM 4.7.2). The shocked values are the ones incurred and
    # received this cycle: they set returns and count against the budget.
    # Utilities are drawn before costs.
    utilities_with_noise = _variant_shock(baseline_utilities, pm['variant_shock_sd_u'], rng)
    df['utilities_with_noise'] = utilities_with_noise
    costs_with_noise = _variant_shock(baseline_costs, pm.get('variant_shock_sd_c', 0.0), rng)
    df['costs_with_noise'] = costs_with_noise

    # Returns, at the uptake of the previous cycle (1/N for new CVs).
    # Marginal costs are floored at p_epsilon only to avoid division by zero.
    cost_eps = pm.get('p_epsilon', 1e-8)
    p_prev = df['p'].to_numpy(dtype=float, copy=True)
    p_prev[p_prev <= 0] = 1.0 / N if N > 0 else 1.0
    MU_prev = marginal_utility(p_prev, utilities_with_noise, pm)
    MC_prev = np.clip(marginal_cost(p_prev, costs_with_noise, pm), cost_eps, None)
    returns = MU_prev / MC_prev
    df['r'] = returns

    max_return = np.max(returns)
    if max_return <= 0 or N <= 0:
        return np.zeros(size), np.zeros(size), 1, 0.0

    # Infectivity (Eq. 2.6) and SIS equilibrium (Eq. 2.10).
    beta_values = beta_max * (returns / max_return)
    R0_values = N * beta_values
    I_star = np.where(R0_values > 1.0, N * (1.0 - 1.0 / R0_values), 0.0)

    def cost_per_community(I):
        """C(t) at adopter counts I, with realized costs at uptake I/N."""
        costs = costs_with_noise.copy()
        held = I > 0
        if held.any():
            costs[held] = realized_cost(I[held] / N, costs_with_noise[held], pm)
        return float(np.sum(costs * I) / N)

    unconstrained_cost_per_community = cost_per_community(I_star)

    # Pruning (Eq. 2.11): drop the lowest-return CVs until the budget is met.
    for cv in np.argsort(returns):
        if cost_per_community(I_star) <= budget:
            break
        I_star[cv] = 0.0

    error = 1 if cost_per_community(I_star) > budget else 0
    return I_star, beta_values, error, unconstrained_cost_per_community


def loss_probability(beta, N, is_new):
    """
    Per-cycle probability of stochastic loss, p_x,i (SM 2.3.4, Eq. 2.13).

    Established CV: (1/2)^(N - 1/beta_i), Kendall's result for the critical
        birth-death process with n = I*_i, clipped to [0, 1].
    New CV (an innovation of this cycle): min(1, 1/(N beta_i)).

    Both are evaluated at the population size used for diffusion in this
    cycle.
    """
    beta = np.asarray(beta, dtype=float)
    if N <= 0:
        return np.zeros(len(beta))
    with np.errstate(divide='ignore', over='ignore'):
        p_loss = np.clip(0.5 ** (N - 1.0 / beta), 0.0, 1.0)
    new = np.asarray(is_new, dtype=bool) & (beta > 0)
    p_loss[new] = np.minimum(1.0, 1.0 / (N * beta[new]))
    return p_loss


def next_population_size(N, U, pm):
    """
    Population size in the next cycle (SM 2.6, Eq. 2.14).

        N(t+1) = N(t) exp(rho_t)
        rho_t  = rho_0 (1 - N(t)/N_0)
                 + rho_U max(0, U(t) - U_subsistence) (1 - N(t)/K)

    N_0 is the initial population size of the run. Without positive
    feedback, K = N_0, so N returns to N_0. As safeguards, rho_t is limited
    to [-1, 1] and N(t+1) to 10 K.
    """
    rho = (pm['rho_0'] * (1 - N / pm['N0'])
           + pm['rho_U'] * max(0.0, U - pm['U_subsistence']) * (1 - N / pm['K']))
    if rho > 1:
        print(f"Warning: growth rate rho too high ({rho:.3f}), capping to 1.0")
        rho = 1.0
    elif rho < -1:
        print(f"Warning: growth rate rho too negative ({rho:.3f}), capping to -1.0")
        rho = -1.0
    N_next = N * np.exp(rho)
    if N_next > pm['K'] * 10:
        N_next = pm['K'] * 10
        print('warning - N>10*K')
    return N_next


def simulate_one_cycle(df, pm):
    """
    Selective diffusion and pruning for one cycle (SM 2.4.2, steps 3-4).

    Order:
    1. Population shock (SM 4.7.1): with probability `p_shock`, N is
       multiplied by 1 - `shock_depth`. The result is written to pm["N"].
    2. diffuse_and_prune. CVs with I*_i = 0 (pruned, or unable to
       establish at this N) leave the CR.
    3. Uptake p_i = I*_i / N and realized costs and utilities.
    4. loss_probability (Eq. 2.13), at this cycle's N.

    The caller then makes the loss draws (apply_stochastic_loss) and
    applies the growth rule to Utility per Community after the loss.

    Returns
    -------
    df : pandas.DataFrame
        The CR after diffusion and pruning, with `p_loss` set (possibly
        empty).
    error : int
        1 if diffuse_and_prune failed (no CV with a positive return, or a
        budget that cannot be met); otherwise 0.
    unconstrained_cost_per_community : float
        Passed through from diffuse_and_prune (nan if the CR was empty).
    """
    N = pm["N"]

    # N is kept as a float throughout: rounding it each cycle would switch
    # off growth at small N while shocks still cut it.
    # With shocks switched on, the shock draw is made in every cycle. With
    # shocks off, the (unused) draw is still made in cycles with CVs, as in
    # the code that produced the paper's results, so that the random
    # streams, and therefore those results, are unchanged.
    if pm['p_shock'] > 0 or len(df) > 0:
        if pm['rng'].uniform() < pm['p_shock']:
            N = N * (1 - pm['shock_depth'])
    pm['N'] = N   # diffusion and loss use N after any shock, before growth

    if len(df) == 0:
        return df, 0, float("nan")

    I_values, beta_values, error, unconstrained_cpc = diffuse_and_prune(df, pm)
    if error == 1:
        return df.iloc[0:0], 1, unconstrained_cpc

    # CVs with I = 0 (pruned, or unable to establish at this N) have no
    # adopters and leave the CR. If none is left, the CR is empty: an
    # ordinary outcome, not a failure.
    active = I_values > 0
    if not active.any():
        return df.iloc[0:0], 0, unconstrained_cpc
    df = df[active].copy()
    df.reset_index(drop=True, inplace=True)

    df['I'] = I_values[active]
    df['p'] = df['I'] / N if N > 0 else 0.0
    df['MU'] = marginal_utility(df['p'], df['utilities_with_noise'], pm)
    df['actual_utilities'] = realized_utility(df['p'], df['utilities_with_noise'], pm)
    df['actual_costs'] = realized_cost(df['p'], df['costs_with_noise'], pm)

    # beta is the infectivity used for diffusion (beta_max r_i / r_max),
    # not a value back-derived from I and N.
    df['beta'] = beta_values[active]
    df['p_loss'] = loss_probability(df['beta'].to_numpy(), N, df['is_new'].to_numpy())

    return df, error, unconstrained_cpc


def simulate_single_run(pm, task_id, seed_sequence):
    """
    One replicate: `simulation_cycles` cycles starting from an empty CR
    (SM 2.4).

    Each cycle runs generate_innovations, merges the innovations into the
    CR, runs simulate_one_cycle and apply_stochastic_loss, and records the
    outcome measures. A cycle fails if no CV has a positive return or if
    the budget cannot be met (neither occurs with costs bounded by 0.99);
    the CR is then restored to its state at the start of that cycle. After
    more than `failed_cycles_max` consecutive failed cycles, the run stops.
    A CR that empties because no CV can establish is not a failure.

    Parameters
    ----------
    pm : dict
        Run parameters, with `N` the initial population size. Changed in
        place: `N` follows the population, and `N0`, `K` (without positive
        feedback), `next_ID` and `rng` are set.
    task_id : int
        Replicate number, used in messages and returned unchanged.
    seed_sequence : numpy.random.SeedSequence
        Seed of this replicate. The sweeps spawn one per replicate from
        `random_seed`, so the results do not depend on the number of
        processes.

    Returns
    -------
    task_id : int
    results : pandas.DataFrame
        One row per cycle:
        CR_size                 B(t), CR Size
        cost_per_community      C(t), Cost per Community (Eq. 2.3)
        utility_per_community   U(t), Utility per Community (Eq. 2.3),
                                floored at 1e-4
        cost_average            Average Cost (uptake-weighted mean c_i)
        utility_average         Average Utility (uptake-weighted mean u_i)
        population_size         N after this cycle's growth step
        population_growth       ratio of population_size to its value in the
                                previous cycle
        n_innovations           V(t)
        x_count                 number of CVs lost
        cost_per_community_unconstrained
                                Cost per Community before pruning
    log : str
        Text for the run log (CR contents if `print_CR_content`, and
        details of any failures).
    last_safe_cycle : int
        Last cycle before a run of failures; the final cycle if the run
        completed.
    """
    rename_old_keys(pm)  # parameter records of earlier runs use old names
    pm['next_ID'] = 0   # CV IDs are numbered from 0 in each replicate

    print(f"Starting Repeat #{task_id} N={round(pm['N'], 2)}")

    pm["rng"] = np.random.default_rng(seed_sequence)

    simulation_cycles = pm["simulation_cycles"]
    orig_df = generate_CR(0, pm)  # this is the original empty CR
    time = np.arange(simulation_cycles)

    n_innovations = np.zeros(simulation_cycles, dtype=float)
    n_innovations[0] = 0
    x_count = np.zeros(simulation_cycles, dtype=float)
    CR_sizes = np.zeros(simulation_cycles, dtype=float)
    utility_per_community = np.zeros(simulation_cycles, dtype=float)
    cost_per_community = np.zeros(simulation_cycles, dtype=float)
    # Average utility and cost are undefined when the CR is empty, so such
    # cycles are left as NaN rather than 0; averaging across replicates and
    # over the summary window then uses only cycles in which CVs are held.
    utility_average = np.full(simulation_cycles, np.nan, dtype=float)
    cost_average = np.full(simulation_cycles, np.nan, dtype=float)
    # Cost per Community before pruning (nan in failed cycles); a diagnostic.
    cost_per_community_unconstrained = np.full(simulation_cycles, np.nan, dtype=float)
    # N is not rounded to whole communities, so it is stored as a float.
    N_historical = np.zeros(simulation_cycles, dtype=float)
    growth_ratio = np.zeros(simulation_cycles, dtype=float)

    error = 0

    # We use a predefined carrying capacity only for simulation of positive feedback.
    # Otherwise K == N.
    if not pm['positive_feedback']:
        pm['K'] = pm['N']
    # Initial population size: the size crowding pulls back towards.
    pm['N0'] = pm['N']

    df = orig_df.copy(deep=True)

    to_write = f"\n---\nREPEAT {task_id} N={round(pm['N'], 2)}\n---"

    failed_cycle_count = 0
    last_safe_cycle = simulation_cycles - 1

    for i in time:

        if i % 50 == 0:
            print(f"Repeat #{task_id} N={round(pm['N'], 2)}: Cycle={i}", flush=True)

        old_df = df.copy(deep=True)

        n_innovations[i] = 0

        innovations = generate_innovations(df, pm)
        n_innovations[i] = len(innovations)

        if len(df) > 0 and len(innovations) > 0:
            df = pd.concat([df, innovations], ignore_index=True)
        elif len(innovations) > 0:
            df = innovations


        # Every cycle runs, even with an empty CR, so that population
        # shocks and the growth rule apply in every cycle.
        df, error, unconstrained_cpc = simulate_one_cycle(df, pm)

        if error == 1:
            failed_cycle_count += 1
            error = 0
            error_df = df.copy(deep=True)
            df = old_df.copy(deep=True)

        else:
            failed_cycle_count = 0
            df['N'] = np.full(len(df), pm['N'])
            # Not recorded in failed cycles, whose attempted state is
            # discarded; those cycles stay nan.
            cost_per_community_unconstrained[i] = unconstrained_cpc

            if pm["print_CR_content"] is True and len(df) > 0:
                to_write += "\n\nContent of Data Frame before extinctions\n {} \n".format(
                    df.to_csv(index=False)
                )

            df, x_count[i] = apply_stochastic_loss(df, pm["rng"])

            # Growth (Eq. 2.14) responds to Utility per Community of the CR
            # that survives stochastic loss (0 if the CR is empty). The new
            # N applies from the next cycle.
            U_after_loss = (df['actual_utilities'] * df['p']).sum() if len(df) > 0 else 0.0
            pm['N'] = next_population_size(pm['N'], U_after_loss, pm)

        if failed_cycle_count > pm['failed_cycles_max']:

            last_safe_cycle = i - failed_cycle_count
            str_to_write = "\n\n!! FAILED CYCLES !!\n\n"
            str_to_write += (
                "!! REPEAT {}: Too many consecutive failed cycles ({}) at time={} !!\n\n"
                .format(task_id, failed_cycle_count, i)
            )
            str_to_write += "Last safe cycle: {}\n\n".format(last_safe_cycle)

            to_write += str_to_write
            

            msg = (
                f'REPEAT #{task_id} N={round(pm["N"], 2)}: '
                f'CR at the last failed cycle (time={i})'
            )
            to_write += msg + "\n"
            to_write += error_df.to_csv(index=False)

            print(
                f"\n!! Repeat #{task_id} N={round(pm['N'], 2)}: "
                f"Too many consecutive failed cycles at time={i}. !! Ending this repeat.\n"
            )
            break

        if pm["print_CR_content"] and len(df) > 0:
            to_write += "\n\nContent of Data Frame after extinctions\n {} \n".format(
                df.to_csv(index=False)
            )

        final_size = len(df)

        N_historical[i] = pm['N']

        if i > 0 and N_historical[i - 1] > 0:
            growth_ratio[i] = N_historical[i] / N_historical[i - 1]
        else:
            growth_ratio[i] = 0

        if len(df) > 0:
            utility_per_community[i] = (df['actual_utilities'] * df['p']).sum()
            cost_per_community[i] = (df['actual_costs'] * df['p']).sum()
            utility_average[i] = np.average(df['actual_utilities'], weights=df['p'])
            CR_sizes[i] = final_size
            cost_average[i] = np.average(df['actual_costs'], weights=df['p'])
            df['is_new'] = False


    utility_per_community = np.where(utility_per_community > 0, utility_per_community, 0.0001)

    results_df = pd.DataFrame({

        'cost_per_community': cost_per_community,
        'cost_per_community_unconstrained': cost_per_community_unconstrained,
        'cost_average': cost_average,
        'CR_size': CR_sizes,
        'utility_average': utility_average,
        'utility_per_community': utility_per_community,
        'population_size': N_historical,
        'population_growth': growth_ratio,
        'n_innovations': n_innovations,
        'x_count': x_count,
    })

    return task_id, results_df, to_write, last_safe_cycle   



def aggregate_simulations(data, CR_over_time=False):
    
    """
    Run `repeat` replicates at one parameter set and average them cycle by cycle.

    Replicates run in parallel, each with its own seed spawned from
    `random_seed`. If a replicate stopped early (too many consecutive failed
    cycles), every replicate is cut to the shortest run before averaging.

    Parameters
    ----------
    data : dict
        Run parameters, including `repeat`, `max_processors`, `random_seed`
        and the output paths set by create_experiment_folder.
    CR_over_time : bool, default False
        True when called by compute_time_series: the time-series graphs are
        then drawn in the experiment folder itself rather than in a
        supplementary subfolder for this N.

    Returns
    -------
    ave_df : pandas.DataFrame
        Mean of each output column of simulate_single_run, one row per cycle.
    trimmed_results_dfs : list of pandas.DataFrame
        The replicates themselves, cut to the same length.

    Notes
    -----
    With `debug_mode`, one replicate runs in this process (seed 22) and the
    program then exits.
    """

    pm = data
    repeat = pm['repeat']

    all_results_dfs = np.empty(repeat, dtype=object)
    all_to_write = np.empty(repeat, dtype=object)
    last_safe_cycle_list = np.empty(repeat, dtype=object)

    pt = em.Printer(pm["exp_log_path"])

    if pm['debug_mode']:
        debug_ss = np.random.SeedSequence(22)
        simulate_single_run(pm, 1, debug_ss)
        sys.exit()

    num_cores = multiprocessing.cpu_count()
    max_threads = min(repeat, min(num_cores, pm["max_processors"]))

    # Deterministic child seed sequences: one per replicate
    master_ss = np.random.SeedSequence(pm["random_seed"])
    child_seed_sequences = master_ss.spawn(repeat)

    # Optional logging: record deterministic integer fingerprints for inspection
    logged_child_seeds = [
        int(ss.generate_state(1, dtype=np.uint32)[0])
        for ss in child_seed_sequences
    ]
    pt.print("SEEDS = {}".format(logged_child_seeds))

    print("PROCESSORS USED: {}".format(max_threads))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_threads) as executor:
        tasks = [
            executor.submit(
                simulate_single_run,
                copy.deepcopy(pm),
                task_id,
                child_seed_sequences[task_id]
            )
            for task_id in range(repeat)
        ]

        for task in concurrent.futures.as_completed(tasks):
            task_id, results_df, to_write, last_safe_cycle = task.result()
            all_results_dfs[task_id] = results_df
            all_to_write[task_id] = to_write
            last_safe_cycle_list[task_id] = last_safe_cycle

    for task_id in range(repeat):
        pt.print(all_to_write[task_id], log_only=True)

    safe_cycle_min = min(last_safe_cycle_list)
    trimmed_results_dfs = [d.iloc[:safe_cycle_min + 1] for d in all_results_dfs]
    combined_df = pd.concat(trimmed_results_dfs)
    ave_df = combined_df.groupby(combined_df.index).mean()

    time = np.arange(safe_cycle_min + 1)
    simulation_results = pd.DataFrame({
        'time': time,
        'cost_per_community': ave_df.cost_per_community,
        'cost_average': ave_df.cost_average,
        'CR_size': ave_df.CR_size,
        'utility_average': ave_df.utility_average,
        'utility_per_community': ave_df.utility_per_community,
        'population_size': ave_df.population_size,
        'population_growth': ave_df.population_growth,
        'innovations': ave_df.n_innovations,
        'extinctions': ave_df.x_count,
    })

    pt.write_df_to_log(simulation_results, 'Time series\n')

    if pm["plot_time_graphs"] or CR_over_time:
        simulation_cycles = pm["simulation_cycles"]
        N_string = "N={}".format(int(pm['N'])) if not CR_over_time else ""
        in_subfolder = not CR_over_time
        vz.plot_time_series(
            pm,
            ave_df,
            time,
            simulation_cycles,
            pm["exp_folder_path"],
            N_string,
            in_subfolder
        )
    return ave_df, trimmed_results_dfs


def _bootstrap_rng(pm, stream):
    """
    Random generator for one bootstrap confidence interval.

    Each interval gets its own stream, derived from the run's
    ``random_seed`` and a fixed stream number, so the intervals are
    reproducible and do not depend on the order in which they are
    computed.
    """
    return np.random.default_rng([pm["random_seed"], stream])


def CR_stats_N_sweep(orig_data):
    """
    Sweep population size and estimate the thresholds (SM 2.5).

    For each of `N_steps` values of N, log-spaced from `N_min` to `N_max`,
    runs `repeat` replicates (aggregate_simulations) and averages the
    outcome measures over the last `aggregate_window` cycles. From these it
    estimates:

    - the Accumulation Threshold: the smallest N from which the smoothed
      CR Size stays at or above 1, with its prediction
      (predict_accumulation_threshold);
    - the Saturation Threshold: the N at which the budget binds
      (C(t) >= 1 - budget_epsilon - c_0(g)) in half the cycles, from a
      binomial GLM over the replicates;
    - the Positive Feedback Threshold: the smallest N from which the final
      population size exceeds the initial one by more than 5%;

    each with a bootstrap confidence interval over replicates.

    Average Cost and Average Utility are reported as undefined at N where
    the CR is empty in most cycles of the window.

    Parameters
    ----------
    orig_data : dict
        Run parameters. Not changed.

    Returns
    -------
    dict
        The threshold estimates (`predicted_AT`, `empirical_AT`,
        `empirical_SatT`, `empirical_PFT`), and the outcome measures at the
        largest N (`av_cost_at_N_max`, `CR_size_at_N_max`,
        `av_utility_at_N_max`, `utility_per_community_at_N_max`,
        `cost_per_community_at_N_max`, `final_population_at_N_max`), each
        with `_ci_lower` and `_ci_upper` bounds.

    Notes
    -----
    Writes the experiment log, `per_replicate.csv` (window means for every
    replicate at every N) and the graphs against N to a new folder under
    "CR Stats vs N".
    """
    initial_data = copy.deepcopy(orig_data)
    experiment_name = "CR Stats vs N"
    initial_data = em.create_experiment_folder(initial_data, experiment_name)
    pt = em.Printer(initial_data["exp_log_path"])

    N_range = np.logspace(
        np.log10(initial_data["N_min"]),
        np.log10(initial_data["N_max"]),
        initial_data["N_steps"]
    )

    sizes = np.zeros(len(N_range))
    cost_average = np.zeros(len(N_range))
    utility_average = np.zeros(len(N_range))
    extinctions_total = np.zeros(len(N_range))
    innovations_total = np.zeros(len(N_range))
    x_rate = np.zeros(len(N_range))
    utility_per_community = np.zeros(len(N_range))
    cost_per_community = np.zeros(len(N_range))
    population_size = np.zeros(len(N_range))

    pm = copy.deepcopy(initial_data)

    # Accumulates one row per (N, replication) for bootstrap CI computation.
    per_rep_rows = []

    for i, N in enumerate(N_range):
        pt.print("N=" + str(N))

        pm = copy.deepcopy(initial_data)  # refresh variables to be same as initial parameters
        pm["N"] = N
        pm["caller"] = "CR_stats_N_sweep"

        ave_df, all_rep_dfs = aggregate_simulations(pm, CR_over_time=False)

        window_df = ave_df.iloc[-pm["aggregate_window"]:]
        sizes[i] = window_df["CR_size"].mean()
        population_size[i] = window_df["population_size"].mean()
        cost_average[i] = window_df["cost_average"].mean()
        innovations_total[i] = window_df["n_innovations"].mean()
        extinctions_total[i] = window_df["x_count"].mean()
        utility_per_community[i] = window_df["utility_per_community"].mean()
        cost_per_community[i] = window_df["cost_per_community"].mean()
        utility_average[i] = window_df["utility_average"].mean()

        # Average cost and utility describe the CVs a population holds.
        # Where the CR is empty in most cycles of the summary window
        # (below the Accumulation Threshold), the few CVs present are
        # transient innovations that never establish, so the averages
        # are reported as undefined rather than plotted.
        win_all = pd.concat([d.iloc[-pm["aggregate_window"]:] for d in all_rep_dfs])
        mostly_empty = (win_all["CR_size"] == 0).mean() > 0.5
        if mostly_empty:
            cost_average[i] = np.nan
            utility_average[i] = np.nan
        else:
            # Pooled over every non-empty cycle of every replicate in the
            # window (empty cycles are NaN and skipped). The cycle-by-cycle
            # mean in ave_df would give a cycle in which only a few
            # replicates hold CVs the same weight as one in which all do.
            cost_average[i] = win_all["cost_average"].mean()
            utility_average[i] = win_all["utility_average"].mean()

        if sizes[i] > 0:
            x_rate[i] = extinctions_total[i] / sizes[i]
        else:
            x_rate[i] = 0

        # Collect per-replication window summaries for bootstrap CI.
        agg_window = pm["aggregate_window"]
        effective_budget = 1.0 - pm.get("budget_epsilon", 1e-2)
        # The budget binds (SM 2.5) when Cost per Community is within one
        # expected CV cost of the budget: pruning removes whole CVs, so C(t)
        # stops about one CV's cost below the budget. The expected cost is
        # the mean of the cost distribution after scaling by intelligence,
        # c_0(g) = c_0 g^epsilon_c (Eq. 2.15).
        mean_cost = pm["baseline_cost_mean"] * pm["g"] ** pm["epsilon_c"]
        near_ceiling = effective_budget - mean_cost
        for rep_idx, rep_df in enumerate(all_rep_dfs):
            win = rep_df.iloc[-agg_window:]

            # Cycles in this replicate's window in which the budget binds.
            cpc_valid = win["cost_per_community"].dropna()
            n_window = int(len(cpc_valid))
            n_bound = int((cpc_valid >= near_ceiling).sum())

            per_rep_rows.append({
                "N": N,
                "rep": rep_idx,
                "CR_size": win["CR_size"].mean(),
                "cost_average": np.nan if mostly_empty else win["cost_average"].mean(),
                "utility_average": np.nan if mostly_empty else win["utility_average"].mean(),
                # Non-empty cycles in this replicate's window: the weight of
                # its cost and utility averages in the pooled mean.
                "n_nonempty": int(win["cost_average"].notna().sum()),
                "utility_per_community": win["utility_per_community"].mean(),
                "cost_per_community": win["cost_per_community"].mean(),
                "population_size": win["population_size"].mean(),
                "growth": win["population_size"].mean() / N,
                "n_bound": n_bound,
                "n_window": n_window,
            })


    # Built here (rather than only just before plotting) so it's
    # available for the Saturation Threshold detector below.
    per_rep_data = pd.DataFrame(per_rep_rows)
    # Saved alongside the log: the end-of-run values of every replicate at
    # every population size, from which the averages, confidence intervals
    # and quartile bands are computed.
    per_rep_data.to_csv(
        os.path.join(initial_data["exp_folder_path"], "per_replicate.csv"),
        index=False,
    )

    simulation_results = pd.DataFrame({
        "N": N_range,
        "cost_per_community": cost_per_community,
        "cost_average": cost_average,
        "CR_size": sizes,
        "utility_average": utility_average,
        "utility_per_community": utility_per_community,
        "population_size": population_size,
        "growth": population_size / N_range,
        "innovations_total": innovations_total,
        "extinctions_total": extinctions_total,
        "x_rate": x_rate,
    })

    pt.write_df_to_log(simulation_results, "\nCR values for different values of N\n")

    accum_threshold_predicted = ah.predict_accumulation_threshold(pm)
    accum_threshold_empirical = ah.accumulation_threshold(simulation_results)
    # Bootstrap CI for the empirical Accumulation Threshold, resampling
    # whole replicates (per per_rep_data's CR_size column) the same way
    # the Saturation Threshold's CI is computed below -- see
    # analysis_helpers.bootstrap_accumulation_threshold.
    accum_threshold_ci = ah.bootstrap_accumulation_threshold(
        per_rep_data, rng=_bootstrap_rng(pm, 0)
    )
    PF_threshold_empirical = ah.positive_feedback_threshold(simulation_results)
    # Bootstrap CI for the empirical Positive Feedback Threshold, resampling
    # whole replicates (per per_rep_data's population_size column) the same
    # way the Accumulation Threshold's CI is computed above -- see
    # analysis_helpers.bootstrap_positive_feedback_threshold.
    PF_threshold_ci = ah.bootstrap_positive_feedback_threshold(
        per_rep_data, rng=_bootstrap_rng(pm, 1)
    )

    # Empirical Saturation Threshold: population size at which the
    # budget constraint becomes systematically binding (bound in >=50%
    # of cycles), fit via a binomial GLM on per-replicate bound counts
    # rather than inferred indirectly from the cost trajectory's shape.
    sat_threshold_empirical = ah.saturation_threshold_binomial(per_rep_data)
    sat_threshold_ci = ah.bootstrap_saturation_threshold(
        per_rep_data, rng=_bootstrap_rng(pm, 2)
    )

    average_cost_at_N_max = simulation_results["cost_average"].iloc[-1]
    CR_size_at_N_max = simulation_results["CR_size"].iloc[-1]
    average_utility_at_N_max = simulation_results["utility_average"].iloc[-1]
    utility_per_community_at_N_max = simulation_results["utility_per_community"].iloc[-1]
    cost_per_community_at_N_max = simulation_results["cost_per_community"].iloc[-1]
    final_population_at_N_max = simulation_results["population_size"].iloc[-1]

    # Bootstrap CIs of the outcome measures at the largest N, over replicates.
    terminal_N = N_range[-1]
    terminal_rep_data = per_rep_data.loc[per_rep_data["N"] == terminal_N]
    # Maps each results_dict key above to the per-replicate column in
    # per_rep_data it was averaged from.
    terminal_metric_columns = {
        "av_cost_at_N_max": "cost_average",
        "CR_size_at_N_max": "CR_size",
        "av_utility_at_N_max": "utility_average",
        "utility_per_community_at_N_max": "utility_per_community",
        "cost_per_community_at_N_max": "cost_per_community",
        "final_population_at_N_max": "population_size",
    }
    terminal_ci = {
        result_key: ah.bootstrap_ci(
            terminal_rep_data[per_rep_col].to_numpy(dtype=float),
            rng=_bootstrap_rng(pm, 3 + k),
        )
        for k, (result_key, per_rep_col) in enumerate(terminal_metric_columns.items())
    }

    pt.print("predicted accum_threshold=" + str(accum_threshold_predicted))
    pt.print("accum_threshold_empirical=" + str(accum_threshold_empirical))
    pt.print(
        "accum_threshold_CI=[{}, {}]".format(
            accum_threshold_ci["ci_lower"], accum_threshold_ci["ci_upper"]
        )
    )
    pt.print("saturation_threshold_empirical=" + str(sat_threshold_empirical))
    pt.print(
        "saturation_threshold_CI=[{}, {}]".format(
            sat_threshold_ci["ci_lower"], sat_threshold_ci["ci_upper"]
        )
    )
    pt.print("positive_feedback_empirical=" + str(PF_threshold_empirical))
    pt.print(
        "positive_feedback_threshold_CI=[{}, {}]".format(
            PF_threshold_ci["ci_lower"], PF_threshold_ci["ci_upper"]
        )
    )
    pt.print("average_cost_at_N_max=" + str(average_cost_at_N_max))
    pt.print("CR_size_at_N_max=" + str(CR_size_at_N_max))
    pt.print("average_utility_at_N_max=" + str(average_utility_at_N_max))
    pt.print("utility_per_community_at_N_max=" + str(utility_per_community_at_N_max))
    pt.print("cost_per_community_at_N_max=" + str(cost_per_community_at_N_max))
    pt.print("final_population_at_N_max=" + str(final_population_at_N_max))
    for result_key, ci in terminal_ci.items():
        pt.print(
            "{}_CI=[{}, {}]".format(result_key, ci["ci_lower"], ci["ci_upper"])
        )

    results_dict = {
        "predicted_AT": accum_threshold_predicted,
        "empirical_AT": accum_threshold_empirical,
        "empirical_AT_ci_lower": accum_threshold_ci["ci_lower"],
        "empirical_AT_ci_upper": accum_threshold_ci["ci_upper"],
        "empirical_SatT": sat_threshold_empirical,
        "empirical_SatT_ci_lower": sat_threshold_ci["ci_lower"],
        "empirical_SatT_ci_upper": sat_threshold_ci["ci_upper"],
        "empirical_PFT": PF_threshold_empirical,
        "empirical_PFT_ci_lower": PF_threshold_ci["ci_lower"],
        "empirical_PFT_ci_upper": PF_threshold_ci["ci_upper"],
        "av_cost_at_N_max": average_cost_at_N_max,
        "av_cost_at_N_max_ci_lower": terminal_ci["av_cost_at_N_max"]["ci_lower"],
        "av_cost_at_N_max_ci_upper": terminal_ci["av_cost_at_N_max"]["ci_upper"],
        "CR_size_at_N_max": CR_size_at_N_max,
        "CR_size_at_N_max_ci_lower": terminal_ci["CR_size_at_N_max"]["ci_lower"],
        "CR_size_at_N_max_ci_upper": terminal_ci["CR_size_at_N_max"]["ci_upper"],
        "av_utility_at_N_max": average_utility_at_N_max,
        "av_utility_at_N_max_ci_lower": terminal_ci["av_utility_at_N_max"]["ci_lower"],
        "av_utility_at_N_max_ci_upper": terminal_ci["av_utility_at_N_max"]["ci_upper"],
        "utility_per_community_at_N_max": utility_per_community_at_N_max,
        "utility_per_community_at_N_max_ci_lower": terminal_ci["utility_per_community_at_N_max"]["ci_lower"],
        "utility_per_community_at_N_max_ci_upper": terminal_ci["utility_per_community_at_N_max"]["ci_upper"],
        "cost_per_community_at_N_max": cost_per_community_at_N_max,
        "cost_per_community_at_N_max_ci_lower": terminal_ci["cost_per_community_at_N_max"]["ci_lower"],
        "cost_per_community_at_N_max_ci_upper": terminal_ci["cost_per_community_at_N_max"]["ci_upper"],
        "final_population_at_N_max": final_population_at_N_max,
        "final_population_at_N_max_ci_lower": terminal_ci["final_population_at_N_max"]["ci_lower"],
        "final_population_at_N_max_ci_upper": terminal_ci["final_population_at_N_max"]["ci_upper"],
    }

    vz.plot_CR_stats_graphs(
        pm,
        simulation_results,
        accum_threshold_empirical,
        sat_threshold_empirical,
        PF_threshold_empirical,
        pm["exp_folder_path"],
        per_rep_data=per_rep_data,
        sat_threshold_ci=sat_threshold_ci,
        accum_threshold_ci=accum_threshold_ci,
        PF_threshold_ci=PF_threshold_ci,
    )

    em.report_end_experiment(__file__, pm)
    return results_dict

def CR_stats_eta_sweep(orig_data):

    """
    Repeat CR_stats_N_sweep for `eta_steps` values of eta, log-spaced from
    `eta_min` to `eta_max` (SM Appendix 4, sensitivity to eta).

    Fits log-log slopes of the thresholds and outcome measures against eta
    (fit_eta_scaling_relationships) and draws the graphs against eta.

    Parameters
    ----------
    orig_data : dict
        Run parameters. Not changed.

    Returns
    -------
    pandas.DataFrame
        One row per eta: eta and the dictionary returned by
        CR_stats_N_sweep.

    Raises
    ------
    ValueError
        If `eta_min` or `eta_max` is not positive, if `eta_max <= eta_min`,
        or if `eta_steps < 2`.
    """
    initial_data = copy.deepcopy(orig_data)
    experiment_name = "Eta sweep"
    initial_data = em.create_experiment_folder(initial_data, experiment_name)

    pt = em.Printer(initial_data["exp_log_path"])
    pm = copy.deepcopy(initial_data)

    eta_min = pm["eta_min"]
    eta_max = pm["eta_max"]
    eta_steps = pm["eta_steps"]

    # --- sanity checks ---
    if eta_min <= 0 or eta_max <= 0:
        raise ValueError("eta_min and eta_max must be strictly > 0 for log scale")

    if eta_max <= eta_min:
        raise ValueError("eta_max must be greater than eta_min")

    if eta_steps < 2:
        raise ValueError("eta_steps must be >= 2")

    # --- log-spaced grid ---
    eta_values = np.logspace(
        np.log10(eta_min),
        np.log10(eta_max),
        eta_steps
    )

    pt.print("Starting eta sweep")
    pt.print(f"eta_min = {eta_min}")
    pt.print(f"eta_max = {eta_max}")
    pt.print(f"eta_steps = {eta_steps}")
    pt.print("eta_values:")
    for i, eta in enumerate(eta_values):
        pt.print(f"  [{i}] {eta:.6e}")

    rows = []

    for eta in eta_values:
        pt.print("\n" + "=" * 70)
        pt.print(f"Running CR_stats for eta = {eta:.6e}")

        pm_eta = copy.deepcopy(pm)
        pm_eta["eta"] = float(eta)

        results_dict = CR_stats_N_sweep(pm_eta)

        row = {"eta": float(eta)}
        row.update(results_dict)
        rows.append(row)

        pt.print(f"Returned summary for eta = {eta:.6e}:")
        for key, value in row.items():
            pt.print(f"  {key}: {value}")

    df = pd.DataFrame(rows)
    df = df.sort_values("eta").reset_index(drop=True)

    pt.write_df_to_log(df, "\nSummary results from eta sweep\n")

    vz.plot_CR_stats_vs_eta(copy.deepcopy(pm), df)

    fit_df = ah.fit_eta_scaling_relationships(copy.deepcopy(pm),df)
    pt.write_df_to_log(fit_df, "\nEta-scaling regression results\n")
    csv_path = ah.save_eta_scaling_outputs(
        fit_df,
        pm["exp_folder_path"],
        pm["model_name"]
    )

    pt.print(f"\nSaved regression CSV to: {csv_path}")
  

    # Log exact saved CSV contents
    saved_csv = pd.read_csv(csv_path)
    pt.write_df_to_log(saved_csv, "\nSaved regression CSV contents\n")
    threshold_col = 'empirical_PFT' if pm["positive_feedback"] else 'empirical_SatT'
    pt.print(df[['eta', 'predicted_AT', 'empirical_AT', threshold_col]])
    em.report_end_experiment(__file__, pm)

    return df


    


def compute_time_series(data):
   
    """
    Run `repeat` replicates at N and draw the averaged time series.

    Parameters
    ----------
    data : dict
        Run parameters. Changed in place: the experiment folder ("CR Stats
        vs Time") and `caller` are added.

    Returns
    -------
    df : pandas.DataFrame
        Mean time series across replicates (see aggregate_simulations).
    data : dict
        The parameters, as changed.
    """
    experiment_name = "CR Stats vs Time"
    data = em.create_experiment_folder(data, experiment_name)
    pt = em.Printer(data["exp_log_path"])
    data["caller"] = "compute_time_series"
    df, _ = aggregate_simulations(data, CR_over_time=True)
    em.report_end_experiment(__file__, data)
    return df, data

def run(params, project_root):
    """
    Run every routine selected in a checked parameter set.

    Parameters
    ----------
    params : dict
        Complete parameter set, as returned by
        ``population_culture.parameters.load_parameters``.
    project_root : str or pathlib.Path
        Folder that receives the ``Simulation results/`` folder and the
        record ``parameters/last_sim_parameters.json``.

    Notes
    -----
    The routines run in this order, each on its own copy of the
    parameters: CR statistics across N, time series, and the eta sweep. The global NumPy seed is set
    from ``random_seed``; the replicates draw from their own generators
    seeded from it.
    """
    np.random.seed(params["random_seed"])
    pd.set_option('display.max_columns', None)
    params = em.prepare_simulation(copy.deepcopy(params), project_root=project_root)

    if params["compute_CR_stats"]:
        CR_stats_N_sweep(copy.deepcopy(params))
    if params["compute_time_series"]:
        compute_time_series(copy.deepcopy(params))
    if params["compute_eta_sweep"]:
        CR_stats_eta_sweep(copy.deepcopy(params))

