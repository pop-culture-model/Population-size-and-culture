"""
The 15000-cycle run with positive feedback, and everything the paper reads from it.

Parameters and seeds are those of ``reproduce/runs/PFT-15000.json``: the
``positive-feedback`` run with a time horizon of 15000 cycles. The replicates
are too slow to run inside the normal N sweep, so they run once, in parallel,
and every output column of each replicate is saved to a folder of parts
(``ts_<N>_<replicate>.csv.gz``). Everything else is computed from the saved
parts:

- SM Figure 5.25 and the thresholds at 6000, 12000 and 15000 cycles (SM
  Appendix 4, time horizon, and Table 4), by replaying the saved replicates,
  cut at each horizon, through ``CR_stats_N_sweep``, so the thresholds,
  bands and graphs come from exactly the same code as every other run;
- Figure 5 of the main text (CR Size over time);
- Table 3 of the SM (approach to equilibrium).

Simulating the replicates takes many hours (about a day on an 8-core
machine). The run is resumable: finished replicates are kept and skipped.
"""
import concurrent.futures
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

PARAMS_FILE = REPO / "reproduce" / "runs" / "PFT-15000.json"
HORIZONS = (6000, 12000, 15000)
# Initial population sizes shown in Figure 5 and listed in SM Table 3
# (rounded to one decimal, as printed).
FIGURE5_N = (5.5, 9.8, 11.9, 14.4, 17.4, 21.0, 30.8, 45.1)
TABLE3_N = (5.5, 6.7, 8.1, 9.8, 11.9, 14.4, 17.4, 21.0, 25.5, 30.8, 37.2, 45.1, 250.0)


def load_params(quick=False):
    """
    Parameters of the long run: 30 replicates as in the paper or, with `quick`,
    4 replicates, 12 population sizes and 1500 cycles.
    """
    with open(PARAMS_FILE, encoding="utf-8") as f:
        params = json.load(f)
    params.update(repeat=4, N_steps=12, simulation_cycles=1500) if quick else params.update(repeat=30)
    return params


def grid(params):
    return np.logspace(np.log10(params["N_min"]), np.log10(params["N_max"]), params["N_steps"])


def _part(parts, N, rep):
    return Path(parts) / f"ts_{N:.6f}_{rep}.csv.gz"


def _one_replicate(args):
    params, rep, seed, path = args
    from population_culture import model as pc
    N0 = params["N"]
    _, ts, _, last_safe = pc.simulate_single_run(params, rep, seed)
    ts = ts.iloc[:last_safe + 1].assign(cycle=lambda d: d.index, N=N0, replicate=rep,
                                        last_safe=last_safe)
    tmp = path.with_suffix(".tmp")
    ts.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)   # a part exists only once it is complete
    return N0, rep


def simulate(params, parts, workers):
    """Run every replicate not yet saved in `parts`."""
    os.makedirs(parts, exist_ok=True)
    seeds = np.random.SeedSequence(params["random_seed"]).spawn(params["repeat"])
    jobs = []
    for N in reversed(grid(params)):   # largest N first: slowest jobs start early
        for rep in range(params["repeat"]):
            path = _part(parts, N, rep)
            if not path.exists():
                pm = copy.deepcopy(params)
                pm["N"] = N
                jobs.append((pm, rep, seeds[rep], path))
    print(f"Long run: {len(jobs)} replicates to simulate", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_one_replicate, j) for j in jobs]
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            N, rep = f.result()
            print(f"    {n}/{len(jobs)} done (N={N:.2f}, replicate {rep})", flush=True)


def sweep_at_horizon(params, parts, run_dir, horizon):
    """
    Replay the saved replicates, cut at `horizon` cycles, through CR_stats_N_sweep.

    Returns the folder of the sweep's output (log, per_replicate.csv, graphs).
    """
    from population_culture import model as pc
    from population_culture import experiment_management as em

    def saved_run(pm, task_id, seed_sequence):
        ts = pd.read_csv(_part(parts, pm["N"], task_id))
        last_safe = min(int(ts["last_safe"].iloc[0]), horizon - 1)
        ts = ts.drop(columns=["cycle", "N", "replicate", "last_safe"])
        return task_id, ts.iloc[:horizon].reset_index(drop=True), "", last_safe

    pm = copy.deepcopy(params)
    pm.update(simulation_cycles=horizon, model_name=f"PFT-{horizon}",
              description=f"PFT-{horizon} (saved 15000-cycle replicates, cut at {horizon} cycles)")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pm = em.prepare_simulation(pm, project_root=run_dir)
    # Replace simulation by the saved replicates; threads, so the patch is seen.
    original = (pc.simulate_single_run, pc.concurrent.futures.ProcessPoolExecutor)
    pc.simulate_single_run = saved_run
    pc.concurrent.futures.ProcessPoolExecutor = concurrent.futures.ThreadPoolExecutor
    try:
        pc.CR_stats_N_sweep(pm)
    finally:
        pc.simulate_single_run, pc.concurrent.futures.ProcessPoolExecutor = original
    (folder,) = [p for p in (run_dir / "Simulation results" / "CR Stats vs N").iterdir()
                 if p.is_dir()]
    return folder


def load_series(parts, Ns, column):
    """{N: replicates x cycles array of `column`} for the grid sizes nearest to Ns."""
    # Replicates in numerical order (0, 1, 2, ...): the bootstrap bands of
    # Figure 5 depend on the order.
    files = sorted(Path(parts).glob("ts_*.csv.gz"),
                   key=lambda f: (float(f.name.split("_")[1]),
                                  int(f.name.split("_")[2].split(".")[0])))
    sizes = sorted({float(f.name.split("_")[1]) for f in files})
    out = {}
    for target in Ns:
        N = min(sizes, key=lambda s: abs(s - target))
        reps = [pd.read_csv(f)[column].to_numpy(float) for f in files
                if float(f.name.split("_")[1]) == N]
        T = max(len(r) for r in reps)
        X = np.full((len(reps), T), np.nan)
        for i, r in enumerate(reps):
            X[i, :len(r)] = r
        out[N] = X
    return out


def figure5(parts, out_png, vline=750):
    """Figure 5 of the main text: mean CR Size over time at eight initial sizes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = load_series(parts, FIGURE5_N, "CR_size")
    Ns = sorted(series)
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.13, top=0.96)
    T = 0
    for i, N in enumerate(reversed(Ns)):
        c = cmap(0.05 + 0.75 * i / (len(Ns) - 1))
        X = series[N]
        T = max(T, X.shape[1])
        m = np.nanmean(X, axis=0)
        cyc = np.arange(X.shape[1])
        # Bootstrap of the mean, as in the N-sweep figures: 2000 resamples of
        # whole replicates, seed 42; bands are the IQR and the 95% interval.
        rng = np.random.default_rng(42)
        R = X.shape[0]
        W = np.stack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(2000)]) / R
        B = W @ np.nan_to_num(X)
        lo, q25, q75, hi = np.percentile(B, [2.5, 25, 75, 97.5], axis=0)
        ax.plot(cyc, m, color=c, lw=1, label=f"N = {N:.1f}")
        ax.fill_between(cyc, lo, hi, color=c, alpha=0.15, lw=0)
        ax.fill_between(cyc, q25, q75, color=c, alpha=0.35, lw=0)
    if vline:
        ax.axvline(vline, color="grey", ls=":", lw=1)
    ax.set_xlim(0, T)
    ax.set_ylim(0, None)
    ax.set_xlabel("Time")
    ax.set_ylabel("CR Size")
    ax.grid(True, ls="--", lw=0.5, alpha=0.7)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.13), frameon=True, framealpha=0.9,
              edgecolor="none", ncol=2, fontsize=9)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def table3(parts, accumulation_threshold=None, window=50, final_window=500, smooth=250,
           share=0.9):
    """
    SM Table 3: approach to equilibrium at selected initial population sizes.

    For each size: the cycle at which the replicate-mean CR Size, smoothed over
    `smooth` cycles (centred), first reaches `share` of its final value (the mean over the
    last `final_window` cycles); and CR Size, Cost per Community, Utility per
    Community and population size, averaged over the last `window` cycles.
    The time is left out (None) below `accumulation_threshold`, where the CR
    is essentially empty.
    """
    cols = ("CR_size", "cost_per_community", "utility_per_community", "population_size")
    data = {c: load_series(parts, TABLE3_N, c) for c in cols}
    rows = []
    for N in sorted(data["CR_size"]):
        mean = {c: np.nanmean(data[c][N], axis=0) for c in cols}
        cr = mean["CR_size"]
        final = cr[-final_window:].mean()
        smoothed = pd.Series(cr).rolling(smooth, min_periods=1, center=True).mean().to_numpy()
        reached = np.flatnonzero(smoothed >= share * final)
        if accumulation_threshold is not None and N < accumulation_threshold:
            reached = []
        rows.append({
            "N": round(N, 1),
            "cycles_to_90pct": int(reached[0]) if len(reached) else None,
            **{c: mean[c][-window:].mean() for c in cols},
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(__doc__)
