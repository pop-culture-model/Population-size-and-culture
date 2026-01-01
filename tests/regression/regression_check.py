"""
Regression check for the code clean-up.

Runs a small, fast set of simulations and compares their outputs with a
baseline made from the code that produced the paper's results. Any change
in the numbers means a clean-up step has changed the model's behaviour, not
just its form.

Two kinds of case are run:

- **Single runs** (``simulate_single_run``): one replicate at one population
  size, 300 cycles, fixed seed. Every column of the time series is compared.
  These cover the baseline model at several population sizes and each model
  variant used in the paper at one population size.
- **Sweeps** (``CR_stats_N_sweep`` and ``CR_stats_eta_sweep``) on a coarse
  grid: the threshold estimates, their bootstrap intervals, the terminal
  outcomes and the per-replicate table are compared. The names of the graphs
  each sweep draws are compared too, but a difference there is reported as a
  note, not a failure.

The parameters of every case are stored in the baseline itself, so the check
does not depend on the parameter files staying where they are. If a later
step renames parameters, translate them in ``translate_params`` below.

Usage
-----
Make the baseline (once) from the code that produced the paper's results::

    python3 tests/regression/regression_check.py --make-baseline

``--code DIR`` makes it from a copy of the code elsewhere, e.g. a git worktree.

Check the current code against it (after every clean-up step)::

    python3 tests/regression/regression_check.py

The check takes a few minutes. It exits with status 1 if any number differs
by more than the tolerance (``--rtol``, default 1e-9 relative).
"""

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BASELINE = HERE / "baseline"

CYCLES = 300
SEED = 3008

# (case id, parameter file, population size)
SINGLE_CASES = [
    ("pf-N3", "positive-feedback", 3),
    ("pf-N10", "positive-feedback", 10),
    ("pf-N25", "positive-feedback", 25),
    ("pf-N60", "positive-feedback", 60),
    ("pf-N150", "positive-feedback", 150),
    ("nopf-N60", "basic-model", 60),
    ("gamma-N60", "PFT-gamma", 60),
    ("high-variance-N60", "PFT-high-variance", 60),
    ("increasing-cost-N60", "PFT-increasing-cost", 60),
    ("diminishing-returns-N60", "PFT-diminishing-returns", 60),
    ("population-shocks-N60", "PFT-population-shocks", 60),
    ("variant-shocks-N60", "PFT-variant-shocks", 60),
    ("g1.3-N60", "PFT-large-increase-g", 60),
    ("phi0.9-N60", "PFT-phi-0.9", 60),
    ("psi0.1-N60", "PFT-psi-0.1", 60),
]

SWEEP_GRID = {"repeat": 4, "N_min": 1, "N_max": 100, "N_steps": 8,
              "simulation_cycles": CYCLES}
# (case id, parameter file, overrides)
SWEEP_CASES = [
    ("sweep-pf", "positive-feedback", SWEEP_GRID),
    ("sweep-nopf", "basic-model", SWEEP_GRID),
    ("sweep-eta", "thresholds-with-PFT",
     dict(SWEEP_GRID, repeat=3, N_steps=6, eta_steps=3)),
]


def translate_params(params):
    """Map baseline parameter names to the current code's names."""
    renamed = {"rho_coefficient": "rho_U", "p_catastrophe": "p_shock",
               "amp_catastrophe": "shock_depth", "utility_noise_sd": "variant_shock_sd_u",
               "cost_noise_sd": "variant_shock_sd_c",
               "optimization_errors_max": "failed_cycles_max"}
    return {renamed.get(k, k): v for k, v in params.items()}


# Outputs removed since the baseline (features the paper does not use), and
# outputs renamed since the baseline. The baseline is translated before the
# comparison; every remaining number must still match.
REMOVED_OUTPUTS = {"gini_returns", "empirical_AT_reliable", "empirical_SatT_reliable",
                   "empirical_PFT_reliable"}
REMOVED_GRAPHS = ("-gini-returns.png",)


def rename_output(name):
    return name.replace("_10000", "_at_N_max")


def translate_baseline(name, base):
    """Baseline output `base` in the current code's names, without removed outputs."""
    if isinstance(base, pd.DataFrame):
        base = base.drop(columns=[c for c in base.columns if c in REMOVED_OUTPUTS])
        return base.rename(columns=rename_output)
    if name == "graphs":
        return [g for g in base if not g.endswith(REMOVED_GRAPHS)]
    return {rename_output(k): v for k, v in base.items() if k not in REMOVED_OUTPUTS}


def load_code(code_dir):
    sys.path.insert(0, str(code_dir))
    try:  # current layout: a package
        from population_culture import model as pc
        from population_culture import experiment_management as em
    except ImportError:  # layout at tag paper-submission: a module
        import population_culture as pc
        from population_culture_utils import experiment_management as em
    return pc, em


def case_params(code_dir):
    """Parameters of every case, read from the code's own parameter files."""
    runs = code_dir / "reproduce" / "runs"
    if not runs.exists():  # layout at tag paper-submission
        runs = code_dir / "paper_runs"

    def read(name):
        with open(runs / f"{name}.json", encoding="utf-8") as f:
            return json.load(f)

    cases = {}
    for cid, name, N in SINGLE_CASES:
        p = read(name)
        p.update(N=N, simulation_cycles=CYCLES, random_seed=SEED, max_processors=1,
                 model_name=cid, description=f"regression {cid}")
        cases[cid] = {"kind": "single", "source": name, "params": p}
    for cid, name, overrides in SWEEP_CASES:
        p = read(name)
        p.update(overrides)
        p.update(max_processors=os.cpu_count() or 4, model_name=cid,
                 description=f"regression {cid}")
        cases[cid] = {"kind": "sweep", "source": name, "params": p}
    return cases


def graph_names(folder):
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*.png"))


def run_case(pc, em, cid, case, work, translate=True):
    """Run one case; return {name: DataFrame or dict} of its outputs."""
    params = copy.deepcopy(case["params"])
    if translate:  # not when making the baseline with the tagged code
        params = translate_params(params)
    root = work / cid
    root.mkdir(parents=True)
    np.random.seed(params["random_seed"])
    params = em.prepare_simulation(params, project_root=root)

    if case["kind"] == "single":
        ss = np.random.SeedSequence(params["random_seed"])
        _, ts, _, last_safe = pc.simulate_single_run(params, 0, ss)
        ts = ts.copy()
        ts["last_safe"] = last_safe
        return {"timeseries": ts}

    if params["compute_eta_sweep"]:
        df = pc.CR_stats_eta_sweep(copy.deepcopy(params))
        (folder,) = (root / "Simulation results" / "Eta sweep").iterdir()
        out = {"eta_summary": df.drop(columns=[c for c in df.columns
                                               if df[c].dtype == object])}
    else:
        res = pc.CR_stats_N_sweep(copy.deepcopy(params))
        (folder,) = (root / "Simulation results" / "CR Stats vs N").iterdir()
        out = {"results": {k: (float(v) if v is not None else None)
                           for k, v in res.items()},
               "per_replicate": pd.read_csv(folder / "per_replicate.csv")}
    out["graphs"] = graph_names(folder)
    return out


def save(cid, out):
    for name, val in out.items():
        path = BASELINE / f"{cid}.{name}"
        if isinstance(val, pd.DataFrame):
            val.to_csv(f"{path}.csv.gz", index=False, float_format="%.17g")
        else:
            with open(f"{path}.json", "w", encoding="utf-8") as f:
                json.dump(val, f, indent=1)


def compare_frames(a, b, rtol):
    """Problems found when comparing frame b (current) with a (baseline)."""
    if list(a.columns) != list(b.columns):
        return [f"columns differ: {sorted(set(a.columns) ^ set(b.columns))}"]
    if len(a) != len(b):
        return [f"{len(a)} rows in baseline, {len(b)} now"]
    problems = []
    for c in a.columns:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        bad = ~np.isclose(x, y, rtol=rtol, atol=rtol, equal_nan=True)
        if bad.any():
            i = int(np.argmax(bad))
            problems.append(f"{c}: {bad.sum()} values differ, first at row {i} "
                            f"({x[i]!r} -> {y[i]!r})")
    return problems


def compare_dicts(a, b, rtol):
    problems = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            problems.append(f"{k}: only in {'baseline' if k in a else 'current'}")
            continue
        x = np.nan if a[k] is None else a[k]
        y = np.nan if b[k] is None else b[k]
        if not np.isclose(x, y, rtol=rtol, atol=rtol, equal_nan=True):
            problems.append(f"{k}: {x!r} -> {y!r}")
    return problems


def check(cid, out, rtol):
    problems, notes = [], []
    for name, val in out.items():
        path = BASELINE / f"{cid}.{name}"
        if isinstance(val, pd.DataFrame):
            base = translate_baseline(name, pd.read_csv(f"{path}.csv.gz"))
            val = pd.read_csv(pd.io.common.StringIO(
                val.to_csv(index=False, float_format="%.17g")))
            problems += [f"{name}: {p}" for p in compare_frames(base, val, rtol)]
        else:
            with open(f"{path}.json", encoding="utf-8") as f:
                base = translate_baseline(name, json.load(f))
            if name == "graphs":
                if base != val:
                    notes.append(f"graphs: missing {sorted(set(base) - set(val))}, "
                                 f"new {sorted(set(val) - set(base))}")
            else:
                problems += [f"{name}: {p}" for p in compare_dicts(base, val, rtol)]
    return problems, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--make-baseline", action="store_true",
                    help="write the baseline instead of checking against it")
    ap.add_argument("--code", type=Path, default=REPO,
                    help="folder holding the code to run (default: this repository)")
    ap.add_argument("--only", nargs="+", help="run only these case ids")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--keep", action="store_true", help="keep the run folders")
    args = ap.parse_args()

    code_dir = args.code.resolve()
    pc, em = load_code(code_dir)

    if args.make_baseline:
        cases = case_params(code_dir)
        if BASELINE.exists():
            shutil.rmtree(BASELINE)
        BASELINE.mkdir(parents=True)
        with open(BASELINE / "cases.json", "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=1, sort_keys=True)
    else:
        with open(BASELINE / "cases.json", encoding="utf-8") as f:
            cases = json.load(f)

    ids = args.only or list(cases)
    work = Path(tempfile.mkdtemp(prefix="pc-regression-"))
    failed = []
    try:
        for cid in ids:
            t0 = time.time()
            out = run_case(pc, em, cid, cases[cid], work,
                           translate=not args.make_baseline)
            if args.make_baseline:
                save(cid, out)
                print(f"[saved] {cid} ({time.time() - t0:.0f} s)", flush=True)
                continue
            problems, notes = check(cid, out, args.rtol)
            status = "FAIL" if problems else "ok"
            print(f"[{status}] {cid} ({time.time() - t0:.0f} s)", flush=True)
            for p in problems[:10]:
                print(f"    {p}")
            for n in notes:
                print(f"    note: {n}")
            if problems:
                failed.append(cid)
    finally:
        if args.keep:
            print(f"Run folders kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    if args.make_baseline:
        with open(BASELINE / "made_from.txt", "w", encoding="utf-8") as f:
            where = "this repository" if Path(code_dir).resolve() == REPO.resolve() else Path(code_dir).name
            f.write(f"code: {where}\n{time.strftime('%Y-%m-%d %H:%M')}\n")
        print(f"Baseline written to {BASELINE}")
        return 0
    if failed:
        print(f"\n{len(failed)} of {len(ids)} cases differ from the baseline: "
              + ", ".join(failed))
        return 1
    print(f"\nAll {len(ids)} cases match the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
