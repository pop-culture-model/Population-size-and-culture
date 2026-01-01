"""
Recreate every simulation graph in the paper.

Each graph in the paper comes from one of the runs listed in
``reproduce/runs/manifest.json``; the parameters of each run are in
``reproduce/runs/<run id>.json``. This script runs the simulations and
collects the graphs under the file names the paper uses. It also draws
Figure 3 of the main text (from two of the runs) and the Figure 4
schematic. Figures 1 and 2 and SM Figure 3.1 are diagrams, not simulation
output, and are not produced here.

Every random number is drawn from generators seeded by the parameter
files, so a run with the same settings reproduces the same graphs and
numbers.

Usage
-----
    python3 reproduce_paper.py                  # everything, 30 replicates
    python3 reproduce_paper.py --quick          # fast check of the whole pipeline
    python3 reproduce_paper.py --list           # list the runs and stop
    python3 reproduce_paper.py --only basic-model positive-feedback

Results go to ``paper_reproduction/`` (``--out`` to change it):

    figures/            the graphs, named as in the paper
    runs/<run id>/      each run's full output (logs, parameters, all graphs)

The full reproduction takes a long time (of the order of a day or two on an
8-core machine). Runs are independent and finished runs are skipped, so the
script can be stopped and restarted without losing completed work. A run
interrupted part-way is started again from the beginning.

``--quick`` uses 4 replicates, 12 population sizes per sweep and 4 values
of eta per eta sweep. Its graphs are noisier and coarser than the paper's
but show that every step works; it takes roughly an hour and a half on an
8-core machine. Quick and full results are kept in separate folders.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # draw to files, never to a window

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS_DIR = HERE / "runs"
sys.path.insert(0, str(REPO))

FULL = {"repeat": 30}
QUICK = {"repeat": 4, "N_steps": 12, "eta_steps": 4}

# Figure 3 of the main text compares these two runs (g = 1.0 and g = 1.3).
G_HEADLINE_RUNS = ("positive-feedback", "PFT-large-increase-g")
# SM Table 5 compares these two runs (same seeds, with and without feedback).
TABLE5_RUNS = ("positive-feedback", "basic-model")
# Rows of SM Table 4 (thresholds with positive feedback): (label, run).
# "long run" rows come from the 15000-cycle run.
TABLE4_ROWS = [
    ("Basic Model", "positive-feedback"),
    ("phi=0.1", "PFT-phi-0.1"), ("phi=0.5", "PFT-phi-0.5"), ("phi=0.7", "PFT-phi-0.7"),
    ("phi=0.9", "PFT-phi-0.9"), ("phi=1.3", "PFT-phi-1.3"),
    ("psi=0.1", "PFT-psi-0.1"), ("psi=0.3", "PFT-psi-0.3"), ("psi=0.5", "PFT-psi-0.5"),
    ("psi=0.9", "PFT-psi-0.9"), ("psi=1.3", "PFT-psi-1.3"),
    ("Gamma distributions", "PFT-gamma"), ("Doubled standard deviation", "PFT-high-variance"),
    ("Increasing marginal cost", "PFT-increasing-cost"),
    ("Diminishing marginal utility", "PFT-diminishing-returns"),
    ("250 cycles", "PFT-250"), ("500 cycles", "PFT-500"), ("750 cycles", "positive-feedback"),
    ("1500 cycles", "PFT-1500"), ("3000 cycles", "PFT-3000"),
    ("6000 cycles", "long run 6000"), ("12000 cycles", "long run 12000"),
    ("15000 cycles", "long run 15000"),
    ("Population shocks", "PFT-population-shocks"),
    ("Variant shocks, sigma_s=0.1", "PFT-variant-shocks-sd0.1"),
    ("Variant shocks, sigma_s=0.25", "PFT-variant-shocks-sd0.25"),
    ("Variant shocks, sigma_s=0.5", "PFT-variant-shocks"),
]
# Graphs of the long run's last horizon, and the names the paper gives them.
LONG_RUN_GRAPHS = ("CR-size", "average-cost", "average-utility", "cost-per-community",
                   "utility-per-community", "final-population")


def load_manifest():
    with open(RUNS_DIR / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def run_settings(entry, quick, processors):
    """Parameters for one run, with the replicate count and grid applied."""
    with open(RUNS_DIR / entry["parameters"], encoding="utf-8") as f:
        params = json.load(f)
    params.update(QUICK if quick else FULL)
    params["max_processors"] = processors
    from population_culture.parameters import check_parameters
    check_parameters(params, str(RUNS_DIR / entry["parameters"]))
    return params


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_one(entry, params, run_dir):
    """
    Run one simulation and return the folder holding its log and graphs.

    The run's own folder stands in for the project root, so everything it
    writes (results, the parameter snapshot) stays inside it.
    """
    from population_culture import model as pc
    from population_culture import experiment_management as em

    if run_dir.exists():
        shutil.rmtree(run_dir)  # left over from an interrupted run
    run_dir.mkdir(parents=True)

    np.random.seed(params["random_seed"])
    pd.set_option("display.max_columns", None)
    params = em.prepare_simulation(copy.deepcopy(params), project_root=run_dir)

    if params["compute_eta_sweep"]:
        pc.CR_stats_eta_sweep(copy.deepcopy(params))
        experiment = "Eta sweep"
    else:
        pc.CR_stats_N_sweep(copy.deepcopy(params))
        experiment = "CR Stats vs N"

    (exp_folder,) = [p for p in (run_dir / "Simulation results" / experiment).iterdir()
                     if p.is_dir()]
    return exp_folder


def collect_figures(entry, exp_folder, figures_dir):
    for paper_name, produced in entry["figures"].items():
        shutil.copy2(exp_folder / "graphs" / produced, figures_dir / paper_name)


def make_extra_figures(done, figures_dir):
    """Figure 3 (from two runs' outputs) and the Figure 4 schematic."""
    import runpy
    sys.path.insert(0, str(HERE / "figures"))
    if all(r in done for r in G_HEADLINE_RUNS):
        import g_headline
        g1, g13 = (Path(done[r]["folder"]) for r in G_HEADLINE_RUNS)
        g_headline.make(str(g1), str(g13), str(figures_dir / "g-headline"))
        for png in (figures_dir / "g-headline").glob("g-headline-*.png"):
            shutil.move(str(png), figures_dir / png.name)
        shutil.rmtree(figures_dir / "g-headline")
    else:
        print("Figure 3 skipped: it needs runs " + ", ".join(G_HEADLINE_RUNS))
    argv = sys.argv
    try:
        sys.argv = ["mechanisms_figure.py", str(figures_dir)]
        runpy.run_path(str(HERE / "figures" / "mechanisms_figure.py"), run_name="__main__")
    finally:
        sys.argv = argv


def log_value(log_path, key):
    """Value of a `key=value` line in an experiment log."""
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k == key:
            return float(v)
    return None


def long_run_stage(args, out, figures_dir):
    """
    The 15000-cycle run: simulate (or reuse saved) replicates, then the sweeps
    at each horizon, SM Figure 5.25, Figure 5 and SM Table 3.

    Returns {"long run <T>": {"folder": ...}} for the tables.
    """
    sys.path.insert(0, str(HERE / "long_run"))
    import long_run as lr

    params = lr.load_params(args.quick)
    root = out / "long_run"
    parts = Path(args.long_parts).resolve() if args.long_parts else root / "parts"
    if not args.long_parts:
        lr.simulate(params, parts, args.processors)
    horizons = (500, 1000, 1500) if args.quick else lr.HORIZONS
    done = {}
    for T in horizons:
        run_dir = root / f"sweep-{T}"
        marker = run_dir / "DONE.json"
        if marker.exists():
            with open(marker, encoding="utf-8") as f:
                info = json.load(f)
        else:
            if run_dir.exists():
                shutil.rmtree(run_dir)
            info = {"folder": str(lr.sweep_at_horizon(params, parts, run_dir, T)),
                    "parts": str(parts)}
            with open(marker, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
        done[f"long run {T}"] = info
    # With --quick the last horizon is 1500 cycles; the graphs keep the paper's names.
    last = Path(done[f"long run {horizons[-1]}"]["folder"])
    for g in LONG_RUN_GRAPHS:
        shutil.copy2(last / "graphs" / f"PFT-{horizons[-1]}-{g}.png",
                     figures_dir / f"PFT-15000-{g}.png")
    lr.figure5(parts, figures_dir / "basic-model-15000-CR-size-over-time.png")
    tables_dir = out / "tables"
    tables_dir.mkdir(exist_ok=True)
    at = log_value(last / "experiment_log.log", "accum_threshold_empirical")
    lr.table3(parts, at).to_csv(tables_dir / "table3_convergence.csv", index=False)
    if args.quick:   # the quick horizons stand in for 6000, 12000 and 15000
        done = {f"long run {T}": done[f"long run {q}"]
                for T, q in zip(lr.HORIZONS, horizons)}
    return done


def make_tables(done, out):
    """SM Table 4 (thresholds), Table 5 (with vs without feedback) and the SM 3.5 numbers, as CSV."""
    sys.path.insert(0, str(HERE / "tables"))
    import intelligence
    import tables

    def files(rid):
        folder = Path(done[rid]["folder"])
        log = (folder / "experiment_log.log").read_text(encoding="utf-8")
        return folder, log

    tables_dir = out / "tables"
    tables_dir.mkdir(exist_ok=True)
    rows = []
    for label, rid in TABLE4_ROWS:
        if rid not in done:
            continue
        thr = tables.thresholds(files(rid)[1])
        row = {"variant": label, "run": rid}
        for name, (est, ci) in thr.items():
            row[name] = est
            row[f"{name}_ci_lower"], row[f"{name}_ci_upper"] = ci if ci else (None, None)
        rows.append(row)
    pd.DataFrame(rows).to_csv(tables_dir / "table4_thresholds.csv", index=False)
    params = json.loads(intelligence.DEFAULT_PARAMS.read_text())
    pd.Series(intelligence.intelligence_numbers(params), name="value").rename_axis(
        "quantity").to_csv(tables_dir / "sm35_intelligence.csv")
    if all(r in done for r in TABLE5_RUNS):
        with_pf, without_pf = (pd.read_csv(files(r)[0] / "per_replicate.csv") for r in TABLE5_RUNS)
        tables.table5(with_pf, without_pf).to_csv(tables_dir / "table5_feedback.csv", index=False)
    else:
        print("Table 5 skipped: it needs runs " + ", ".join(TABLE5_RUNS))
    print(f"Tables are in {tables_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="4 replicates on a coarser grid, to check the pipeline")
    parser.add_argument("--only", nargs="+", metavar="RUN",
                        help="run only these runs (ids as shown by --list)")
    parser.add_argument("--list", action="store_true",
                        help="list the runs and the graphs each produces, then stop")
    parser.add_argument("--out", default=str(REPO / "paper_reproduction"),
                        help="output folder (default: paper_reproduction/)")
    parser.add_argument("--skip-long-run", action="store_true",
                        help="leave out the 15000-cycle run (Figure 5, SM Figure 5.25,"
                             " SM Table 3 and the 6000-15000 cycle thresholds)")
    parser.add_argument("--long-parts", metavar="DIR",
                        help="use the saved replicates of the 15000-cycle run in DIR"
                             " instead of simulating them")
    parser.add_argument("--processors", type=int, default=os.cpu_count(),
                        help="processes used for replicates (default: all cores);"
                             " does not change the results")
    args = parser.parse_args()

    manifest = load_manifest()

    if args.list:
        for entry in manifest:
            where = "main text + SM" if entry["in_main_text"] else "SM"
            print(f"{entry['id']:28s} {entry['kind']:9s} {where:15s}"
                  f" {len(entry['figures'])} graphs")
        return

    ids = [e["id"] for e in manifest]
    if args.only:
        unknown = sorted(set(args.only) - set(ids))
        if unknown:
            parser.error(f"unknown run(s): {', '.join(unknown)}; see --list")
        manifest = [e for e in manifest if e["id"] in args.only]

    out = Path(args.out).resolve() / ("quick" if args.quick else "full")
    runs_root = out / "runs"
    figures_dir = out / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    done = {}
    for i, entry in enumerate(manifest, 1):
        rid = entry["id"]
        params = run_settings(entry, args.quick, args.processors)
        run_dir = runs_root / rid
        marker = run_dir / "DONE.json"
        settings = {k: params[k] for k in ("repeat", "N_steps", "eta_steps")}

        if marker.exists():
            with open(marker, encoding="utf-8") as f:
                info = json.load(f)
            if info["settings"] == settings:
                print(f"[{i}/{len(manifest)}] {rid}: already done, skipping")
                done[rid] = info
                collect_figures(entry, Path(info["folder"]), figures_dir)
                continue

        print(f"[{i}/{len(manifest)}] {rid}: running ({entry['kind']},"
              f" {params['repeat']} replicates)", flush=True)
        start = time.time()
        exp_folder = run_one(entry, params, run_dir)
        collect_figures(entry, exp_folder, figures_dir)
        info = {"folder": str(exp_folder), "settings": settings,
                "minutes": round((time.time() - start) / 60, 1),
                "code_commit": commit}
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        done[rid] = info
        print(f"    finished in {info['minutes']} min", flush=True)

    make_extra_figures(done, figures_dir)
    if not (args.skip_long_run or args.only):
        done.update(long_run_stage(args, out, figures_dir))
    make_tables(done, out)

    print(f"\nGraphs are in {figures_dir}")


if __name__ == "__main__":
    main()
