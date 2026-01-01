"""
Run the population and culture model with your own parameters.

Usage
-----
    python3 run_simulation.py                                  # paper defaults
    python3 run_simulation.py --params parameters/examples/quick_sweep.json
    python3 run_simulation.py --params my_run.json --out my_results --processors 4
    python3 run_simulation.py --set eta=0.01 --set repeat=10   # change single settings
    python3 run_simulation.py --params my_run.json --check     # check the file only

A parameter file is a JSON object. It need only list the settings that differ
from ``parameters/default_parameters.json`` (the Basic Model of the paper);
every other setting is taken from there. ``docs/parameters_reference.md``
describes each setting. The file is checked before anything runs.

Results go to ``<out>/Simulation results/<routine>/<model_name> <date time>/``:
the log (``experiment_log.log``), the complete parameters used
(``parameters.json``), the graphs and a copy of the model code. The same
parameters are also written to ``<out>/parameters/last_sim_parameters.json``.
A run's ``parameters.json`` can be passed back with ``--params`` to repeat it.

The number of processes changes only the speed: every replicate draws its
random numbers from its own generator, seeded from ``random_seed``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # draw graphs to files, never to a window

from population_culture.parameters import ROUTINES, ParameterError, load_parameters


def parse_setting(text):
    """KEY=VALUE, with VALUE read as JSON (so 0.01, true, "gamma")."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    key, value = text.split("=", 1)
    try:
        return key.strip(), json.loads(value)
    except json.JSONDecodeError:
        return key.strip(), value  # plain text, e.g. --set cost_distribution=gamma


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, metavar="FILE",
                        help="parameter file (default: the paper's Basic Model)")
    parser.add_argument("--out", type=Path, default=Path.cwd(), metavar="DIR",
                        help="folder for the results (default: the current folder)")
    parser.add_argument("--processors", type=int, metavar="N",
                        help="processes used for replicates (default: max_processors "
                             "in the file); does not change the results")
    parser.add_argument("--set", type=parse_setting, action="append", default=[],
                        metavar="KEY=VALUE", help="override one setting; may be repeated")
    parser.add_argument("--check", action="store_true",
                        help="check the parameters and stop without running")
    args = parser.parse_args(argv)

    overrides = dict(args.set)
    if args.processors is not None:
        overrides["max_processors"] = args.processors
    try:
        params = load_parameters(args.params, overrides)
    except (ParameterError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2

    routines = [k for k in ROUTINES if params[k]]
    print(f"Parameters OK ({args.params or 'defaults'}); routines: {', '.join(routines)}")
    if args.check:
        return 0

    from population_culture.model import run  # slow import, only when running
    run(params, args.out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
