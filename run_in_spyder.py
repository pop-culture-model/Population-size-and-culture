"""
Run the model from Spyder (or any IDE) with the parameters open in a tab.

How to use
----------
1. Open this script and ``parameters/parameters.json`` in Spyder, and any of
   the model files you want to read or change (``population_culture/*.py``).
   If ``parameters/parameters.json`` does not exist yet, run this script once:
   it creates the file as a copy of ``parameters/default_parameters.json``
   (the Basic Model of the paper) and stops.
2. Edit the parameters in their tab and save the file.
3. Run this script (F5). It

   - checks the parameters (misspelt names, wrong types, values out of
     range) and stops with a list of every problem it finds;
   - lists the settings that differ from the default parameters;
   - lists the settings that differ from the last run
     (``parameters/last_sim_parameters.json``);
   - if either list is not empty, asks "Proceed with simulation? [y/n]" in
     the console before running.

Results go to ``Simulation results/`` in this folder, as with
``run_simulation.py``, and the parameters of the run are saved as
``parameters/last_sim_parameters.json`` for the next comparison.

The settings below choose the file, the output folder and whether to ask
before running. ``run_simulation.py`` does the same job from the command line
without asking.
"""

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from population_culture.parameters import (  # noqa: E402
    DEFAULTS_PATH, IGNORED_KEYS, OPTIONAL, ROUTINES, ParameterError, check_parameters,
    read_json, rename_old_keys, report_retired)

# ---- Settings --------------------------------------------------------------
PARAMS_FILE = REPO / "parameters" / "parameters.json"   # the file you edit
LAST_RUN_FILE = REPO / "parameters" / "last_sim_parameters.json"
OUT = REPO                       # results go to OUT / "Simulation results"
ASK_BEFORE_RUNNING = True        # False: report the differences and run anyway
# ----------------------------------------------------------------------------


def model_settings(params):
    """The settings that define a run, without the ones the code adds while running."""
    return {k: v for k, v in params.items() if k not in IGNORED_KEYS}


def differences(reference, current):
    """Rows (setting, reference value, current value) for every setting that differs."""
    rows = []
    for key in sorted(set(reference) | set(current), key=str.lower):
        missing = "(not set)"
        old = reference.get(key, OPTIONAL.get(key, missing))
        new = current.get(key, OPTIONAL.get(key, missing))
        if old != new:
            rows.append((key, old, new))
    return rows


def show_differences(label, path, rows, current_label="parameters.json"):
    if not rows:
        print(f"\nSame parameters as the {label} ({path.name}).")
        return
    print(f"\n!!! {len(rows)} setting(s) differ from the {label} ({path.name}) !!!")
    width = max(len(r[0]) for r in rows)
    print(f"  {'setting':<{width}}  {label:>20}  {current_label:>20}")
    for key, old, new in rows:
        print(f"  {key:<{width}}  {json.dumps(old):>20}  {json.dumps(new):>20}")


def ask(question):
    while True:
        answer = input(f"{question} [y/n]\n").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
        print("Please enter 'y' or 'n' only.")


def main():
    if not PARAMS_FILE.exists():
        shutil.copyfile(DEFAULTS_PATH, PARAMS_FILE)
        print(f"Created {PARAMS_FILE}\nas a copy of the default parameters. "
              "Open it, edit it and run this script again.")
        return

    print(f"Parameters: {PARAMS_FILE}")
    try:
        defaults = model_settings(read_json(DEFAULTS_PATH))
        given = rename_old_keys(read_json(PARAMS_FILE), PARAMS_FILE.name)
        report_retired(given, PARAMS_FILE.name)
        given = model_settings(given)
        params = {**defaults, **given}   # settings left out are taken from the defaults
        check_parameters(params, str(PARAMS_FILE))
    except ParameterError as e:
        print(f"\n{e}\n\nNothing was run.")
        return

    routines = [k for k in ROUTINES if params[k]]
    print(f"Parameters OK; routines: {', '.join(routines)}")

    need_answer = False
    rows = differences(defaults, params)
    show_differences("default parameters", DEFAULTS_PATH, rows)
    need_answer |= bool(rows)

    if LAST_RUN_FILE.exists():
        try:
            last = model_settings(rename_old_keys(read_json(LAST_RUN_FILE)))
        except ParameterError as e:
            print(f"\nCould not read the last run's parameters:\n{e}")
        else:
            rows = differences(last, params)
            show_differences("last run", LAST_RUN_FILE, rows)
            need_answer |= bool(rows)
    else:
        print(f"\nNo record of a last run yet ({LAST_RUN_FILE.name}).")

    if need_answer and ASK_BEFORE_RUNNING and not ask("\nProceed with simulation?"):
        print("Aborting simulation.")
        return

    from population_culture.model import run  # slow import, only when running
    run(params, OUT)


if __name__ == "__main__":
    main()
