"""
Loading and checking parameter files.

A parameter file is a JSON object. It may list every setting, or only the
settings that differ from ``parameters/default_parameters.json``: missing
settings are taken from the defaults. Every setting is checked before a run
starts, so that a misspelt name, a value of the wrong type or a value out of
range stops the run with a clear message instead of failing later.

``docs/parameters_reference.md`` describes each setting.
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any

DEFAULTS_PATH = Path(__file__).resolve().parent.parent / "parameters" / "default_parameters.json"

# Settings the model reads with a built-in default, so they may be left out
# of every file, including the default file.
OPTIONAL = {
    "budget_epsilon": 1e-2,
    "variant_shock_sd_c": 0.0,
    "p_epsilon": 1e-8,
    "graph_ylim": {},
}

# Keys the code adds while it runs. They appear in the parameter records
# written by earlier runs and are ignored when such a record is loaded.
RUNTIME_KEYS = {"exp_datetime", "sim_datetime", "sim_name", "caller", "N0", "next_ID",
                "code_files", "project_root", "folder_path", "exp_folder_path",
                "exp_log_path", "code_folder_path", "parameters_path"}

# Settings of earlier versions of the code, since removed. They appear in the
# parameter records of earlier runs and are ignored when such a record is loaded.
RETIRED_KEYS = {"beta", "beta_min", "beta_steps", "compute_extinction_N",
                "compute_extinction_beta", "CR_size_initial",
                "noise_in_perception_only", "p_extinct_scan_max_steps",
                "p_extinct_scan_repeats"}
IGNORED_KEYS = RUNTIME_KEYS | RETIRED_KEYS

# Settings renamed since earlier versions: old name -> current name. Files
# that use an old name still work; the setting is read under its new name.
RENAMED_KEYS = {
    "rho_coefficient": "rho_U",
    "p_catastrophe": "p_shock",
    "amp_catastrophe": "shock_depth",
    "utility_noise_sd": "variant_shock_sd_u",
    "cost_noise_sd": "variant_shock_sd_c",
    "optimization_errors_max": "failed_cycles_max",
}

CHOICES = {
    "cost_distribution": ("log_normal", "gamma"),
    "U_distribution": ("log_normal", "gamma"),
    "cost_method": ("constant", "increasing marginal cost"),
    "U_method": ("constant", "diminishing returns"),
}

BOOLEANS = {
    "compute_CR_stats", "compute_eta_sweep", "compute_time_series",
    "debug_mode", "plot_time_graphs", "positive_feedback",
    "print_CR_content",
}

STRINGS = {"description", "model_name"}

# Whole numbers, with their smallest allowed value.
INTEGERS = {
    "aggregate_window": 1,
    "eta_steps": 1, "max_processors": 1, "N_steps": 1,
    "failed_cycles_max": 0, "random_seed": 0, "repeat": 1,
    "simulation_cycles": 1,
}

# Real numbers, with their allowed range: (lowest, highest, lowest allowed?).
# None means no bound on that side.
POSITIVE = (0, None, False)
NON_NEGATIVE = (0, None, True)
PROBABILITY = (0, 1, True)
REALS = {
    "N": POSITIVE, "N_min": POSITIVE, "N_max": POSITIVE, "K": POSITIVE,
    "eta": POSITIVE, "eta_min": POSITIVE, "eta_max": POSITIVE,
    "beta_max": (0, 1, False),
    "baseline_cost_mean": POSITIVE, "baseline_cost_sd": POSITIVE,
    "baseline_cost_min": NON_NEGATIVE,
    "baseline_utility_mean": POSITIVE, "baseline_utility_sd": POSITIVE,
    "cost_alpha": POSITIVE, "U_alpha": POSITIVE,
    "g": POSITIVE, "kappa": POSITIVE, "U_subsistence": NON_NEGATIVE,
    "rho_0": NON_NEGATIVE, "rho_U": NON_NEGATIVE,
    "p_shock": PROBABILITY, "shock_depth": PROBABILITY,
    "variant_shock_sd_u": NON_NEGATIVE, "variant_shock_sd_c": NON_NEGATIVE,
    "budget_epsilon": (0, 1, False), "p_epsilon": POSITIVE,
    # Exponents: any real number.
    "phi": (None, None, True), "psi": (None, None, True),
    "epsilon_c": (None, None, True), "epsilon_eta": (None, None, True),
    "epsilon_u": (None, None, True),
}

ROUTINES = ("compute_CR_stats", "compute_time_series", "compute_eta_sweep")


class ParameterError(ValueError):
    """Raised when a parameter file cannot be used; lists every problem found."""

    def __init__(self, source: str, problems: list[str]):
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"Problems in {source}:\n{lines}")


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object, pointing to the line of any syntax error."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        line = text.splitlines()[e.lineno - 1] if e.lineno <= len(text.splitlines()) else ""
        raise ParameterError(str(path), [
            f"not valid JSON at line {e.lineno}, column {e.colno}: {e.msg}\n"
            f"      {line}\n      {' ' * (e.colno - 1)}^"]) from None
    if not isinstance(data, dict):
        raise ParameterError(str(path), ["the file must hold one JSON object {...}"])
    return data


def known_keys() -> set[str]:
    return BOOLEANS | STRINGS | set(INTEGERS) | set(REALS) | set(CHOICES) | {"graph_ylim"}


def _check_value(key: str, value: Any) -> str | None:
    """Problem with one value, or None if it is acceptable."""
    if key in BOOLEANS:
        if not isinstance(value, bool):
            return f"{key} must be true or false (without quotes), not {value!r}"
    elif key in STRINGS:
        if not isinstance(value, str):
            return f"{key} must be text in quotes, not {value!r}"
    elif key == "graph_ylim":
        if not isinstance(value, dict) or not all(
                isinstance(v, list) and len(v) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
                for v in value.values()):
            return ('graph_ylim must map graph names to [lower, upper] limits, '
                    'e.g. {"CR-size": [0, 90]}')
    elif key in CHOICES:
        if value not in CHOICES[key]:
            options = ", ".join(f'"{c}"' for c in CHOICES[key])
            return f"{key} must be one of {options}, not {value!r}"
    elif key in INTEGERS:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or float(value) != int(value):
            return f"{key} must be a whole number, not {value!r}"
        if value < INTEGERS[key]:
            return f"{key} must be at least {INTEGERS[key]}, not {value!r}"
    elif key in REALS:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{key} must be a number, not {value!r}"
        low, high, low_ok = REALS[key]
        if low is not None and (value < low or (value == low and not low_ok)):
            return f"{key} must be {'at least' if low_ok else 'greater than'} {low}, not {value!r}"
        if high is not None and value > high:
            return f"{key} must be at most {high}, not {value!r}"
    return None


def check_parameters(params: dict[str, Any], source: str = "the parameters") -> None:
    """
    Check a complete parameter set; raise ParameterError listing every problem.

    Parameters
    ----------
    params : dict
        All settings for a run (defaults already filled in).
    source : str
        Name used in the error message, usually the file name.
    """
    problems = []
    bad = set()  # keys with a problem; relations involving them are not checked
    known = known_keys()
    for key, value in params.items():
        if key in IGNORED_KEYS:
            continue
        if key not in known:
            close = difflib.get_close_matches(key, known, n=1)
            hint = f" (did you mean {close[0]}?)" if close else ""
            problems.append(f"unknown setting {key!r}{hint}")
            continue
        problem = _check_value(key, value)
        if problem:
            problems.append(problem)
            bad.add(key)

    missing = sorted(k for k in known - set(OPTIONAL) if k not in params)
    if missing:
        problems.append("missing settings: " + ", ".join(missing))
    bad.update(missing)

    def usable(*keys):
        return not (set(keys) & bad)

    for low, high in (("N_min", "N_max"), ("eta_min", "eta_max")):
        if usable(low, high) and params[low] > params[high]:
            problems.append(f"{low} ({params[low]}) is larger than {high} ({params[high]})")
    if usable("aggregate_window", "simulation_cycles") \
            and params["aggregate_window"] > params["simulation_cycles"]:
        problems.append(f"aggregate_window ({params['aggregate_window']}) is longer than "
                        f"simulation_cycles ({params['simulation_cycles']})")
    if usable(*ROUTINES) and not any(params[r] for r in ROUTINES):
        problems.append("no routine selected: set one of " + ", ".join(ROUTINES) + " to true")

    if problems:
        raise ParameterError(source, problems)


def report_retired(params: dict[str, Any], source: str) -> None:
    """Print a note naming any settings of earlier versions found in params."""
    old = sorted(set(params) & RETIRED_KEYS)
    if old:
        print(f"Note: ignoring settings no longer used by the model, in {source}: "
              + ", ".join(old), file=sys.stderr)


def rename_old_keys(params: dict[str, Any], source: str | None = None) -> dict[str, Any]:
    """
    Read settings given under an old name (RENAMED_KEYS) under their new name.

    Changes ``params`` in place and returns it. If a setting is given under
    both names, the new name wins. If ``source`` is given, prints a note
    naming the old names found.
    """
    old = sorted(set(params) & set(RENAMED_KEYS))
    for key in old:
        value = params.pop(key)
        params.setdefault(RENAMED_KEYS[key], value)
    if old and source is not None:
        print(f"Note: settings with old names, in {source}, read under their new names: "
              + ", ".join(f"{k} -> {RENAMED_KEYS[k]}" for k in old), file=sys.stderr)
    return params


def load_parameters(path: str | Path | None = None,
                    overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Read a parameter file, fill in the defaults, apply overrides and check the result.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Parameter file. If omitted, the default parameters are used.
    overrides : dict, optional
        Settings that replace those in the file (for example from the
        command line).

    Returns
    -------
    dict
        The complete, checked parameter set.
    """
    params = read_json(DEFAULTS_PATH)
    source = str(DEFAULTS_PATH)
    if path is not None:
        given = rename_old_keys(read_json(path), str(path))
        report_retired(given, str(path))
        params.update({k: v for k, v in given.items() if k not in IGNORED_KEYS})
        source = str(path)
    if overrides:
        overrides = rename_old_keys(dict(overrides), "the command line")
        report_retired(overrides, "the command line")
        params.update({k: v for k, v in overrides.items() if k not in RETIRED_KEYS})
        source += " with the settings given on the command line"
    check_parameters(params, source)
    return params
