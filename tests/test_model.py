"""
Short automated tests. Run from the repository root with:  python3 -m pytest tests

- a tiny simulation runs end to end through run_simulation.py;
- parameter files are checked, with clear errors for bad settings;
- one known result (a single replicate of the model with positive feedback
  at N = 10) reproduces exactly the result of the code that produced the
  paper's results.

The full regression check (18 cases, a few minutes) is
tests/regression/regression_check.py.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "regression"))

import run_simulation  # noqa: E402
from population_culture.parameters import ParameterError, load_parameters  # noqa: E402


# --- a tiny simulation runs end to end --------------------------------------

def test_tiny_sweep_runs(tmp_path):
    status = run_simulation.main([
        "--out", str(tmp_path), "--processors", "1",
        "--set", "model_name=tiny", "--set", "repeat=2", "--set", "N_min=2",
        "--set", "N_max=20", "--set", "N_steps=3", "--set", "simulation_cycles=60",
    ])
    assert status == 0
    (folder,) = (tmp_path / "Simulation results" / "CR Stats vs N").iterdir()
    log = (folder / "experiment_log.log").read_text(encoding="utf-8")
    assert "accum_threshold_empirical=" in log
    assert (folder / "per_replicate.csv").exists()
    assert (folder / "parameters.json").exists()
    assert list(folder.rglob("*.png")), "no graphs were drawn"
    assert (tmp_path / "parameters" / "last_sim_parameters.json").exists()


# --- parameter files are checked ------------------------------------------------

def write(tmp_path, settings):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(settings))
    return path


def test_defaults_and_examples_are_valid():
    load_parameters()
    for path in sorted((REPO / "parameters" / "examples").glob("*.json")):
        load_parameters(path)
    for path in sorted((REPO / "reproduce" / "runs").glob("*.json")):
        if path.name != "manifest.json":
            load_parameters(path)


def test_unknown_setting_is_rejected(tmp_path):
    with pytest.raises(ParameterError, match="etta"):
        load_parameters(write(tmp_path, {"etta": 0.01}))


def test_bad_value_is_rejected(tmp_path):
    with pytest.raises(ParameterError, match="psi"):
        load_parameters(write(tmp_path, {"psi": "high"}))


def test_old_names_are_still_read(tmp_path):
    params = load_parameters(write(tmp_path, {"rho_coefficient": 0.007}))
    assert params["rho_U"] == 0.007


def test_check_option_exits_cleanly_on_errors(tmp_path, capsys):
    assert run_simulation.main(["--params", str(write(tmp_path, {"etta": 1})),
                                "--check"]) == 2
    assert "etta" in capsys.readouterr().err


# --- one known result reproduces exactly ----------------------------------------

def test_known_result_reproduces(tmp_path):
    import regression_check as rc

    cases = json.loads((rc.BASELINE / "cases.json").read_text(encoding="utf-8"))
    pc, em = rc.load_code(REPO)
    out = rc.run_case(pc, em, "pf-N10", cases["pf-N10"], tmp_path)
    problems, _ = rc.check("pf-N10", out, rtol=1e-12)
    assert not problems, "\n".join(problems)
