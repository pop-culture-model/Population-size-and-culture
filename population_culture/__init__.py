"""
The population and culture model.

Code for: "Population size thresholds in cultural evolution: a minimal mathematical
model". The model is specified in Appendix 2 of the Supplementary Materials.

``model`` holds the simulation itself; the other modules hold the analysis
helpers, experiment folders and logs, and the graphs. The main entry points
are re-exported here::

    from population_culture import simulate_single_run, CR_stats_N_sweep

Code that replaces a model function at run time (as some reproduction
scripts do) must patch ``population_culture.model``, not this package.
"""

from . import analysis_helpers, experiment_management, visualization, model, parameters
from .model import (
    simulate_single_run,
    CR_stats_N_sweep,
    CR_stats_eta_sweep,
    compute_time_series,
    run,
)
from .parameters import load_parameters, check_parameters, ParameterError

__all__ = [
    "model", "analysis_helpers", "experiment_management", "visualization",
    "simulate_single_run", "CR_stats_N_sweep", "CR_stats_eta_sweep",
    "compute_time_series", "run",
    "parameters", "load_parameters", "check_parameters", "ParameterError",
]
