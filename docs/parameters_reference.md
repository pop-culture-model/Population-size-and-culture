# Simulation parameter reference

This document describes the operational parameters used by the simulation.
It is intended for users who want to run, reproduce, or modify experiments.
It is not a conceptual glossary for the paper.

The parameter file should be valid JSON. Boolean values must therefore be
written as `true` or `false`, not as strings such as `"true"` or `"false"`.
Numeric parameters should likewise be written as numbers, not as quoted text.

## 1. Experiment-selection parameters

These parameters determine which experiment or analysis routine is run.
Usually only one of the main `compute_*` switches should be set to `true` for
any given run, unless the calling code is explicitly designed to run several
routines in sequence.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `compute_time_series` | boolean | Run the time-series simulation routine. | `true`, `false` |Produces a dataframe and graphs showing the evolution of a cultural repertoire over time for a single value of`N`. |
| `compute_CR_stats` | boolean | Run the Cultural Repertoire statistics routine | `true`, `false` | Produces a dataframe and graphs showing the relationship of evolutionary variables to `N`, and provides theoretical and empirical estimates of key thresholds . |
| `compute_eta_sweep` | boolean | Run repeated CR-statistics simulations over a range of `eta` values. | `true`, `false` | Uses `eta_min`, `eta_max`, and `eta_steps`. |

## 2. General run-control parameters

These parameters control reproducibility, parallel execution, logging, output,
and the number of repeated simulations.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `debug_mode` | boolean | Runs a short test for diagnostic purposes | `true`, `false` | Exact behavior depends on the calling code. |
| `description` | string | Human-readable description of the experiment. | Any non-empty string | Written to logs or experiment metadata. |
| `max_processors` | integer | Maximum number of processors available for parallel execution. | Positive integer | Should not exceed the number of available logical CPU cores unless deliberately oversubscribing. |
| `model_name` | string | Name of the model variant being run. | e.g. `"basic-model"` | Used in output folders, logs, or plot labels. |
| `failed_cycles_max` | integer | Number of consecutive failed cycles after which a replicate stops (a cycle fails if pruning empties the CR, if no CV has a positive return, or if the budget cannot be met). | Non-negative integer | Formerly `optimization_errors_max`. |
| `plot_time_graphs` | boolean | Generate standard time-series plots after time-series aggregation. | `true`, `false` |  |
| `print_CR_content` | boolean | Print or log the content of the Cultural Repertoire. | `true`, `false` | Useful for debugging; produces very large log files. |
| `repeat` | integer | Number of replicate simulation runs. | Positive integer | Reported results are averaged across replicates; higher values imply more robust results  |
| `random_seed` | integer | Seed used to initialize random-number generation. | Integer | Required for reproducible stochastic runs. |
| `simulation_cycles` | integer | Number of time steps in each simulation run. | Positive integer | Larger values allow longer-run dynamics but increase run time. |

## 3. Aggregation and summary parameters

These parameters control how simulation results are summarized.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `aggregate_window` | integer | Number of final time steps used to calculate late-run averages or summary statistics. | Positive integer, usually less than or equal to `simulation_cycles` | For example, with `simulation_cycles = 100` and `aggregate_window = 50`, late-run averages are calculated over the final 50 time steps. |

## 4. Core population and repertoire parameters

These parameters define the size of the Cultural Population, the carrying
capacity or upper population limit, and the initial size of the Cultural
Repertoire.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `N` | integer | Initial number of communities in the Cultural Population in simulations where this is not determined by the simulation itself | Positive integer | |
| `N_min` | integer | Minimum population size used in an `N` scan. | Positive integer | Used in population-size sweeps. |
| `N_max` | integer | Maximum population size used in an `N` scan,  | Positive integer greater than or equal to `N_min` | |
| `N_steps` | integer | Number of values sampled between `N_min` and `N_max`. | Positive integer | |
| `K` | integer|Carrying capacity of the environment. Used in determining population growth || Positive integer | |

## 5. Innovation parameters

These parameters control the rate at which new Cultural Variants are introduced.
The core innovation equation is usually interpreted as making innovation depend
on Cultural Population size, existing repertoire size, and background knowledge.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `eta` | float | Innovation productivity coefficient. | Non-negative number | Scales the expected rate at which new Cultural Variants are generated. |
| `eta_min` | float | Minimum `eta` value used in an eta sweep. | Positive number | |
| `eta_max` | float | Maximum `eta` value used in an eta sweep. | Positive number greater than or equal to `eta_min` |  |
| `eta_steps` | integer | Number of `eta` values sampled between `eta_min` and `eta_max`. | Positive integer |  |
| `phi` | float | Elasticity of innovation with respect to Cultural Repertoire size. | Usually `0 <= phi <= 1` | Governs how strongly pre-existing cultural knowledge contributes to innovation. |
| `psi` | float | Elasticity of innovation with respect to Cultural Population size. | Usually `0 <= psi <= 1` | Governs how strongly population size contributes to innovation. |
| `kappa` | float | Background knowledge term added to CR size in the innovation equation. | Non-negative number | Represents innate or individually acquired knowledge available independently of the existing CR. |

## 6. Baseline utility and cost distributions

These parameters control how baseline utility and cost values are drawn for new
Cultural Variants.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `baseline_utility_mean` | float | Mean or target mean of the distribution from which baseline utility values are drawn. | Positive number | Interpretation depends on `U_distribution`. |
| `baseline_utility_sd` | float | Standard deviation or target standard deviation of baseline utility values. | Non-negative number | Interpretation depends on `U_distribution`. |
| `U_distribution` | string | Distribution used to draw baseline utility values. | e.g. `"log_normal","gamma"` |  |
| `baseline_cost_mean` | float | Mean or target mean of the distribution from which baseline cost values are drawn. | Positive number | Interpretation depends on `cost_distribution`. Also sets the margin of the Saturation Threshold: a cycle counts as binding when Cost per Community is within this mean cost, scaled by intelligence as c_0(g), of the 0.99 ceiling. |
| `baseline_cost_sd` | float | Standard deviation or target standard deviation of baseline cost values. | Positive number | Interpretation depends on `cost_distribution`. |
| `baseline_cost_min` | float | Lower bound imposed on baseline cost values. | Non-negative number | Prevents zero or implausibly small costs. |
| `cost_distribution` | string | Distribution used to draw baseline cost values. | `"log_normal" or "gamma"` | 

## 7. Utility and cost transformation parameters

These parameters control whether utility and cost values remain constant or are
transformed as functions of uptake, complexity, or other model state variables.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `U_method` | string | Method used to calculate effective utility from baseline utility. | e `"constant"`or `"diminishing returns"` |
| `U_alpha` | float | Shape parameter for utility calculation with diminishing returns. | Numeric |  |
| `cost_method` | string | Method used to calculate effective cost from baseline cost. | `"constant"` or `"increasing marginal cost"` |  |
| `cost_alpha` | float | Shape parameter for cost calculation with increasing marginal cost. | Numeric | |
| `variant_shock_sd_u` | float | σ_s (SM 2.8) for utilities: log-scale standard deviation of a lognormal shock with mean one, applied to each CV's utility every cycle (SM 4.7.2). | Non-negative number | Formerly `utility_noise_sd`. |
| `variant_shock_sd_c` | float | σ_s (SM 2.8) for costs: log-scale standard deviation of a lognormal shock with mean one, applied to each CV's cost every cycle (SM 4.7.2); shocked costs set returns and count against the budget. Defaults to 0 if absent. | Non-negative number | Formerly `cost_noise_sd`. |

## 8. Transmission, uptake, and selection parameters

These parameters control the uptake, diffusion, replacement, and selection of
Cultural Variants.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `beta_max` | float | Infectivity of the highest-return Cultural Variant; every other CV's infectivity is scaled down in proportion to its return. | `0 < beta_max <= 1` | |
| `connect_mean` | float | Mean number of connections from one community to other communities. | Non-negative number |  |
| `connect_sd` | float | Standard deviation of number of connections from one community to other communities| Non-negative number |  |
| `p_replace` | float | Probability that downstream CVs can replace a CV that goes extinct with another CV (a measure of redundancy)  |Non-negative number `0 <= p_replace <= 1` | |
| `alpha` | float |Constant used in computation of population growth| Numeric | |
| `g` | float | Represents general intelligence. Modifies costs, utilities and rate of innovation. | Numeric | |
| `w_coefficient` | float | Controls rate of population growth | Numeric | Needs confirmation: current value `0.0` suggests it may switch off one term. |

## 10. Population shock parameters

These parameters control exogenous disturbances to the population, utility,
cost, or repertoire. 

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `p_shock` | float | p_cat (SM 2.8): probability of a population shock in a given cycle (SM 4.7.1). | `0 <= p_shock <= 1` | If `0.0`, population shocks are disabled. Formerly `p_catastrophe`. |
| `shock_depth` | float | δ (SM 2.8): fall in population size in a population shock, as a proportion of current population size (SM 4.7.1). | `0 <= shock_depth <= 1` | Formerly `amp_catastrophe`. |

## 11. Positive-feedback and population-update parameters

These parameters control whether population size responds endogenously to the
utility produced by the Cultural Repertoire.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `positive_feedback` | boolean | Enable endogenous population update driven by utility per community. | `true`, `false` | If `false`, population size is usually externally specified. |
| `U_subsistence` | float | Utility threshold or subsistence requirement used in positive-feedback population dynamics. | Positive number | . |
| `rho_0` | float | ρ_0 (SM 2.8): intrinsic growth coefficient, pulling N back towards its initial size (SM 2.6, Eq. 2.14). | Non-negative number |  |
| `rho_U` | float | ρ_U (SM 2.8): response of population growth to Utility per Community above subsistence (SM 2.6, Eq. 2.14). | Non-negative number | Formerly `rho_coefficient`. |

## 12. Elasticities and sensitivity parameters

These parameters appear to control how strongly innovation, utility, and cost
respond to other model variables. Some are conceptually important, but their
exact operational use should be checked against the implementation.

| Parameter | Type | Meaning | Typical / valid values | Notes |
|---|---:|---|---|---|
| `epsilon_eta` | float | Elasticity of innovation productivity to general intelligence. | Numeric | |
| `epsilon_c` | float | Elasticity of cost to general intelligence. | Numeric |  |
| `epsilon_u` | float | Elasticity of utility to general intelligence. | Numeric |  |




## 13. Parameter files

`parameters/default_parameters.json` holds the default parameters of the
paper (the Basic Model, with positive feedback). A parameter file passed to
`run_simulation.py --params` need only list the settings that differ from it;
the others are taken from the defaults. For example, this file runs the
Basic Model at a higher innovation rate with 10 replicates:

```json
{
    "description": "Basic Model, eta doubled",
    "model_name": "eta-0.01",
    "eta": 0.01,
    "repeat": 10
}
```

`parameters/examples/` holds four more: a quick sweep, the model without
positive feedback, a time series at one population size, and a coarse eta
sweep. Every file is checked before a run starts: an unknown setting, a value
of the wrong type or out of range, or inconsistent limits (such as `N_min`
above `N_max`) stops the run with a message listing every problem.
`python3 run_simulation.py --params FILE --check` checks a file without
running it.

Three settings may be left out of every file, including the defaults, because
the code supplies a value: `budget_epsilon` (0.01), `variant_shock_sd_c` (0) and
`p_epsilon` (1e-8).
