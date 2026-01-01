"""
The numbers of SM Appendix 3, "Effects of Intelligence" (Section 3.5).

These numbers are analytic: they come from the threshold condition and the
elasticities derived in the SM, evaluated at the default parameters, and
need no simulation.

- the predicted Accumulation Threshold at g = 1 and g = 2 (the root of the
  threshold condition, SM eq. threshold_condition_corrected, with
  eta(g) = eta_0 * g**epsilon_eta);
- the elasticity of the Accumulation Threshold with respect to g at the
  threshold (SM eq. AT_elasticity);
- the change in the threshold when g doubles;
- the largest magnitude of that elasticity over all threshold values;
- the factors by which CR Size and Utility per Community at the Saturation
  Threshold change when g doubles, from their elasticities -epsilon_c and
  epsilon_u - epsilon_c (SM "Comparative statics").

Usage:  python3 intelligence.py [PARAMS.json]
        (default: reproduce/runs/positive-feedback.json)
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from population_culture.analysis_helpers import predict_accumulation_threshold  # noqa: E402
from population_culture.parameters import rename_old_keys  # noqa: E402

DEFAULT_PARAMS = REPO / "reproduce" / "runs" / "positive-feedback.json"


def at_elasticity(N, psi, beta_max, epsilon_eta):
    """d ln N*_accum / d ln g at threshold N (SM eq. AT_elasticity)."""
    return -epsilon_eta / (psi + 1.0 / (N * beta_max - 1.0) + N * math.log(2.0))


def largest_elasticity(psi, beta_max, epsilon_eta, N_hi=100.0, tol=1e-10):
    """
    Largest |elasticity| over all thresholds N > 1/beta_max, and where it occurs.

    The denominator of the elasticity, psi + 1/(N beta_max - 1) + N ln 2, is
    convex in N, so its minimum is found by golden-section search.
    """
    def denominator(N):
        return psi + 1.0 / (N * beta_max - 1.0) + N * math.log(2.0)

    a, b = 1.0 / beta_max + 1e-9, N_hi
    r = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - r * (b - a), a + r * (b - a)
    while b - a > tol:
        if denominator(c) < denominator(d):
            b, d = d, c
            c = b - r * (b - a)
        else:
            a, c = c, d
            d = a + r * (b - a)
    N = (a + b) / 2.0
    return abs(at_elasticity(N, psi, beta_max, epsilon_eta)), N


def intelligence_numbers(params):
    """{quantity: value} for SM Section 3.5, from a parameter dictionary."""
    pm = rename_old_keys(dict(params))
    psi, beta_max = float(pm["psi"]), float(pm["beta_max"])
    eps_eta = float(pm["epsilon_eta"])
    eps_c, eps_u = float(pm["epsilon_c"]), float(pm["epsilon_u"])
    N1 = predict_accumulation_threshold({**pm, "g": 1.0})
    N2 = predict_accumulation_threshold({**pm, "g": 2.0})
    bound, N_bound = largest_elasticity(psi, beta_max, eps_eta)
    return {
        "predicted_AT_g1": N1,
        "predicted_AT_g2": N2,
        "AT_elasticity": at_elasticity(N1, psi, beta_max, eps_eta),
        "AT_change_pct_doubling_g": 100.0 * (1.0 - N2 / N1),
        "AT_elasticity_bound": bound,
        "AT_elasticity_bound_at_N": N_bound,
        "CR_size_factor_doubling_g": 2.0 ** (-eps_c),
        "utility_per_community_factor_doubling_g": 2.0 ** (eps_u - eps_c),
    }


def main(params_file=DEFAULT_PARAMS):
    params = json.loads(Path(params_file).read_text())
    for name, value in intelligence_numbers(params).items():
        print(f"{name} = {value:.6g}")


if __name__ == "__main__":
    main(*sys.argv[1:])
