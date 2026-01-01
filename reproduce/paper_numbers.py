"""
numbers.csv: each number reported in the paper, its location, the value
printed in the paper and the value reproduced from the runs.

The paper's values of SM Tables 3, 4 and 5 and of the table of thresholds by
time horizon (SM Appendix 4) are read from ``paper_tables.tex``, a copy of
those tables from the SM's LaTeX source, so the comparison covers every cell
of them; the numbers quoted in the text are listed in TEXT_NUMBERS below.
Reproduced values come from the outputs of ``reproduce_paper.py`` (the run
logs and the tables it writes).

Usage:  python3 paper_numbers.py OUT_FOLDER [SM.tex]
        OUT_FOLDER is the folder reproduce_paper.py wrote (e.g. paper_reproduction/full).
        SM.tex, if given, is read instead of paper_tables.tex.
        python3 paper_numbers.py --extract SM.tex
        rewrites paper_tables.tex from the SM's LaTeX source.
Writes OUT_FOLDER/numbers.csv. A row is flagged when the reproduced value,
rounded as in the paper, differs from the printed value.
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tables"))
import intelligence  # noqa: E402
import tables  # noqa: E402

# Numbers quoted in the text: (location, quantity, paper value, source).
# Sources: ("log", run, key) reads `key=value` from the run's experiment log;
# ("eta", run, column, "first"|"last") reads the eta-sweep summary at the
# smallest or largest eta; ("slope", run, variable) reads the eta-scaling fit;
# ("analytic", None, key) is computed by tables/intelligence.py (SM 3.5).
# ("atN", run, column, N) is the replicate mean of a per_replicate.csv column at
# the population size nearest N; ("within", runs, base, pct) gives "<pct" when
# Average Cost, Average Utility, CR Size and Utility per Community at N = 250
# all lie within pct % of their values in run `base`, else the largest change.
TEXT_NUMBERS = [
    ("Main text, Results", "Accumulation Threshold", "7.2",
     ("log", "positive-feedback", "accum_threshold_empirical")),
    ("Main text, Results", "Predicted Accumulation Threshold", "7.0",
     ("log", "positive-feedback", "predicted accum_threshold")),
    ("Main text, Results", "Saturation Threshold", "22.8",
     ("log", "positive-feedback", "saturation_threshold_empirical")),
    ("Main text, Results", "Positive Feedback Threshold", "29.7",
     ("log", "positive-feedback", "positive_feedback_empirical")),
    ("Main text, Intelligence", "CR Size at N = 250, g = 1.0", "42.7",
     ("log", "positive-feedback", "CR_size_at_N_max")),
    ("Main text, Intelligence", "CR Size at N = 250, g = 1.3", "57.6",
     ("log", "PFT-large-increase-g", "CR_size_at_N_max")),
    ("Main text, Intelligence", "Utility per Community at N = 250, g = 1.0", "4.69",
     ("log", "positive-feedback", "utility_per_community_at_N_max")),
    ("Main text, Intelligence", "Utility per Community at N = 250, g = 1.3", "8.60",
     ("log", "PFT-large-increase-g", "utility_per_community_at_N_max")),
    ("Main text, Intelligence", "Positive Feedback Threshold, g = 1.3", "15.2",
     ("log", "PFT-large-increase-g", "positive_feedback_empirical")),
    ("SM 4.3.1", "Accumulation Threshold, smallest eta", "11.1",
     ("eta", "thresholds-with-PFT", "empirical_AT", "first")),
    ("SM 4.3.1", "Accumulation Threshold, largest eta", "6.4",
     ("eta", "thresholds-with-PFT", "empirical_AT", "last")),
    ("SM 4.3.1", "Predicted Accumulation Threshold, smallest eta", "9.9",
     ("eta", "thresholds-with-PFT", "predicted_AT", "first")),
    ("SM 4.3.1", "Predicted Accumulation Threshold, largest eta", "6.0",
     ("eta", "thresholds-with-PFT", "predicted_AT", "last")),
    ("SM 4.3.1", "Saturation Threshold, smallest eta", "168.7",
     ("eta", "thresholds-with-PFT", "empirical_SatT", "first")),
    ("SM 4.3.1", "Saturation Threshold, largest eta", "17.7",
     ("eta", "thresholds-with-PFT", "empirical_SatT", "last")),
    ("SM 4.3.1", "Positive Feedback Threshold, largest eta", "15.0",
     ("eta", "thresholds-with-PFT", "empirical_PFT", "last")),
    ("SM 4.3.1", "Slope of the Accumulation Threshold against eta (log-log)", "-0.17",
     ("slope", "thresholds-with-PFT", "empirical_AT")),
    ("SM 4.3.1", "Slope of the Saturation Threshold against eta (log-log)", "-0.73",
     ("slope", "thresholds-with-PFT", "empirical_SatT")),
    ("SM 4.3.1", "Slope of the Positive Feedback Threshold against eta (log-log)", "-1.18",
     ("slope", "thresholds-with-PFT", "empirical_PFT")),
    ("SM 3.5", "Predicted Accumulation Threshold at the default parameters", "7.0",
     ("analytic", None, "predicted_AT_g1")),
    ("SM 3.5", "Elasticity of the Accumulation Threshold with respect to g", "-0.17",
     ("analytic", None, "AT_elasticity")),
    ("SM 3.5", "Fall in the Accumulation Threshold when g doubles (%)", "12",
     ("analytic", None, "AT_change_pct_doubling_g")),
    ("SM 3.5", "Largest magnitude of that elasticity, any threshold", "0.31",
     ("analytic", None, "AT_elasticity_bound")),
    ("SM 3.5", "Factor on CR Size at the Saturation Threshold when g doubles", "2",
     ("analytic", None, "CR_size_factor_doubling_g")),
    ("SM 3.5", "Factor on Utility per Community at the Saturation Threshold when g doubles", "4",
     ("analytic", None, "utility_per_community_factor_doubling_g")),
    ("SM 4.3.2", "Average Cost at N = 250, smallest eta", "0.042",
     ("eta", "thresholds-with-PFT", "av_cost_at_N_max", "first")),
    ("SM 4.3.2", "Average Cost at N = 250, largest eta", "0.020",
     ("eta", "thresholds-with-PFT", "av_cost_at_N_max", "last")),
    ("SM 4.3.2", "Average Utility at N = 250, smallest eta", "0.057",
     ("eta", "thresholds-with-PFT", "av_utility_at_N_max", "first")),
    ("SM 4.3.2", "Average Utility at N = 250, largest eta", "0.14",
     ("eta", "thresholds-with-PFT", "av_utility_at_N_max", "last")),
    ("SM 4.3.2", "CR Size at N = 250, smallest eta", "23.2",
     ("eta", "thresholds-with-PFT", "CR_size_at_N_max", "first")),
    ("SM 4.3.2", "CR Size at N = 250, largest eta", "49.6",
     ("eta", "thresholds-with-PFT", "CR_size_at_N_max", "last")),
    ("SM 4.3.2", "Utility per Community at N = 250, smallest eta", "1.28",
     ("eta", "thresholds-with-PFT", "utility_per_community_at_N_max", "first")),
    ("SM 4.3.2", "Utility per Community at N = 250, largest eta", "6.63",
     ("eta", "thresholds-with-PFT", "utility_per_community_at_N_max", "last")),
    ("SM 4.3.3", "Utility per Community at N = 250, phi = 0.1", "3.58",
     ("log", "PFT-phi-0.1", "utility_per_community_at_N_max")),
    ("SM 4.3.3", "Utility per Community at N = 250, phi = 1.3", "16.89",
     ("log", "PFT-phi-1.3", "utility_per_community_at_N_max")),
    ("SM 4.3.3", "Utility per Community at N = 250, psi = 0.1", "0.43",
     ("log", "PFT-psi-0.1", "utility_per_community_at_N_max")),
    ("SM 4.3.3", "Utility per Community at N = 250, psi = 0.3", "1.56",
     ("log", "PFT-psi-0.3", "utility_per_community_at_N_max")),
    ("SM 4.3.3", "Utility per Community at N = 250, psi = 1.3", "14.77",
     ("log", "PFT-psi-1.3", "utility_per_community_at_N_max")),
    ("SM 4.4", "Utility per Community at N = 250, gamma distributions", "5.37",
     ("log", "PFT-gamma", "utility_per_community_at_N_max")),
    ("SM 4.4.1", "Utility per Community at N = 250, doubled standard deviation", "10.3",
     ("log", "PFT-high-variance", "utility_per_community_at_N_max")),
    ("SM 4.5", "Utility per Community at N = 250, increasing marginal cost", "4.57",
     ("log", "PFT-increasing-cost", "utility_per_community_at_N_max")),
    ("SM 4.5", "Utility per Community at N = 250, diminishing marginal utility", "4.70",
     ("log", "PFT-diminishing-returns", "utility_per_community_at_N_max")),
    ("SM 4.6", "Utility per Community at N = 250, 250 cycles", "2.79",
     ("log", "PFT-250", "utility_per_community_at_N_max")),
    ("SM 4.7.1", "Average Cost at N = 250, Basic Model", "0.0233",
     ("log", "positive-feedback", "average_cost_at_N_max")),
    ("SM 4.7.1", "Average Utility at N = 250, Basic Model", "0.111",
     ("log", "positive-feedback", "average_utility_at_N_max")),
    ("SM 4.7.1", "Average Cost at N = 250, population shocks", "0.0252",
     ("log", "PFT-population-shocks", "average_cost_at_N_max")),
    ("SM 4.7.1", "CR Size at N = 250, population shocks", "40.0",
     ("log", "PFT-population-shocks", "CR_size_at_N_max")),
    ("SM 4.7.1", "Average Utility at N = 250, population shocks", "0.102",
     ("log", "PFT-population-shocks", "average_utility_at_N_max")),
    ("SM 4.7.1", "Utility per Community at N = 250, population shocks", "3.96",
     ("log", "PFT-population-shocks", "utility_per_community_at_N_max")),
    ("SM 4.7.2", "Average Cost at N = 250, sigma_s = 0.5", "0.0245",
     ("log", "PFT-variant-shocks", "average_cost_at_N_max")),
    ("SM 4.7.2", "CR Size at N = 250, sigma_s = 0.5", "38.3",
     ("log", "PFT-variant-shocks", "CR_size_at_N_max")),
    ("SM 4.7.2", "Average Utility at N = 250, sigma_s = 0.5", "0.102",
     ("log", "PFT-variant-shocks", "average_utility_at_N_max")),
    ("SM 4.7.2", "Utility per Community at N = 250, sigma_s = 0.5", "3.72",
     ("log", "PFT-variant-shocks", "utility_per_community_at_N_max")),
    ("SM 4.8", "CR Size at N = 250, phi = 1.3", "74.2",
     ("log", "PFT-phi-1.3", "CR_size_at_N_max")),
    ("SM 4.7.2", "CR Size at N = 30.8, no shocks", "34.1",
     ("atN", "positive-feedback", "CR_size", 30.8)),
    ("SM 4.7.2", "CR Size at N = 30.8, sigma_s = 0.1", "30.4",
     ("atN", "PFT-variant-shocks-sd0.1", "CR_size", 30.8)),
    ("SM 4.7.2", "CR Size at N = 30.8, sigma_s = 0.25", "23.3",
     ("atN", "PFT-variant-shocks-sd0.25", "CR_size", 30.8)),
    ("SM 4.7.2", "CR Size at N = 30.8, sigma_s = 0.5", "3.3",
     ("atN", "PFT-variant-shocks", "CR_size", 30.8)),
    ("SM 4.7.2", "Largest change at N = 250 with sigma_s <= 0.25 (%), four outcomes", "<5",
     ("within", ["PFT-variant-shocks-sd0.1", "PFT-variant-shocks-sd0.25"], "positive-feedback", 5)),
]


def rounded_like(value, printed):
    """`value` rounded half up to the number of decimals of `printed`."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    q = Decimal(1).scaleb(-decimals)
    return str(Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP))


def _latex_number(cell):
    m = re.search(r"\$?(-?[0-9]+(?:\.[0-9]+)?)\$?", cell)
    return m.group(1) if m else None


def _latex_rows(tex, label):
    """Data rows (lists of cells) of the tabular holding \\label{label}."""
    end = tex.index(f"\\label{{{label}}}")
    start = tex.rindex("\\begin{table", 0, end)
    stop = tex.find("\\end{table}", end)
    return _rows(tex[start:stop])


def _rows(body):
    body = body[body.index("\\midrule"):body.index("\\bottomrule")]
    rows = []
    for line in body.split("\\\\"):
        line = re.sub(r"\\(mid|top|bottom)rule|\\cmidrule\([^)]*\)\{[^}]*\}", "", line).strip()
        if "&" in line:
            rows.append([c.strip() for c in line.split("&")])
    return rows


def _norm_label(cell):
    s = cell.replace("$", "").replace("\\phi", "phi").replace("\\psi", "psi")
    s = s.replace("\\sigma_s", "sigma_s").replace("\\,", "").strip()
    return re.sub(r"\s*=\s*", "=", s)


# The table of thresholds by time horizon in SM Appendix 4 has no label; it is
# found by its header.
HORIZON_HEADER = "cycles & $N^{\\ast}_{\\mathrm{accum}}$"


def _pft_grid():
    """The initial population sizes of the baseline sweep."""
    pm = json.loads((HERE / "runs" / "positive-feedback.json").read_text())
    return np.geomspace(pm["N_min"], pm["N_max"], int(pm["N_steps"]))


def _grid_bracket(value, grid):
    """The adjacent grid sizes either side of `value`."""
    i = int(np.searchsorted(grid, value))
    return grid[max(i - 1, 0)], grid[min(i, len(grid) - 1)]


def table4_numbers(tex, t4, location="SM Table 4", rows=None):
    """
    SM Table 4, or with `rows` the horizon table of SM Appendix 4. From 6000
    cycles (PFT) and 12000 cycles (SatT) the SM gives the interval as the grid
    sizes that bracket the estimate (its footnote), and the reproduced interval
    is formed the same way.
    """
    out = []
    by_label = {r["variant"]: r for _, r in t4.iterrows()}
    grid = _pft_grid()
    for cells in (rows if rows is not None else _latex_rows(tex, "tab:pf-variants")):
        label = _norm_label(cells[0])
        if re.fullmatch(r"[0-9]+", label):
            label += " cycles"
        horizon = re.fullmatch(r"([0-9]+) cycles", label)
        cycles = int(horizon.group(1)) if horizon else 0
        # Thresholds whose bootstrap interval is narrower than the grid spacing.
        bracket = {"PFT": cycles >= 6000, "SatT": cycles >= 12000}
        for cell, name in zip(cells[1:], ("AT", "SatT", "PFT")):
            parts = re.findall(r"-?[0-9]+(?:\.[0-9]+)?", cell)
            row = by_label.get(label)
            for k, (printed, col) in enumerate(
                    zip(parts, (name, f"{name}_ci_lower", f"{name}_ci_upper"))):
                value = None if row is None else row[col]
                if bracket.get(name) and k > 0 and row is not None:
                    value = _grid_bracket(row[name], grid)[k - 1]
                out.append((location, f"{label}: {col}", printed, value))
            if not parts:
                value = None if row is None else row[name]
                out.append((location, f"{label}: {name}", "--", value))
    return out


def horizon_numbers(tex, t4):
    """The table of thresholds by time horizon in SM Appendix 4."""
    start = tex.index(HORIZON_HEADER)
    body = tex[start:tex.index("\\end{tabular}", start)]
    return table4_numbers(tex, t4, "SM App. 4, horizons", _rows(body))


def table3_numbers(tex, t3):
    out = []
    cols = ("cycles_to_90pct", "CR_size", "cost_per_community", "utility_per_community",
            "population_size")
    for cells in _latex_rows(tex, "tab:convergence"):
        N = float(_latex_number(cells[0]))
        row = t3[(t3["N"] - N).abs() < 0.05]
        for cell, col in zip(cells[1:], cols):
            printed = _latex_number(cell) or "--"
            value = row[col].iloc[0] if len(row) else None
            if col == "cycles_to_90pct" and value is not None and value == value:
                value = float(Decimal(repr(float(value))).quantize(Decimal("1E1"),
                                                                    rounding=ROUND_HALF_UP))
            out.append(("SM Table 3", f"N={N}: {col}", printed, value))
    return out


def table5_numbers(tex, t5):
    out = []
    for cells in _latex_rows(tex, "tab:pf-vs-basic"):
        label = cells[0]
        row = t5[t5["variable"] == label]
        if not len(row):
            continue
        row = row.iloc[0]
        nums = re.findall(r"[-+]?[0-9]+(?:\.[0-9]+)?", " ".join(cells[1:5]))
        cols = ("without_feedback", "with_feedback", "difference_pct", "ci_lower_pct",
                "ci_upper_pct", "median_difference_pct")
        for printed, col in zip(nums, cols):
            out.append(("SM Table 5", f"{label}: {col}", printed.lstrip("+"), row[col]))
        out.append(("SM Table 5", f"{label}: significant_sizes", cells[5],
                    row["significant_sizes"]))
    return out


WITHIN_KEYS = ("average_cost_at_N_max", "average_utility_at_N_max",
               "CR_size_at_N_max", "utility_per_community_at_N_max")


def _within(done, runs, base, pct):
    """"<pct" if every outcome of `runs` at N = 250 is within pct % of `base`."""
    if base not in done or any(r not in done for r in runs):
        return None

    def values(run):
        folder = Path(done[run]["folder"])
        return tables.log_values((folder / "experiment_log.log").read_text(encoding="utf-8"))

    ref = values(base)
    worst = max(abs(values(r)[k] / ref[k] - 1) * 100 for r in runs for k in WITHIN_KEYS)
    return f"<{pct}" if worst < pct else f"{worst:.1f}"


def text_numbers(out_dir):
    done = {}
    for marker in (out_dir / "runs").glob("*/DONE.json"):
        done[marker.parent.name] = json.loads(marker.read_text())
    analytic = intelligence.intelligence_numbers(
        json.loads(intelligence.DEFAULT_PARAMS.read_text()))
    rows = []
    for location, quantity, printed, source in TEXT_NUMBERS:
        kind, run = source[0], source[1]
        value = None
        if kind == "analytic":
            value = analytic[source[2]]
        elif kind == "within":
            value = _within(done, *source[1:])
        elif run in done:
            folder = Path(done[run]["folder"])
            log = (folder / "experiment_log.log").read_text(encoding="utf-8")
            if kind == "log":
                value = tables.log_values(log).get(source[2])
            elif kind == "eta":
                vals = re.findall(rf"^  {source[2]}: ([-0-9.eE+]+|nan)$", log, re.M)
                if vals:
                    value = float(vals[0] if source[3] == "first" else vals[-1])
            elif kind == "atN":
                rep = pd.read_csv(folder / "per_replicate.csv")
                sizes = rep["N"].unique()
                N = sizes[np.argmin(np.abs(sizes - source[3]))]
                value = tables._mean(rep[np.isclose(rep["N"], N)], source[2])
            elif kind == "slope":
                fit = pd.read_csv(next(folder.glob("*_eta_scaling_summary.csv")))
                hit = fit[fit["variable"] == source[2]]
                value = float(hit["slope"].iloc[0]) if len(hit) else None
        rows.append((location, quantity, printed, value))
    return rows


PAPER_TABLES = HERE / "paper_tables.tex"
TABLE_LABELS = ("tab:convergence", "tab:pf-variants", "tab:pf-vs-basic")


def extract_tables(sm_tex):
    """The tables of the SM that this script compares, as LaTeX."""
    tex = Path(sm_tex).read_text(encoding="utf-8")
    parts = []
    for label in TABLE_LABELS:
        end = tex.index(f"\\label{{{label}}}")
        start = tex.rindex("\\begin{table", 0, end)
        stop = tex.index("\\end{table}", end) + len("\\end{table}")
        parts.append(tex[start:stop])
    h = tex.index(HORIZON_HEADER)
    start = tex.rindex("\\begin{tabular", 0, h)
    stop = tex.index("\\end{tabular}", h) + len("\\end{tabular}")
    parts.append("% Thresholds by time horizon (SM Appendix 4)\n" + tex[start:stop])
    header = ("% Tables of the Supplementary Materials read by paper_numbers.py,\n"
              "% copied from the SM's LaTeX source by `paper_numbers.py --extract`.\n\n")
    return header + "\n\n".join(parts) + "\n"


def main(out_dir, sm_tex=None):
    out_dir = Path(out_dir)
    tex = Path(sm_tex or PAPER_TABLES).read_text(encoding="utf-8")
    tdir = out_dir / "tables"
    rows = text_numbers(out_dir)
    if (tdir / "table4_thresholds.csv").exists():
        t4 = pd.read_csv(tdir / "table4_thresholds.csv")
        rows += table4_numbers(tex, t4)
        rows += horizon_numbers(tex, t4)
    if (tdir / "table3_convergence.csv").exists():
        rows += table3_numbers(tex, pd.read_csv(tdir / "table3_convergence.csv"))
    if (tdir / "table5_feedback.csv").exists():
        rows += table5_numbers(tex, pd.read_csv(tdir / "table5_feedback.csv"))
    records = []
    for location, quantity, printed, value in rows:
        if value is None or (isinstance(value, float) and value != value):
            shown = "--" if value is not None else ""
        elif isinstance(value, str):
            shown = value
        else:
            shown = rounded_like(value, printed) if printed != "--" else str(value)
        records.append({"location": location, "quantity": quantity, "paper": printed,
                        "reproduced": shown, "reproduced_exact": value,
                        "matches": shown == printed})
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "numbers.csv", index=False)
    print(f"{len(df)} numbers, {int((~df['matches']).sum())} differ from the paper: "
          f"{out_dir / 'numbers.csv'}")
    return df


if __name__ == "__main__":
    if sys.argv[1] == "--extract":
        PAPER_TABLES.write_text(extract_tables(sys.argv[2]), encoding="utf-8")
        print(f"Wrote {PAPER_TABLES}")
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
