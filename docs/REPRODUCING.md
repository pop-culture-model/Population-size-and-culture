# Reproducing the paper

`reproduce/reproduce_paper.py` recreates every simulation graph in the paper
under the file names used in the source LaTeX file. The same program reproduces Figure 3 of the main text, the
Figure 4 schematic, and the tables in the SM. A second program, `reproduce/paper_numbers.py`, then lists each number reported in the paper next to its reproduced value.
Figures 1 and 2 and SM Figure 3.1 are diagrams and
are not reproduced here.

## Requirements

Python 3.11 with numpy, pandas, statsmodels and matplotlib.

## Running

```
python3 reproduce/reproduce_paper.py --list     # the runs and the graphs each produces
python3 reproduce/reproduce_paper.py --quick    # check the whole pipeline, small runs
python3 reproduce/reproduce_paper.py            # the full reproduction, 30 replicates per run
python3 reproduce/reproduce_paper.py --only positive-feedback PFT-large-increase-g   # Figure 3 only
python3 reproduce/paper_numbers.py paper_reproduction/full   # numbers.csv
```

The full reproduction took about 14 hours on a 2018 Mac mini (6-core Intel
Core i7, 3.2 GHz): about 11 hours for the N sweeps and about 3 for the
15000-cycle run. The work is split across all available cores, so the time
scales roughly with their number and speed. Finished runs and
finished replicates of the long run are kept and skipped, so the script can
be stopped and restarted. `--skip-long-run` leaves the 15000-cycle run out;
`--long-parts DIR` reuses its saved replicates instead of simulating them.

Output goes to `paper_reproduction/full/` (or `paper_reproduction/quick/`):

- `figures/`: the graphs, under the file names used in the LaTeX source file for the paper.
- `tables/`: SM Table 3 (`table3_convergence.csv`), the thresholds of SM
  Table 4 and Appendix 4 (`table4_thresholds.csv`), SM Table 5
  (`table5_feedback.csv`), and the analytic numbers of SM Section 3.5 on
  intelligence (`sm35_intelligence.csv`, from `reproduce/tables/intelligence.py`,
  which needs no simulation).
- `runs/<run id>/`: each run's complete output: its log
  (`experiment_log.log`), its parameters, `per_replicate.csv` and all of
  its graphs.
- `long_run/`: the saved replicates of the 15000-cycle run and its sweeps
  at 6000, 12000 and 15000 cycles.
- `numbers.csv` (written by `paper_numbers.py`): each number of SM Tables 3,
  4 and 5, of the table of thresholds by time horizon in SM Appendix 4, and
  those quoted in the text, with the value printed in the paper,
  the reproduced value rounded the same way, and whether they match. The
  printed values of the tables are read from `reproduce/paper_tables.tex`, a
  copy of those tables from the SM's LaTeX source, so no LaTeX files or
  installation are needed.

## Description of runs

`reproduce/runs/manifest.json` lists the runs. For each run, the manifest provides the
parameter file in `reproduce/runs/`, states whether results from the run appear in the main text, and specifies
which of its graphs are used in the paper under which names. All runs perform a sweep over
population size; `thresholds-with-PFT` repeats that sweep for 20 different values
of the innovation rate eta. `basic-model` (without feedback, same seeds
as `positive-feedback`) is used only for SM Table 5. The 15000-cycle run
(`reproduce/runs/PFT-15000.json`) is described in `reproduce/long_run/README.md`.

## Reproducibility

All random numbers come from generators seeded by `random_seed` in the
parameter files: the simulations themselves and the bootstrap confidence
intervals. Rerunning with the same settings gives identical numbers and
graphs. The number of processes (`--processors`) changes only the speed.
