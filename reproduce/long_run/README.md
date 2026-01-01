# The 15000-cycle run

`long_run.py` runs the 15000-cycle simulation with positive feedback
(parameters `reproduce/runs/PFT-15000.json`, seed 3008, the same seeds as the
`positive-feedback` run) and produces the following results reported in the paper:

- SM Figure 5.23 (`PFT-15000-*.png`) and the thresholds at 6000, 12000 and 15000 cycles (SM Table 4 and the time-horizon table in Appendix 4). To obtain the thresholds, the saved replicates are shortened to 6000, 12000 and 15000 cycles, and each set is analysed in the same way as the other population-size sweeps;
- Figure 5 of the main text (`basic-model-15000-CR-size-over-time.png`);
- SM Table 3, the approach to equilibrium (`tables/table3_convergence.csv`).

`reproduce_paper.py` runs the 15000-cycle simulation after all the other runs. In our tests, simulating the
900 replicates took about 3 hours on a 2018 Mac mini (6-core Intel Core i7,
3.2 GHz). The run
is resumable. Finished replicates are stored in `<out>/long_run/parts/`.
To reuse replicates saved earlier, pass `--long-parts DIR`; to leave the long
run out, pass `--skip-long-run`.

The replicates used for the paper (about 380 MB) are not saved in git. On
publication, they will be archived on Zenodo, together with a full set of
simulation outputs. Once downloaded from Zenodo, they can be reused by passing `--long-parts DIR` to `reproduce_paper.py`.
