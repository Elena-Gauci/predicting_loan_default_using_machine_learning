# Historical: earlier MLP extension runs, not reported in the dissertation

The `*_optuna_best_params.json` files in this folder come from the first runs (September and October 2026).
They are kept as a record only. The hyperparameters differ from Table B.10 of the dissertation because:

- all steps were rerun in December 2026 on one machine (tag `gpu2026`), with new Optuna studies;
- the search here also allowed batch size 1, which was removed for the final runs;
- Steps 3 and 4a here use two macroeconomic variables with an older timing rule. The final runs use the
  thirteen national and five state-level variables of the dissertation;
- Step 4b was dropped and is not in the dissertation.

**The reported runs are in [`../mlp_experiments_gpu2026/`](../mlp_experiments_gpu2026/README.md).**
