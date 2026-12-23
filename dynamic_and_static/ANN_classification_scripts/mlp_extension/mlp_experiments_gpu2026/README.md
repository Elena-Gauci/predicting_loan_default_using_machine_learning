# MLP extension: the runs reported in the dissertation (tag `gpu2026`)

All MLP extension results in the dissertation (Steps 1, 2, 3, 4a and the placebo) come from these runs, made in
December 2026 on one machine. Despite the tag name, that machine was a CPU VM.

| File | Content |
|---|---|
| `summary/all_runs_summary.csv` | One row per step and class-imbalance configuration (32 runs): test metrics over the 35 windows, best validation AUROC and the selected hyperparameters as JSON |
| `summary/selected_hyperparameters.csv` | The 25 sets of selected hyperparameters from the file above, one column per parameter, at full precision. Rounded, they are Table B.10 of the dissertation |

Step names: `1` fixed architecture, `2` Optuna, `3pub` national MEVs, `4apub` state MEVs, `4aplacebo` permuted state MEVs.
Configuration names: `baseline` is no resampling; `SM` is SMOTE; `SM_BL_1` and `SM_BL_2` are Borderline-SMOTE 1 and 2.

Predictions, models, logs and Optuna databases are not included because of their size.
The runs are repeated with `run_gpu2026_loop.py`.

**Do not use the JSON files in `../mlp_experiments/` for the reported results.** They belong to earlier runs.
