# SMOTE input check (2026-12-18)

Supports Section 4.1, Section 4.3 and Appendix B.1 of the thesis.

## Finding
With a pandas DataFrame, imbalanced-learn 0.11.0 casts the synthetic values of integer columns back to
integers (0.6 becomes 0). Version 0.5.0, the last one that accepts Mizzi's parameters, does not, and
neither does 0.11.0 with a plain array. The reported dynamic LR and RF SMOTE runs used DataFrames.

| Check | Result (concatenated AUROC, 35 windows) |
|---|---|
| LR, no MEVs, plain array | SMOTE 0.7203, BL-SMOTE 1 0.7205, BL-SMOTE 2 0.7210 (reported 0.7038, 0.7060, 0.7111; Mizzi 0.72) |
| RF, SMOTE, no MEVs | DataFrame 0.7203, array 0.7206 |
| RF, SMOTE, national MEVs | DataFrame 0.5884, array 0.6208 |
| XGBoost, BL-SMOTE 2, seeds | Mizzi's seeds 0.7282; three other pairs 0.7277 to 0.7282 (reported 0.7285) |

RF without MEVs: the array run gives TP 11,560 / FP 11,727, close to Mizzi's 11,365 / 11,197 (his Table 4.11).
The DataFrame run gives 15,634 / 18,377, close to the reported run (16,504 / 20,443).

## Limits
- All fits use fixed settings, not the grid search. LR: newton-cg, C = 1, ratio 1.0. RF: 100 trees, depth 15,
  log2 features, ratio 0.8. Both: 5 neighbours, resampling seed 1.
- The MLP extension is affected too (`mlp_pipeline/imbalance.py` passes a DataFrame whose one-hot columns are int64;
  its docstring says they become fractional, which is not the case). Window 0, BL-SMOTE 2: 65% of the synthetic
  defaults have no grade indicator and 92% no state indicator (real loans: 0.9% and 0.3%). No MLP was refitted.
- Not checked: RF with BL-SMOTE 1 and 2, the state MEVs and the placebo, and LR with MEVs.
- The XGBoost check keeps the tuned hyperparameters; the unseeded Optuna search was not repeated. Refitting with
  Mizzi's seeds gives 0.7282 and not the reported 0.7285; the cause of this 0.0003 was not examined.
- The versions were compared on windows 0 and 15 only. Mizzi's own version is not known (below 0.6).

## Files
- `check_lr_rf.py`, `check_xgb_seeds.py`: rerun the checks (finished fits are skipped).
- `compare_versions.py`: run once per environment (versions in its docstring).
- Results in `results/experiments/smote_input_check/`: `lr_rf_summary.csv`, `lr_rf_per_window.csv`,
  `xgb_seed_summary.csv`, `version_comparison.csv`. The saved predictions are git-ignored.

Run on 2026-12-18 with scikit-learn 1.3.0, imbalanced-learn 0.11.0, numpy 1.24.3, pandas 2.0.3, scipy 1.10.1 and
xgboost 1.7.6, one thread per LR and RF fit. Window 0 of every check was refitted with these scripts and gave
identical predictions.

## Full reruns
`run_experiment.py --mizzi-smote` (off by default) passes plain arrays and searches 1, 3, 5 and 7 neighbours for
plain SMOTE. Its outputs carry the tag `_mzsmote`, so the runs reported in the thesis are not overwritten:

    python run_experiment.py "Logistic Regression" SM --mode dynamic --mizzi-smote --n-jobs 16
    python run_experiment.py "Logistic Regression" SM --mode dynamic --mizzi-smote --n-jobs 16 --use-mev --mev-variant data_mev_per_loan_pub

`aggregate_results.py`, the test scripts and `export_results_to_thesis.py` do not know the tag yet and must be adapted
before such runs are reported.
