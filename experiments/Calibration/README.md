# Calibration analysis (all runs)

`calibration_metrics.py` computes calibration metrics for every run in the
dissertation from the prediction files those runs already wrote. Nothing is
refitted. It then compares each run that uses macroeconomic variables (MEVs)
with the matching run without MEVs.

## How to run

PowerShell, from the repository root, with `p2p-dissertation` active and OneDrive stopped:

```powershell
python experiments/Calibration/calibration_metrics.py                  # all runs, about 3 minutes
python experiments/Calibration/calibration_metrics.py --sources exp01   # one group only
python experiments/Calibration/calibration_metrics.py --n-boot 0        # no bootstrap CIs (faster)
```

Only numpy, pandas and matplotlib are needed. Outputs go to `results/experiments/calibration/`.

## Runs included (121)

| Source | Folder read | Runs |
|---|---|---|
| `static_lrrf` | `LR_RF_.../static/predictions_refactar/` | 12 (LR, RF x 6 samplers) |
| `dynamic_lrrf` | `LR_RF_.../dynamic/_archive/predictions_refactar/` (October VM runs behind `dynamic/results/auroc_summary.csv`) | 36 (12 configs x no MEV / window-blended MEV / per-loan MEV) |
| `boosting` | `XGBoost_LGBM_.../results/{xgb,lgbm_dynamic,lgbm_static}/` | 24 (2 models x 2 designs x 6 samplers) |
| `mlp_replication` | `ANN_.../p2p-mlp-handoff/p2p-mlp-handoff/mlp/final_test_predictions/` | 8 architectures (Mizzi Table 4.12) |
| `mlp_extension` | `ANN_.../mlp_extension/mlp_experiments/step*/` | 35 (5 steps x 7 arms) |
| `exp01` | `results/experiments/exp01_temporal_holdout/<latest run>/predictions/` | 6 (LR, RF x arms A, B, C) |

Not read, so that no run is counted twice: `archive/`, `static/predictions/` and
`dynamic/predictions/` (earlier runs of Mizzi's original scripts), and
`dynamic/data_mev_per_loan/predictions_refactar/` (an earlier partial set).

## Metrics

Computed on the concatenated predictions of all test windows (project standard)
and per window (mean, median and IQR are added to the summary).

| Metric | Meaning | Ideal |
|---|---|---|
| Brier score [1] | mean squared error of the PD | lower |
| Brier skill score | 1 - Brier / Brier of always predicting the observed default rate | higher, > 0 |
| Log loss | binomial deviance per loan | lower |
| CITL | calibration-in-the-large: mean predicted PD minus observed default rate | 0 |
| O/E | observed / expected defaults | 1 |
| Calibration intercept | logistic recalibration with slope fixed at 1 [2], [3] | 0 |
| Calibration slope | logistic recalibration slope [2], [3] (< 1: PDs too extreme; > 1: too moderate) | 1 |
| ECE / MCE | expected / maximum calibration error, 10 equal-frequency bins [4] | 0 |

MEV comparisons (`mev_comparisons.csv`) give the difference MEV run minus reference
run (negative Brier/log loss difference = MEV run better calibrated), with a 95%
paired cluster bootstrap CI (1,000 resamples, seed 935). Clusters are the 35 test
windows, or issue months for Exp01. Pairs compared:

* dynamic LR/RF: each MEV variant vs no MEV, same sampler
* MLP extension: steps 3, 4a, 4b vs step 2 (they all build on step 2), and 4b vs 4a
* Exp01: C vs A, C vs B (the vintage control), and B vs A

## Checks built in

* Every 35-window run must have the same 173,500 test labels in the same order (`label_check.csv`).
* AUROC is recomputed as a check. It agrees with `static/results_refactar/auroc_summary.csv`,
  `dynamic/results/auroc_summary.csv`, `boosting_replication_summary.csv`, the MLP
  `all_runs_summary.csv` and Exp01's `summary.csv` (largest difference 5e-05, i.e. rounding).
  The MLP Brier scores agree exactly with `all_runs_summary.csv`.

## Interpreting the results: read before using them

1. **Do not rank samplers by calibration.** Resampling and class weighting shift
   PDs towards the minority class on purpose, so those runs are miscalibrated by
   construction [5]. Compare MEV vs no MEV only within the same sampler. The
   cleanest comparisons are the runs without resampling.
2. **The labels are censored.** The observed default rate falls from about 27% to
   about 0.5% across the test period. Calibration is measured against this
   censored label, not against true lifetime default. A variable that only tracks
   issue date can improve calibration-in-the-large with no risk information, so an
   MEV gain in calibration has the same vintage confound as an AUROC gain. Only
   Exp01 has a vintage control arm (B); for the dynamic runs there is none.
3. **ECE is close to |CITL| for most runs**, which means most of the
   miscalibration is a level shift (all bins on the same side of the diagonal),
   not a shape problem.

## References

[1] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.
[2] D. R. Cox, "Two further applications of a model for binary regression," *Biometrika*, vol. 45, no. 3/4, pp. 562–565, 1958.
[3] B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, "Calibration: the Achilles heel of predictive analytics," *BMC Medicine*, vol. 17, Art. no. 230, 2019.
[4] M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning," in *Proc. 29th AAAI Conf. Artificial Intelligence*, 2015, pp. 2901–2907.
[5] A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, "Calibrating probability with undersampling for unbalanced classification," in *Proc. IEEE Symp. Series on Computational Intelligence (SSCI)*, 2015, pp. 159–166.
