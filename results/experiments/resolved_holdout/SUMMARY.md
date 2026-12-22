# Resolved temporal holdout: summary

RQ2 (H2.3), RQ4 and RQ5 on 36-month loans that had all reached a final status by the April 2017
snapshot. Design: `dissertation/design/research_design.tex`; code: `experiments/resolved_holdout/`;
context: CONTEXT.md Section 18. Supersedes Exp01 (CONTEXT.md Section 15), whose outputs are not reused.

**Update (2026-12-19):** LightGBM refitted (early stopping on AUROC only). Reported tables: `20261219T184438Z_ab2234a_lgbmfix_combined`.
H4.3 for LightGBM: supported by the rule, but not robust to the computing environment. Details: CONTEXT.md Section 30.

**Status before the refit (2026-12-17):** RQ4 and RQ5 complete. Reported run: `20261209T094002Z_5b50f98` (150 fits: no resampling, RU, RO;
arms A, B, C with publication timing, D, D_placebo). H4.1, H4.2, H4.3, H5.1 and H5.2 are **not supported**; H4.3 tests in
`results/experiments/auroc_tests/h4_3_*.csv`. Numbers and checks: CONTEXT.md Section 26. H2.3 was rerun with publication timing on
2026-12-09 (12 of 210 in levels, 1 in first differences, 0 in both; state panel 0 of 15). **Everything below is the November
state (pilot, one-month lag) and is kept as a record only.**

Status (2026-11-15): Parts 0, 1 and 4 complete; Parts 2 and 3 code complete and pilot run (LR, no
resampling) for both targets; Part 5 (thesis export) done for the pilot; full grid not run. **H4.3 (state MEVs) on hold.** Only the pilot grid may be run.

---

## Part 0: population, cutoff, split and targets (`00_population/`)

- `SNAPSHOT_MONTH` = max `last_pymnt_d` = **2017-04** (derived). `CUTOFF_MONTH` = snapshot - 36 (term)
  - 5 (150-day charge-off rule) = **2013-11** (derived; the config values are only checks).
- **Cutoff check (raw LoanStats, all statuses, 36-month):** lowest monthly resolved share up to 2013-11
  is 99.989% (2013-09); pooled 99.999%. After the cutoff: 2013-12 99.96%, 2014-01 99.81%, 2014-03
  98.89%, 2014-04 92.98%, 2014-05 68.97%. Hard stop at 99.9% not triggered.
- 60-month loans: the same rule would end their sample at 2011-11 (only 64% of those issued 2013-11
  are resolved), so they are excluded.
- Every loan issued up to the cutoff is in the 70% partition (70% file: 2007-06 to 2015-03; 30% file
  starts 2015-03).
- **Population: 161,897** loans (2007-06 to 2013-11), 20,201 defaults (12.48%), 2,822 early defaults
  (charged off within 12 months, 1.74%).

| split | issue months | loans | default rate | early-default rate |
|---|---|---|---|---|
| train | 2007-06 to 2012-12 (67) | 72,566 | 12.58% | 1.93% |
| test | 2013-01 to 2013-11 (11) | 89,331 | 12.39% | 1.59% |

- The population ids are **identical** to the raw 36-month resolved loans up to the cutoff (0 differences
  either way), so the expected 161,900 / 72,600 / 89,300 are matched exactly.
- Split strictly ordered, no id overlap. 47 training months (2007-06 to 2011-04) have < 100 defaults;
  no test month does. Sensitivity split (train to 2011-12, test 2012-01 to 2013-11): configured, not run.
- Targets: `y_default` = `loan_status`; `y_early12` = charged off with `mob_at_chargeoff` <= 12;
  `y_early12_min` (120-day bound) for sensitivity. The primary charge-off estimate already uses the
  150-day bound, so `y_early12_max` = `y_early12`. Every charged-off loan has one `mob_at_chargeoff`.
  12 loans are capped (7 timing-inconsistent), all charged off at months 41-43: they cannot affect `y_early12`.
- Features: 133 borrower features (incl. 50 `addr_state_*` dummies; the "134" elsewhere counts `loan_status`).

Files: `population_summary.csv/.md`, `population_by_issue_month.csv`,
`resolved_share_by_issue_month_36m.csv`, `_60m.csv`, `_all_terms.csv`, `resolved_share_by_issue_month.png`,
`checks.json`, `part0_population.log`. Untracked: `experiments/resolved_holdout/data/population_targets.csv`.

## Part 1: RQ2 H2.3, borrower composition vs MEVs (`rq2_composition/`)

- Population: 1,321,847 raw loans issued 2007-06 to 2016-12, all statuses; main analysis excludes the
  2,749 credit-policy loans (2007-2010), leaving 1,319,098. No missing values in the inputs used.
- 15 monthly series x 14 MEVs (13 transformed national series + UNRATE level), lag 1 month, window
  2010-01 to 2016-12 (**84 months = effective sample size**).
- OLS with a natural cubic spline trend (df 3), Newey-West SEs (6 lags); robustness in first differences
  and including credit-policy loans; Benjamini-Hochberg within each specification x population (210 tests).
- **Results:** levels 15/210 significant after BH, first differences 2/210, both 1/210 (grade C share ~
  house-price growth). Levels results are dominated by CSUSHPISA (house-price growth): faster growth goes
  with lower mean FICO, more grade B/C, fewer grade A, higher rates, fewer 60-month loans.
- **UNRATE level** (Baumöhl et al.): the coefficient on mean FICO is negative (-4.3 points per percentage
  point, raw p = 0.03, BH p = 0.22), i.e. lower FICO when unemployment is higher. This is the **opposite**
  of Baumöhl et al.'s finding, not a confirmation of it, and it is not significant after BH. Grade C share, interest rate and loan count are significant, but
  UNRATE level has R2 = 0.99 on the trend over this window, so these coefficients are unstable.
- Reading: weak support for H2.3; most associations do not survive first differencing.
- Limitations: one cycle, 84 months; platform policy changes not separately identified.
- State-by-month panel coded (`state_panel()`), not run (H4.3 on hold).

Files: `README.md`, `regressions.csv`, `composition_monthly_main.csv`,
`composition_monthly_incl_credit_policy.csv`, `population_counts.json`, `fico_grades_vs_unrate.png`,
`composition_grid_vs_unrate.png`, `coefficients_heatmap.png`, `part1_composition.log`.

## Part 2: RQ4 runner (code complete; pilot in progress)

- Arms: A (133 features), B (A + `issue_month_ordinal`, origin 2007-01), C (A + 13 national MEVs, lag 1,
  cached table `experiments/Short term analysis/data/derived/mev_transformed_monthly.csv`, leakage guard per
  row). D / D_placebo coded, stop with "H4.3 on hold: state MEV set not finalised".
- Models x samplers: LR, RF, XGBoost, LightGBM, MLP x none, RU, RO, SM, SM_BL_1, SM_BL_2; targets
  `default` and `early12`. Tuning: TimeSeriesSplit(3) for LR/RF; last 12 training months as validation for
  Optuna (100 trials, TPESampler(935), MedianPruner) and MLP early stopping.
- Deviations from Bernard's settings: `experiments/resolved_holdout/models.py` `DEVIATIONS` /
  `deviations(cfg)` (also written to each run's MANIFEST.json).
- **Deviation: LR is standardised in this design.** `StandardScaler` inside the pipeline before the sampler
  (scaler -> sampler -> LR), fitted on the training folds only; LR only (RF and boosting are
  scale-invariant, the MLP scales in its own path). `max_iter` raised from 100 to 1000 for this design,
  because a probe with the scaler still hit the cap. **The replication LR (CONTEXT.md Sections 6, 12)
  remains unscaled with the default max_iter.**
- Why: the first pilot (`20261114T142126Z_e4245f2/`, unscaled, kept unchanged for the record) did not
  converge (about 50 convergence warnings per fit; intercept ~1e-6; feature SDs from ~90,000 to ~0.003), so
  the MEV coefficients stayed at ~0 and arm C reproduced arm A (prediction correlation 0.999997). It
  cannot test H4.2 and is not used for RQ4.
- Pilot run folder (scaled, used for RQ4): `20261114T144846Z_e020bdb/`.

### Pilot results (LR, no resampling, scaled; target default; 89,331 test loans, 12.39% default)

| arm | C / solver | AUROC (95% CI) | PR-AUC | Brier | log loss | CITL | cal. slope |
|---|---|---|---|---|---|---|---|
| A | 0.001 / newton-cg | 0.6654 (0.6608-0.6699) | 0.2080 | 0.1048 | 0.3571 | +0.0136 | 0.978 |
| B | 0.001 / sag | 0.6653 (0.6608-0.6699) | 0.2079 | 0.1048 | 0.3573 | +0.0152 | 0.980 |
| C | 10 / sag | 0.6654 (0.6608-0.6699) | 0.2089 | 0.1053 | 0.3590 | +0.0229 | 0.898 |

| comparison | d AUROC (95% CI) | d Brier (95% CI) | d log loss (95% CI) | d abs CITL (95% CI) |
|---|---|---|---|---|
| B - A (H4.1) | -0.00003 (-0.00007, +0.00002) | +0.00005 (+0.00004, +0.00006) | +0.00020 (+0.00017, +0.00023) | +0.0015 (+0.0014, +0.0016) |
| C - B (H4.2) | +0.00006 (-0.00053, +0.00058) | +0.00049 (+0.00036, +0.00061) | +0.00175 (+0.00130, +0.00219) | +0.0078 (+0.0044, +0.0109) |
| C - A (H4.2) | +0.00003 (-0.00052, +0.00053) | +0.00055 (+0.00041, +0.00066) | +0.00195 (+0.00151, +0.00239) | +0.0093 (+0.0061, +0.0123) |

- No AUROC difference between arms; MEVs (arm C) make Brier, log loss and calibration-in-the-large slightly
  **worse** (intervals exclude 0, but rest on ~11 clusters). The issue-month counter alone has rank AUROC
  0.492 on the test set; monthly test default rates are flat (12.0-13.1%): no vintage effect after the cutoff.
- Convergence (both targets): all 6 selected models converged when refitted on the whole training period
  (default: 11, 37, 409 iterations; early12: 41-44; cap 1000). About 24-28 ConvergenceWarnings per fit
  occur among grid candidates that were not selected (28 candidates x 3 TimeSeriesSplit folds = 84 CV fits
  per arm). The logs record only the count, not the candidate. Likely source (inferred, not verified):
  `sag` at weak regularisation (C >= 10), possibly also `lbfgs` at large C; the selected C = 10 / sag model
  needed 409 iterations on the full training data, and a probe at max_iter 100 hit the cap. A per-candidate
  diagnostic was stopped twice for low system memory and is deferred at the user's request.
- Standardised coefficients (`<run>/rq4/lr_coefficients_standardised.csv`): intercept about -2.06 to -2.08;
  largest annual_inc (-0.23 in A, -0.39 in C), acc_open_past_24mths, inq_last_6mths, int_rate. MEVs in arm
  C: NFCI +0.070, UNRATE +0.045, CSUSHPISA +0.044, FEDFUNDS +0.037, SP500 +0.034, UMCSENT +0.028, others
  below 0.02. Arm C selected much weaker regularisation (C = 10 vs 0.001), so C - A also reflects a
  change in the regularisation chosen by the same tuning procedure.
- **H4.1 and H4.2 not supported in the LR/no-resampling pilot** (no AUROC gain from the counter or the MEVs).

## Part 3: RQ5, pilot (`20261114T144846Z_e020bdb/rq5/`; LR, no resampling, scaled)

Test set: 1,424 early defaulters (charged off <= 12 months; 1,793 with the 120-day bound), 9,647 late
defaulters, 78,260 non-defaulters. The 12 capped / 7 timing-inconsistent test loans are all late defaulters.

**H5.1 (RQ4 `default` models, no new fits).** AUROC vs the same non-defaulters: early 0.722 / 0.722 / 0.721,
late 0.657 / 0.657 / 0.657 (A / B / C). MEV gains (primary bound):

| comparison | gain early (95% CI) | gain late (95% CI) | early - late (95% CI) |
|---|---|---|---|
| C - A | -0.0011 (-0.0026, +0.0002) | +0.0002 (-0.0004, +0.0007) | -0.0013 (-0.0028, +0.00001) |
| C - B | -0.0013 (-0.0027, +0.00003) | +0.0003 (-0.0004, +0.0008) | -0.0015 (-0.0030, -0.0002) |

MEVs do not help early defaults more than late ones; if anything the early-default gain is slightly
negative (C - B: early minus late gain below 0, CI excludes 0). Same with the 120-day bound. **H5.1 not supported in the LR/no-resampling pilot.**

**H5.2 (dedicated `early12` model, 3 new fits; all C = 0.001 / sag, converged).** Event rate 1.59%.

| arm | AUROC (95% CI) | PR-AUC | Brier | CITL | cal. slope |
|---|---|---|---|---|---|
| A | 0.7040 (0.6949-0.7152) | 0.0374 | 0.0156 | +0.0051 | 1.20 |
| B | 0.7040 (0.6949-0.7152) | 0.0374 | 0.0156 | +0.0050 | 1.20 |
| C | 0.7027 (0.6941-0.7134) | 0.0368 | 0.0156 | +0.0067 | 1.18 |

C - B: d AUROC -0.0013 (-0.0032, +0.0008); Brier, log loss, |CITL| slightly worse. Dedicated vs general
model on y_early12 (same arm, same loans): d AUROC -0.0020 (A; CI -0.0087, +0.0052), d PR-AUC +0.0006
(-0.0019, +0.0030): the dedicated model does not rank early defaults better than the general one. **H5.2
not supported in the LR/no-resampling pilot.**

**Reliability diagrams (added 2026-11-15, before the full grid):** per arm and overlaid, pooled test set,
10 equal-frequency bins (the ECE bins) with 95% binomial intervals: `rq4/reliability_by_arm.png` +
`rq4/reliability_bins.csv` (default) and `rq5/early_model_reliability_by_arm.png` +
`rq5/early_model_reliability_bins.csv` (early12). Written by `evaluate.py` at finalize.

## Part 5: export to the thesis (`export_results_to_thesis.py`)

- New tables (thesis `tables/`): `resolved_population`, `resolved_cutoff_check`, `resolved_composition`,
  `resolved_rq4_summary`, `resolved_rq4_comparisons`, `resolved_rq5_early_late`, `resolved_rq5_early_model`,
  `calibration_mev_comparisons`. Parts 2-3 tables read the latest run folder with `MANIFEST.json`
  (`resolved_run_dir()`) and their note says "Pilot: LR, no resampling." plus the run id.
- New figure groups: `resolved_cutoff_figure`, `resolved_composition_figures`, `resolved_rq4_figures`,
  `resolved_rq5_figures` -> `figures/resolved_holdout/`; `calibration_figures` -> `figures/calibration/`.
- Choices (approved 2026-11-15): Exp01 rows (6) and Exp01 reliability plots (4) left out of the calibration
  exports; H2.3 table = 8 main series x {unemployment-rate level, CSUSHPISA}, levels and first differences,
  with a note on the R2 0.99 collinearity of the unemployment level with the trend; `--only` also selects
  figure groups; with `--only` the EXPORT_MANIFEST.csv rows of other tables are kept.
- Exp01 retired: `extension_exp01_summary` / `extension_exp01_bootstrap` removed from `table_specs()`; their
  `.tex` files stay in the thesis repo; `appE/appendix_e_main.tex` still `\input`s them (lines 50-51) and
  refers to their labels (line 46): to be updated by the author.
- The 11 existing tables render identically (body) to the copies already in the thesis repo.

## Part 4: tests (all passing)

`experiments/tests/test_resolved_population.py`, `test_resolved_leakage.py`, `test_resolved_grid.py`
(all 30 model x sampler combinations fit on synthetic data, MLP included). Writing them caught one bug
before any real fit: `split` / `split_sensitivity` were not excluded from the feature matrix.

## Limitations (so far)

- Only 11 test issue months: every cluster-bootstrap interval rests on ~11 clusters.
- The test period (2013) was economically calm, so MEV effects may be small.
- Charge-off months are estimated (+/-1 month).
