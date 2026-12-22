# EDA Summary

One section per numbered folder, in run order. Key numbers and file lists only.

## Four populations used in this EDA -- NEVER conflate these
- **full** (578,331 loans, Jun-2007-Dec-2016): the union of the 70% and 30% intermediate partitions, before any sampling or windowing -- the population every other one below is drawn from.
- **static_train** (20,240 loans): the fixed static LR/RF training set actually used in Phase 1 (CONTEXT.md Section 6.1) -- a uniform random 5% sample across the full 404,831-row 70% train partition, verified by static_population_check.csv.
- **static_test** (173,500 loans): the same 35-window test set used everywhere else in this project, pooled into one static evaluation set.
- **dynamic** (198,740 unique loans): every loan appearing in ANY of the 35 dynamic train/test windows, deduplicated by id. See the 01_dataset/full section below for the exact dynamic-pool start month and how many months of the full dataset it covers.

## 00_verification (from the last run that included Part 0)
- Row-count match (data_mev_per_loan vs windows_with_issue_d), all 70 files: True
- Per-loan MEV spot-check (1,000 random rows, tol 1e-03): True
- OHE decode check (grade/sub_grade): True
- Total test loans across 35 windows: 173500 (expected 173500)
- static_train rows: 20240 (expected 20,240)
- static_test rows: 173500 (expected 173,500)
- static_train position matches uniform random sampling across the full 70% partition, NOT a 'first 50%' positional subset: True
- Static population MEV spot-check pass: True
- Files: issue_d_join_check.csv, ohe_decode_check.csv, columns_and_dtypes.csv, window_counts.csv, static_population_check.csv

## 01_dataset
- Target prevalence (static, pooled): loan_status=0 -> 76.83%
- Target prevalence (static, pooled): loan_status=1 -> 23.17%
- Profiled: all 23 numeric borrower features (VIF and Spearman also include grade_ord and sub_grade_ord)
- Static VIF > 10 (11 of 25 columns): fico_range_high 7,123,191.7, fico_range_low 7,123,164.9, sub_grade_ord 60.1, int_rate 37.4, grade_ord 22.9, total_rev_hi_lim 17.1, total_bal_ex_mort 14.0, revol_bal 13.3, loan_amnt 12.2, total_il_high_credit_limit 11.4, installment 11.3
- Static infinite VIF (perfectly collinear): none
- Dynamic default rate range across 35 windows (train): 0.1617-0.2760
- Maximum PSI vs window 0 over the 35 windows, 23 numeric features: int_rate 0.159 (window 34), revol_util 0.118 (window 34), bc_util 0.108 (window 34), earliest_cr_line_year 0.061 (window 34), bc_open_to_buy 0.060 (window 34), installment 0.058 (window 34), loan_amnt 0.046 (window 34), revol_bal 0.041 (window 33), fico_range_low 0.038 (window 33), fico_range_high 0.038 (window 33), annual_inc 0.037 (window 27), acc_open_past_24mths 0.034 (window 27), tot_hi_cred_lim 0.033 (window 27), total_il_high_credit_limit 0.025 (window 26), total_rev_hi_lim 0.024 (window 27), total_bal_ex_mort 0.021 (window 27), total_bc_limit 0.020 (window 27), dti 0.019 (window 34), avg_cur_bal 0.015 (window 27), open_acc 0.009 (window 27), inq_last_6mths 0.006 (window 25), total_acc 0.005 (window 34), earliest_cr_line_month 0.002 (window 28)
- PSI > 0.25: no feature in any window
- Files (static/): target_prevalence.csv, missingness.csv, summary_by_target.csv, boxplot_grid.png, vif_static.csv, spearman_static.csv/.png
- Files (drift/): window_summary.csv, default_rate_by_window.png, feature_drift.csv, psi_by_window.csv, psi_by_window.png

## 01_dataset/full
- Pooled default rate: 0.2029, imbalance ratio 3.93:1 (n=578331)
- Peak quarterly default rate: 0.2740 (2015Q2); trough: 0.0289 (2016Q4) (quarters with < 100 loans excluded)
- Dynamic pool starts Jan-2015 -- covers the most recent 24 months of the full dataset's 115 total months.
- Default rate before Jan-2015: 0.1817 vs Jan-2015 onward: 0.2404
- Highest quarterly imbalance ratio: 33.56:1 (2016Q4); lowest: 2.65:1 (2015Q2) (quarters with < 100 loans excluded)
- Full-dataset VIF > 10 (8 of 25 columns): fico_range_low 9,580,063.1, fico_range_high 9,580,061.5, sub_grade_ord 43.4, grade_ord 22.5, int_rate 21.7, loan_amnt 12.9, installment 12.0, total_bal_ex_mort 11.5
- Full-dataset infinite VIF (perfectly collinear): none
- Full-dataset Spearman pairs with |rho| >= 0.9: fico_range_low/fico_range_high 1.000, int_rate/sub_grade_ord 0.976, grade_ord/sub_grade_ord 0.974, loan_amnt/installment 0.968, int_rate/grade_ord 0.951, tot_hi_cred_lim/avg_cur_bal 0.901
- Level dropped by the one-hot encoder, 8 categorical features: grade -> G, sub_grade -> G5, emp_length -> < 1 year, home_ownership -> RENT, verification_status -> Verified, addr_state -> WY, initial_list_status -> w, application_type -> JOINT
- emp_length: the 73980 all-zero rows are labelled '< 1 year or missing', because the encoder also wrote missing values as all zeros
- Numeric features with one single value for every loan of a quarter (quarters with >= 100 loans; not reported by LendingClub, filled upstream): acc_open_past_24mths = 4 (2007Q4-2011Q4, 17 quarters), avg_cur_bal = 7534 (2007Q4-2012Q2, 19 quarters), bc_open_to_buy = 4056 (2007Q4-2011Q4, 17 quarters), bc_util = 66.5 (2007Q4-2011Q4, 17 quarters), tot_hi_cred_lim = 111279 (2007Q4-2012Q2, 19 quarters), total_bal_ex_mort = 36125 (2007Q4-2011Q4, 17 quarters), total_bc_limit = 14300 (2007Q4-2011Q4, 17 quarters), total_il_high_credit_limit = 30032 (2007Q4-2012Q2, 19 quarters), total_rev_hi_lim = 23100 (2007Q4-2012Q2, 19 quarters)
- Numeric features with the largest relative change in quarterly median (first to last eligible quarter, >= 100 loans): inq_last_6mths (100.0%: 1->0), bc_open_to_buy (70.3%: 4.06e+03->6.91e+03), dti (66.8%: 10.4->17.3)
- Files: default_rate_by_month_full.csv/.png, default_rate_by_quarter_full.csv/.png, target_prevalence_full.csv, target_prevalence_by_quarter_full.csv, imbalance_ratio_by_quarter_full.png, numeric_summary_full.csv, numeric_summary_by_quarter_full.csv, categorical_shares_by_quarter_full.csv, categorical_dropped_levels_full.csv, vif_full.csv, spearman_full.csv/.png, predictor_drift_overview_full.png, categorical_drift_overview_full.png, by_quarter/trend_<feature>.png x23, by_quarter/shares_<feature>.png x8

## 02_mev_series (within-window variance)
- UNRATE: 32/35 windows have nunique <= 3
- CPIAUCSL: 31/35 windows have nunique <= 3
- CSUSHPISA: 31/35 windows have nunique <= 3
- UMCSENT: 31/35 windows have nunique <= 3
- FEDFUNDS: 32/35 windows have nunique <= 3
- GDPC1: 35/35 windows have nunique <= 3
- INDPRO: 31/35 windows have nunique <= 3
- USEPUINDXM: 31/35 windows have nunique <= 3
- TB3MS: 31/35 windows have nunique <= 3
- NFCI: 31/35 windows have nunique <= 3
- SP500: 31/35 windows have nunique <= 3
- VIX: 31/35 windows have nunique <= 3
- RUSSELL2000: 31/35 windows have nunique <= 3
- Files: raw/ (summary_stats.csv, missingness.csv, adf_raw.csv, vif_monthly_raw.csv, correlation_heatmap_raw.png, timeseries_<SERIES>.png x13), transformed/ (adf_transformed.csv, correlation_heatmap_transformed.png, timeseries_transformed_<SERIES>.png x13), acf_pacf/ (<SERIES>.png x12, GDPC1_quarterly.png, ljung_box.csv), within_window_variance.csv

## 03_mev_vs_target
- MEV-loan-level VIF: SP500=8.72, RUSSELL2000=5.03 (highest of the 13; rest all < 10)
- Univariate MEV AUROC (static_train, 5-fold CV) range: 0.4961-0.5449
- Univariate MEV AUROC (static_test, out-of-time) range: 0.4919-0.5653
- Effective sample size caveat: a national MEV is constant within an issue month, so the effective n behind every AUROC above is the number of DISTINCT MONTHS in that evaluation set (static_train ~= 91 months, static_test ~= 22 months), NOT the loan count. The loan-count standard error (~0.002 on 173,500 rows) understates the true noise by an order of magnitude at this effective n -- do not report loan-count confidence intervals for these MEV-only AUROCs.
- Largest deviation from 0.5 (outside +/-0.03): FEDFUNDS at oot_auroc_static_test=0.5653 -- the only value outside +/-0.03, worth a second look later.
- Test-only rank AUROC controls (no fitting; see default_rate_by_test_month.csv): FEDFUNDS raw=0.4347, post_dec2015 indicator=0.4492, hike_step(0/1/2)=0.4510, issue_month_ordinal(1..22)=0.4311.
- FEDFUNDS's OOT AUROC is reproduced by the pure issue-month-ordinal control within 0.01 -- consistent with FEDFUNDS's apparent signal being explained by vintage maturity selection in the 2016 loans, not rate sensitivity.
- MEVs-alone LR ceiling, out-of-time AUROC on static_test: 0.4990
- Window-level (n=35) MEV-vs-default-rate Spearman, significant (p<0.05): ['CPIAUCSL', 'FEDFUNDS']
- Files (static/): spearman_mevs_loan_level.png, vif_mevs_loan_level.csv, mev_univariate.csv, mev_only_lr.csv, default_rate_by_test_month.csv
- Files (dynamic/): mev_window_level_corr.csv, timeseries_overlay.png

## Crisis coverage and MEV limitation
Folder: 02_mev_series/crisis_coverage/. MEV values are per-loan, 1-month-lagged, transformed unless marked raw.

### E1 crisis_exposure.csv
- full (n=578331): nber_recession_issue_months: n=3387 (0.59%), default rate 0.1426, 19 months; vintages_2007_2010: n=18065 (3.12%), default rate 0.1314, 43 months; rest_outside_2007_2010: n=560266 (96.88%), default rate 0.2052, 72 months
- train70 (n=404831): nber_recession_issue_months: n=3387 (0.84%), default rate 0.1426, 19 months; vintages_2007_2010: n=18065 (4.46%), default rate 0.1314, 43 months; rest_outside_2007_2010: n=386766 (95.54%), default rate 0.1912, 51 months
- test30 (n=173500): nber_recession_issue_months: n=0 (0.00%), default rate nan, 0 months; vintages_2007_2010: n=0 (0.00%), default rate nan, 0 months; rest_outside_2007_2010: n=173500 (100.00%), default rate 0.2364, 22 months
- static_train (n=20240): nber_recession_issue_months: n=177 (0.87%), default rate 0.1864, 19 months, expected n if proportional from 70% = 169.3; vintages_2007_2010: n=917 (4.53%), default rate 0.1385, 40 months, expected n if proportional from 70% = 903.2; rest_outside_2007_2010: n=19323 (95.47%), default rate 0.1943, 51 months, expected n if proportional from 70% = 19336.8
- static_test (n=173500): nber_recession_issue_months: n=0 (0.00%), default rate nan, 0 months; vintages_2007_2010: n=0 (0.00%), default rate nan, 0 months; rest_outside_2007_2010: n=173500 (100.00%), default rate 0.2364, 22 months
- Evidences: exposure.

### E2 loans_defaults_by_month.csv / _full.png / _static_vs_70.png / _zero_runs.csv
- Peak-volume month (full): 2014-10 with 21250 loans.
- Full dataset, NBER recession issue months: 3387 loans, 483 defaults (19 months).
- Zero-loan runs (full): none.
- Runs of months with < 30 loans (full): 2, covering 2 months.
- Monthly default rate (full), months with >= 30 loans: min 0.0000 (2007-07, n=30), max 0.2771 (2015-06, n=10589).
- Evidences: exposure.

### E3 mev_stress_coverage.csv / E4 mev_exposure_overlay_<MEV>.png
- transformed: share of loans inside the recession [min, max] range, per MEV (static_train / static_test / 70%): UNRATE 0.545/0.727/0.543, CPIAUCSL 1.000/1.000/1.000, CSUSHPISA 0.214/0.067/0.217, UMCSENT 1.000/1.000/1.000, FEDFUNDS 0.170/0.349/0.168, GDPC1 0.813/0.904/0.814, INDPRO 0.992/1.000/0.990, USEPUINDXM 0.943/0.917/0.947, TB3MS 1.000/1.000/1.000, NFCI 1.000/1.000/1.000, SP500 1.000/1.000/1.000, VIX 0.957/0.885/0.957, RUSSELL2000 1.000/1.000/1.000
- transformed: static_test range inside static_train range for 11/13 MEVs.
- raw: share of loans inside the recession [min, max] range, per MEV (static_train / static_test / 70%): UNRATE 0.979/0.891/0.979, CPIAUCSL 0.039/0.000/0.038, CSUSHPISA 0.764/0.529/0.757, UMCSENT 0.360/0.000/0.362, FEDFUNDS 0.170/0.349/0.168, GDPC1 0.049/0.000/0.049, INDPRO 0.721/1.000/0.722, USEPUINDXM 0.537/0.839/0.537, TB3MS 0.829/0.614/0.826, NFCI 0.011/0.000/0.010, SP500 0.236/0.000/0.242, VIX 0.139/0.247/0.141, RUSSELL2000 0.082/0.000/0.083
- raw: static_test range inside static_train range for 8/13 MEVs.
- Evidences: stress-range coverage.

### E5 mev_time_confounding.csv
- transformed, static_train (91 months): |rho| vs issue-month ordinal median 0.180, max 0.783 (CSUSHPISA).
- transformed, static_test (22 months): |rho| vs issue-month ordinal median 0.178, max 0.950 (FEDFUNDS).
- raw, static_train (91 months): |rho| vs issue-month ordinal median 0.716, max 0.969 (CPIAUCSL).
- raw, static_test (22 months): |rho| vs issue-month ordinal median 0.838, max 1.000 (CSUSHPISA).
- Evidences: time confounding.

### E6 national_mev_auroc_ceiling.csv
- Oracle ceiling (not a model): static_test 0.5701, static_train 0.5865, dynamic test windows pooled 0.5751, per-window range 0.5000-0.6860.
- existing result: part3a mev_only_lr (oot) on static_test (pooled): 0.4990
- existing result: part3a best univariate MEV LR (oot) = FEDFUNDS on static_test (pooled): 0.5653
- existing result: part3a best univariate MEV LR (5-fold CV) = NFCI on static_train: 0.5449
- Applies to NATIONAL MEVs only (constant within an issue month). State-level MEVs vary within a month and are not bounded by this ceiling.
- Evidences: AUROC ceiling.

### E7 default_rate_vs_mev_month_level.png
- static_train: 19 recession issue months with loans, 177 loans and 33 defaults in total; 91 issue months with loans overall.
- Evidences: month-level signal.

- Caveat: the last ~12 issue months (13 months flagged right_censored_zone, from 2015-12) are right-censored -- only Fully Paid / Charged Off loans are retained, which depresses late default rates. E2 and E6 for late windows must be read with that in mind.
